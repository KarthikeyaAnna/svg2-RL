import glob, os, sys, time, json, json as _j
print("START", time.ctime(), flush=True)
for _a in sys.argv[1:]:
    if "=" in _a: os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
import torch
B = os.environ.get("SVG2_B", os.path.abspath(os.environ.get("SVG2_ROOT", "svg2_data"))); LOCAL = os.environ.get("SMOKE") == "1"
OUT = os.environ.get("OUT", f"{B}/out/qs_v5"); os.makedirs(OUT, exist_ok=True)
QWEN_DIR = os.environ.get("QWEN_DIR", f"{B}/models/Qwen2.5-VL-3B-Instruct"); PROC_DIR = os.environ.get("PROC_DIR", f"{B}/qwen_proc")
_SRC = [x for x in os.environ.get("SOURCES", "").split(",") if x]
_isf = lambda n: os.path.exists(f"{B}/train/{n}/fetch_summary.json")      # packed fetch output vs plain prep dir
TRAIN_DIRS = {n: f"{B}/train/{n}" for n in _SRC if not _isf(n) and os.path.exists(f"{B}/train/{n}/meta_train.json")}
FETCH_DIRS = [f"{B}/train/{n}" for n in _SRC if _isf(n)]
_ready = lambda n: _isf(n) or os.path.exists(f"{B}/train/{n}/meta_train.json")
_t0 = time.time()
while [n for n in _SRC if not _ready(n)] and time.time() - _t0 < float(os.environ.get("WAIT_SOURCES", 4 * 3600)):
    print("waiting for sources", [n for n in _SRC if not _ready(n)], round(time.time() - _t0), flush=True); time.sleep(120)
_miss = [n for n in _SRC if not _ready(n)]
assert not _miss, f"training sources not ready: {_miss}"
TRAIN_DIRS = {n: f"{B}/train/{n}" for n in _SRC if not _isf(n) and os.path.exists(f"{B}/train/{n}/meta_train.json")}
FETCH_DIRS = [f"{B}/train/{n}" for n in _SRC if _isf(n)]
CANDS = None; TEST_CANDS = None; BENCHES = {}
DEV_FIXED = {}          # vidor: v3's 40 dev videos (comparable dev numbers)
N_DEV, LIMIT_VIDS, EPOCHS, ACCUM, LOG_EVERY = 40, int(os.environ.get("LIMIT", 10 ** 9)), int(os.environ.get("EPOCHS", 1)), 8, int(os.environ.get("LOG_EVERY", 20))
TRAIN_SECONDS, DEV_DEADLINE = float(os.environ.get("TRAIN_SECONDS", 10 ** 9)), 10 ** 9
MAX_FRAMES, MAX_PIXELS, MAX_LEN, TURNS_PER_SEQ, NEG_RATIO = int(os.environ.get("MAX_FRAMES", 32)), int(os.environ.get("MAX_PIXELS", 336 * 588)), 9000, 12, 0.5
TIME_NORM = os.environ.get("TIME_NORM", "0") == "1"
MAX_NEW_GRAPH, MAX_NEW_PAIR, PAIR_BATCH, GRAPH_BATCH, EVAL_SECONDS = 8192, 256, 16, 8, 10 ** 9
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", 250))
# speed switches (training semantics unchanged): attention kernel, TF32 for the fp32 LoRA matmuls, fused AdamW; CKPT in cfg
ATTN = os.environ.get("ATTN", "flash_attention_2"); FUSED_ADAM = os.environ.get("FUSED", "1") == "1"
if ATTN == "flash_attention_2":   # fail fast (transformers otherwise prompts via input() at the first step -> EOFError)
    from flash_attn.bert_padding import pad_input, unpad_input; from flash_attn import flash_attn_varlen_func
if os.environ.get("TF32", "1") == "1":
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
LOSSLOG = int(os.environ.get("LOSSLOG", 0)); SKIP_DEV = os.environ.get("SKIP_DEV", "0") == "1"
print("speed config", json.dumps(dict(attn=ATTN, ckpt=os.environ.get("CKPT", "1"), tf32=torch.backends.cuda.matmul.allow_tf32, fused_adam=FUSED_ADAM)), flush=True)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
def find(p): raise FileNotFoundError(p)
ARM, TAG = "QE", os.environ["TAG"]
LORA_R, LR, LR_MARK = 64, 1e-4, 1e-3
GR_LR, GR_STEPS, GR_VIDEOS, GR_PAIRS, G_SAMPLES, W_NONE = 2e-5, 120, 4, 4, 8, 0.5
ZERO_SHOT = False; QS_LORA, QS_MARKS = os.environ["LORA"], os.environ["MARKS"]
FAST_SFT = PACK_TURNS = True; GRAD_CKPT = False; CHUNKED = True; DEV_SOURCES = None
MAX_NEW_GRAPH = int(os.environ.get("MAX_NEW_GRAPH", 1024)); MAX_NEW_PAIR = int(os.environ.get("MAX_NEW_PAIR", 256))
SKIP_DEV = os.environ.get("SKIP_DEV", "0") == "1"
D = f"{B}/data"
_ALL = {"svg2": dict(masks=f"{D}/svg2test-vipseg/masks_vipseg.parquet", gt=f"{D}/svg2test-vipseg/gt_vipseg.parquet", root=f"{D}/svg2test-vipseg", stride=3, fps=2.0),
        "sav": dict(masks=f"{D}/sav/masks_sav.parquet", gt=f"{D}/sav/gt_sav.parquet", root=f"{D}/sav", stride=12, fps=2.0),
        "pvsg": dict(masks=f"{D}/pvsg-val-traser/masks.parquet", gt=f"{D}/pvsg-val-traser/gt.parquet", root=f"{D}/pvsg-val-traser", stride=1, meta=f"{D}/pvsg-val-traser/meta.json"),
        "vidor": dict(masks=f"{D}/vidor/masks_vidor.parquet", gt=f"{D}/vidor/gt_vidor.parquet", root=f"{D}/vidor", stride=1, meta=f"{D}/vidor/vidor_meta.json")}
BENCHES = {k: _ALL[k] for k in os.environ.get("BENCH", "").split(",") if k}
TEST_CANDS = f"{B}/qtm_test_cands.json" if BENCHES else None
print("EVAL-CLOCK config", json.dumps(dict(time_norm=os.environ.get("TIME_NORM"), max_frames=MAX_FRAMES, min_frames=os.environ.get("MIN_FRAMES"), record_lp=os.environ.get("RECORD_LP"), no_pairs=os.environ.get("NO_PAIRS"), tag=TAG, lora=QS_LORA, benches=list(BENCHES), skip_dev=SKIP_DEV, max_new_graph=MAX_NEW_GRAPH,
      max_new_pair=MAX_NEW_PAIR, test_cands=TEST_CANDS, limit=LIMIT_VIDS, sources=_SRC)), flush=True)
# ==== QTM: base Qwen2.5-VL-3B + Token Marks (Omni-RGPT, CVPR 2025, re-implemented) for video scene graphs.
# Plan: plans/qwen_base_pairs.md. Objects are pointed at by K learnable mark vectors: mark k is ADDED to every merged visual
# token (2 frames x 28x28 px) covered by object k's mask, and the same vector replaces the text token <|mark_k|>.
# Output format = TraSeR's ({"objects": [{"object k": name}], "relationships": [[s, p, o, [[t0, t1]]]]}), so the repo scorer works.
import os, re, json, math, time, random, glob, gc, collections
import numpy as np, torch, torch.nn as nn, pyarrow.parquet as pq
from PIL import Image
from pycocotools import mask as Mk

K_MARKS, COVER = 40, 0.3
BKB, CELL = None, 28                                                     # second base model; None = Qwen2.5-VL (3B or 7B), the original path. CELL = pixels per visual token
if os.environ.get("BACKBONE", "") not in ("", "qwen25vl_3b", "qwen25vl_7b"):
    _here = os.path.dirname(os.path.abspath(__file__)); _bd = [os.environ.get('BACKBONES_DIR', ''), f"{os.environ.get('ABL_ROOT', '')}/backbones", f"{_here}/../backbones", _here]   # paths, not switches: single quotes keep them out of train_run.switches()
    sys.path.insert(0, next(d for d in _bd if os.path.exists(f"{d}/adapter.py"))); import adapter as BKB; CELL = BKB.CELL; MAX_PIXELS = int(os.environ.get("MAX_PIXELS", BKB.MAX_PIXELS))
SYS = "You are a helpful assistant."
MARK_TOKENS = [f"<|mark_{k}|>" for k in range(1, K_MARKS + 1)]
TASK_GRAPH = ('Output the video scene graph as JSON: {"objects": [{"object 1": name}, ...], "relationships": '
              '[[subject, predicate, object, [[start_sec, end_sec]]], ...]}. Use the object numbers above.')
TASK_PAIR = ('Output the relationships between object {i} and object {j} as JSON: {{"objects": [{{"object {i}": name}}, '
             '{{"object {j}": name}}], "relationships": [[subject, predicate, object, [[start_sec, end_sec]]], ...]}}. '
             'Use an empty relationships list if there is none.')
TASK_VIS = "When is object {k} visible? Answer as JSON [[start_sec, end_sec], ...]."
TASK_TOUCH = "When do object {i} and object {j} touch? Answer as JSON [[start_sec, end_sec], ...], or [] if never."

# ---------------------------------------------------------------- data access (same layout as the e1 kernels)
def load_rows(path): return {str(r["video_id"]): r for r in pq.read_table(path).to_pylist()}

PREFIX = b"SVG2_PACKED_0001"
TAR_INDEX = {}                                                            # root -> {video: [(tar path, byte offset, size), ...]}
def _tar_sig(root):
    fs = sorted(set(glob.glob(f"{root}/frames_*.bin") + glob.glob(f"{root}/frames_*.tar*")))
    return [(p, os.path.getsize(p), int(os.path.getmtime(p))) for p in fs]

def index_fetch_dir(root):
    """Cached wrapper: reuse {root}/.tar_index_v1.pkl when the archive list/sizes/mtimes are unchanged (indexing over NAS takes ~5 min/source)."""
    import pickle
    cp, sig = f"{root}/.tar_index_v1.pkl", _tar_sig(root)
    try:
        with open(cp, "rb") as fh: c = pickle.load(fh)
        if c["sig"] == sig and c["index"]:
            TAR_INDEX[root] = c["index"]; print("tar index cache hit", root, flush=True); return len(c["index"])
    except Exception:
        pass
    n = _index_fetch_dir_scan(root)
    if TAR_INDEX.get(root):
        try:
            with open(cp + ".tmp", "wb") as fh: pickle.dump({"sig": sig, "index": TAR_INDEX[root]}, fh, protocol=5)
            os.replace(cp + ".tmp", cp)
        except Exception as e:
            print("tar index cache not written:", e, flush=True)
    return n

def _index_fetch_dir_scan(root):
    """Packed fetch output (frames_NNN.tar / frames_NNN.bin): index every frame's byte range once; frames are then read with seek+read (thread-safe)."""
    import tarfile
    idx = collections.defaultdict(list)
    bins = sorted(glob.glob(f"{root}/frames_*.bin"))
    tars = sorted(glob.glob(f"{root}/frames_*.tar*"))
    for tp in sorted(set(bins + tars)):
        try:
            with open(tp, "rb") as fh:
                head = fh.read(len(PREFIX))
                if head == PREFIX:
                    fh.seek(len(PREFIX))
                else:
                    fh.seek(0)
                with tarfile.open(fileobj=fh, mode="r:*") as tf:
                    for m in tf:
                        if m.isfile() and m.name.startswith("frames/"):
                            parts = m.name.split("/")
                            if len(parts) == 3:
                                _, v, fn = parts; idx[v].append((fn, tp, m.offset_data, m.size))
        except Exception as e:
            print(f"tar error {tp}: {e}", flush=True)
    if idx:
        TAR_INDEX[root] = {v: [(tp, off, sz) for _, tp, off, sz in sorted(L)] for v, L in idx.items()}
        return len(TAR_INDEX[root])
    vids = {os.path.basename(p) for p in glob.glob(f"{root}/frames/*") if os.path.isdir(p)}
    return len(vids)

def open_frame(f):
    if isinstance(f, tuple):
        import io
        with open(f[0], "rb") as fh: fh.seek(f[1]); return Image.open(io.BytesIO(fh.read(f[2])))
    return Image.open(f)

def list_frames(root, v):
    if root in TAR_INDEX and TAR_INDEX[root]: return TAR_INDEX[root].get(v, [])
    for d in (f"{root}/frames/{v}", f"{root}/{v}"):
        f = sorted(glob.glob(f"{d}/*.jpg"))
        if f: return f
    hits = [p for p in glob.glob(f"{root}/*/{v}") if os.path.isdir(p)]
    return sorted(glob.glob(f"{hits[0]}/*.jpg")) if hits else []

class VideoSrc:
    """One video: jpg frames (already TraSeR-sampled), RLE masks at those frames (every `stride`-th mask row), fps of the jpgs."""
    def __init__(self, vid, mask_row, frames, fps, stride=1, max_obj=K_MARKS):
        r = mask_row; self.vid, self.H, self.W = vid, int(r["mask_height"]), int(r["mask_width"])
        self.no = int(r["num_objects"]); nf = int(r["num_frames"]); self.counts = r["counts"]
        self.rows = list(range(0, nf, stride))[:len(frames)]; self.frames = frames[:len(self.rows)]
        self.fps = float(fps); self.kept = list(range(min(self.no, max_obj)))
    def mask(self, fi, ob):
        rle = {"size": [self.H, self.W], "counts": self.counts[self.rows[fi] * self.no + ob]}
        if isinstance(rle["counts"], str): rle["counts"] = rle["counts"].encode()
        return Mk.decode(rle).astype(bool)

def pick_frames(n, max_frames):
    idx = list(range(n)) if n <= max_frames else sorted(set(np.linspace(0, n - 1, max_frames).round().astype(int).tolist()))
    if len(idx) % 2: idx = idx + [idx[-1]]                          # Qwen2.5-VL merges frame pairs
    return idx

def target_hw(H, W, max_pixels):
    s = math.sqrt(max_pixels / (H * W)) if os.environ.get("UPSCALE") == "1" else min(1.0, math.sqrt(max_pixels / (H * W)))
    return max(2 * CELL, int(round(H * s / CELL)) * CELL), max(2 * CELL, int(round(W * s / CELL)) * CELL)

def prepare_video(src, max_frames, max_pixels):
    """-> dict(frames uint8 [T,h,w,3], fps_used, times (sec of each used frame), cover [t2, h/28, w/28, n_obj] float, kept)."""
    idx = pick_frames(len(src.frames), max_frames); h, w = target_hw(src.H, src.W, max_pixels)
    fr = np.stack([np.array(open_frame(src.frames[i]).convert("RGB").resize((w, h), Image.BILINEAR)) for i in idx])
    n = len(src.kept); gh, gw = h // CELL, w // CELL; cov = np.zeros((len(idx) // 2, gh, gw, n), np.float32)
    sm = np.zeros((len(idx) // 2, n, h // 4, w // 4), bool)
    for fi_pos, fi in enumerate(idx):
        for j, ob in enumerate(src.kept):
            m = src.mask(fi, ob)
            if not m.any(): continue
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
            if fi_pos % 2 == 0: sm[fi_pos // 2, j] = m[::4, ::4]
            c = m.reshape(gh, CELL, gw, CELL).mean((1, 3))
            cov[fi_pos // 2, :, :, j] = np.maximum(cov[fi_pos // 2, :, :, j], c)
    span = (len(src.frames) - 1) / src.fps if len(src.frames) > 1 else 1.0
    fps_used = (len(idx) - 1) / span if span > 0 and len(idx) > 1 else src.fps
    norm = bool(TIME_NORM and len(src.frames) > max_frames)          # subsampled video: frame-count clock (1 fps declared)
    return dict(frames=fr, fps_used=(1.0 if norm else max(fps_used, 0.05)), times=[i / src.fps for i in idx], cover=cov, kept=src.kept, time_norm=norm, pairs=pair_table(sm))

PAIR_K = 60
def pair_table(sm, K=PAIR_K):
    """sm: bool [T, n, h, w], object masks at reduced size. -> [[a, b, touch 0-9, box 0-9], ...], 0-based positions, a < b, best first.
    Label-free and fixed: score = share of the smaller object's box that lies inside the other object's box (mean over the frames where
    both are visible) x share of frames where both are visible. touch = share of those frames in which the two masks touch."""
    T, n, h, w = sm.shape; co = np.zeros((n, n)); tc = np.zeros((n, n)); bi = np.zeros((n, n))
    for t in range(T):
        c = sm[t]; v = c.reshape(n, -1).any(1)
        if v.sum() < 2: continue
        d = c.copy(); d[:, 1:] |= c[:, :-1]; d[:, :-1] |= c[:, 1:]; d[:, :, 1:] |= c[:, :, :-1]; d[:, :, :-1] |= c[:, :, 1:]
        cf = c.reshape(n, -1).astype(np.float32); C = d.reshape(n, -1).astype(np.float32) @ cf.T; C = (C + C.T) > 0
        rows, cols = c.any(2), c.any(1)
        y0 = rows.argmax(1); y1 = h - rows[:, ::-1].argmax(1); x0 = cols.argmax(1); x1 = w - cols[:, ::-1].argmax(1)
        ih = np.clip(np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]), 0, None)
        iw = np.clip(np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]), 0, None)
        ba = ((y1 - y0) * (x1 - x0)).astype(float); ios = ih * iw / (np.minimum(ba[:, None], ba[None]) + 1e-9)
        m = v[:, None] & v[None]; co += m; tc += C & m; bi += ios * m
    out = []
    for a in range(n):
        for b in range(a + 1, n):
            k = co[a, b]
            if k == 0: continue
            box, tch = bi[a, b] / k, tc[a, b] / k
            if box <= 0 and tch <= 0: continue
            out.append((box * k / T, tch * k / T, a, b, int(round(9 * tch)), int(round(9 * min(box, 1.0)))))
    out.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
    return [[a, b, t_, b_] for _, _, a, b, t_, b_ in out[:K]]

def mark_map(cover):
    """cover [t2, gh, gw, n] -> binary [t2*gh*gw, K] (raster order of Qwen2.5-VL merged video tokens). Cells >= COVER, plus the
    best cell of each frame pair where the object is visible at all (small objects still get a mark)."""
    t2, gh, gw, n = cover.shape; M = (cover >= COVER).astype(np.float32)
    flat = cover.reshape(t2, gh * gw, n)
    for t in range(t2):
        for j in range(n):
            if flat[t, :, j].max() > 0 and not M[t].reshape(gh * gw, n)[:, j].any():
                c = int(flat[t, :, j].argmax()); M[t, c // gw, c % gw, j] = 1.0
    if os.environ.get("EXCL") == "1":
        size = cover.reshape(-1, n).sum(0); order = np.argsort(-size); E = np.zeros_like(M); own = -np.ones((t2, gh * gw), np.int64)
        for j in order:                                                 # large first, small objects overwrite
            c = cover[..., j].reshape(t2, gh * gw) >= COVER; own[c] = j
        for j in range(n): E[..., j] = (own == j).reshape(t2, gh, gw)
        for j in order:                                                 # nobody stays without a cell where visible: take a free
            for t in range(t2):                                         # covered cell, else share the best cell (rare)
                if flat[t, :, j].max() > 0 and not E[t].reshape(gh * gw, n)[:, j].any():
                    cand = np.argsort(-flat[t, :, j]); cand = [c for c in cand if flat[t, c, j] > 0]
                    free = [c for c in cand if E[t].reshape(gh * gw, n)[c].sum() == 0]; c = int((free or cand)[0]); E[t, c // gw, c % gw, j] = 1.0
        M = E
    out = np.zeros((t2 * gh * gw, K_MARKS), np.float32); out[:, :n] = M.reshape(-1, n)
    return torch.from_numpy(out)

# ---------------------------------------------------------------- Token Marks on the model
class TokenMarks(nn.Module):
    def __init__(self, model, tok, K=K_MARKS):
        super().__init__()
        D = model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size
        q, _ = torch.linalg.qr(torch.randn(D, K)); self.M = nn.Parameter(q.t().contiguous().float())     # orthogonal rows
        self.scaled = False; self.maps = None; self.cache = None
        self.ids = torch.tensor(tok.convert_tokens_to_ids(MARK_TOKENS)); assert int(self.ids.min()) >= 151643
        self.base_id = int(self.ids[0]); assert (self.ids == torch.arange(self.base_id, self.base_id + K)).all()
        inner = model.model; orig = inner.get_video_features; self.orig = orig
        if os.environ.get("VIT_CHUNK") == "1":
            _full = orig
            def orig(pv, thw=None):
                outs = []; off = 0
                for t, h, w in thw.tolist():
                    per = h * w; parts = []
                    for i in range(t):
                        o = _full(pv[off + i * per: off + (i + 1) * per], torch.tensor([[1, h, w]], device=thw.device, dtype=thw.dtype))
                        parts.append(o[0] if isinstance(o, (tuple, list)) else o)
                    outs.append(torch.cat(parts, 0)); off += t * per
                return tuple(outs)
            self.orig = orig
        def gvf(pixel_values_videos, video_grid_thw=None):
            feats = self.cache if self.cache is not None else orig(pixel_values_videos, video_grid_thw)
            if not self.scaled:                                     # match the marks' norm to half a visual token's norm
                with torch.no_grad(): self.M.mul_(0.5 * float(feats[0].float().norm(dim=-1).median()))
                self.scaled = True
            maps = self.maps; assert maps is not None and len(maps) == len(feats), (len(maps or []), len(feats))
            return tuple(f + (mp.to(f.device, self.M.dtype) @ self.M).to(f.dtype) for f, mp in zip(feats, maps))
        inner.get_video_features = gvf
        def hook(mod, inp, out):
            ids = inp[0]; rel = ids - self.base_id; sel = (rel >= 0) & (rel < K)
            if sel.any():
                out = out.clone(); out[sel] = self.M[rel[sel]].to(out.dtype)
            return out
        model.get_input_embeddings().register_forward_hook(hook)

def add_mark_tokens(tok):
    n = tok.add_special_tokens({"additional_special_tokens": MARK_TOKENS}, replace_additional_special_tokens=False)
    return n

# ---------------------------------------------------------------- prompts / targets
def objects_line(n): return "Objects: " + ", ".join(f"object {k} <|mark_{k}|>" for k in range(1, n + 1)) + "."

def build_chat(proc, n_obj, turns, first_extra=""):
    """turns: list of (user_text, assistant_text or None). The video + objects line go into the first user turn."""
    msgs = [{"role": "system", "content": SYS}]
    for i, (u, a) in enumerate(turns):
        content = ([{"type": "video"}, {"type": "text", "text": first_extra + objects_line(n_obj) + "\n" + u}] if i == 0 else [{"type": "text", "text": u}])
        msgs.append({"role": "user", "content": content})
        if a is not None: msgs.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=turns[-1][1] is None)

def names_of(label_objects):
    out = {}
    for ob in label_objects:
        k = next((x for x in ob if x.startswith("object_")), None)
        if k is not None: out[int(k.split("_")[1])] = str(ob[k])
    return out

def graph_target(label, kept):
    pos = {o: i + 1 for i, o in enumerate(kept)}; nm = names_of(json.loads(label["objects"]))
    objs = [{f"object {pos[o]}": nm.get(o, "object")} for o in kept]
    rels = [[pos[int(r[0])], str(r[1]), pos[int(r[2])], r[3]] for r in json.loads(label["relationships"]) if int(r[0]) in pos and int(r[2]) in pos]
    return json.dumps({"objects": objs, "relationships": rels})

def pair_target(label, kept, a, b):
    pos = {o: i + 1 for i, o in enumerate(kept)}; nm = names_of(json.loads(label["objects"]))
    rels = [[pos[int(r[0])], str(r[1]), pos[int(r[2])], r[3]] for r in json.loads(label["relationships"]) if {int(r[0]), int(r[2])} == {a, b}]
    return json.dumps({"objects": [{f"object {pos[a]}": nm.get(a, "object")}, {f"object {pos[b]}": nm.get(b, "object")}], "relationships": rels})

def spans_from_bool(times, on, step):
    out, st = [], None
    for t, x in zip(times, on):
        if x and st is None: st = t
        if not x and st is not None: out.append([round(st, 1), round(prev + step, 1)]); st = None
        prev = t
    if st is not None: out.append([round(st, 1), round(prev + step, 1)])
    return out

def free_tasks(src, prep, rng, n_vis=2, n_touch=2):
    """Label-free binding tasks from the masks (same videos, no new data): visibility and contact spans."""
    cov = prep["cover"]; t2 = cov.shape[0]; step = 2.0 / prep["fps_used"]; times = [prep["times"][2 * t] for t in range(t2)]
    vis = cov.reshape(t2, -1, cov.shape[-1]).max(1) > 0                # [t2, n]
    out = []; n = vis.shape[1]
    for j in rng.sample(range(n), min(n_vis, n)):
        out.append((TASK_VIS.format(k=j + 1), json.dumps(spans_from_bool(times, vis[:, j], step))))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if (vis[:, i] & vis[:, j]).any()]
    for i, j in rng.sample(pairs, min(n_touch, len(pairs))):
        both = cov[..., i] > 0; other = cov[..., j] > 0                  # cell-level touch: adjacent or shared occupied cells
        dil = both.copy(); dil[:, 1:] |= both[:, :-1]; dil[:, :-1] |= both[:, 1:]; dil[:, :, 1:] |= both[:, :, :-1]; dil[:, :, :-1] |= both[:, :, 1:]
        on = (dil & other).reshape(t2, -1).any(1)
        out.append((TASK_TOUCH.format(i=i + 1, j=j + 1), json.dumps(spans_from_bool(times, on, step))))
    return out

# ---------------------------------------------------------------- tensors for one sequence
def encode(proc, text, prep, mm):
    """-> model inputs for one sequence (batch 1) + the mark map; labels mask only assistant answers."""
    enc = proc(text=[text], videos=[prep["frames"]], return_tensors="pt",
               videos_kwargs=dict(fps=prep["fps_used"], do_sample_frames=False, min_pixels=28 * 28, max_pixels=10 ** 8))
    nvt = int((enc["input_ids"] == proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")).sum())
    assert nvt == mm.shape[0], (nvt, mm.shape)
    return enc

def encode_fast(proc, text, prep, mm, vid=None):
    """encode() with the video processed ONCE per video: the first call runs the processor and returns the video tensors
    (`vid`); later sequences of the same video only tokenize the text, with <|video_pad|> expanded by hand as the processor
    does (checked against encode() at run time, VERIFY_FAST)."""
    if vid is None:
        enc = encode(proc, text, prep, mm); return enc, {k: x for k, x in enc.items() if k not in ("input_ids", "attention_mask")}
    t = proc.tokenizer([text.replace("<|video_pad|>", "<|video_pad|>" * mm.shape[0], 1)], return_tensors="pt")
    return {"input_ids": t["input_ids"], "attention_mask": t["attention_mask"], **vid}, vid

def pack_turns(tok, turns, budget):
    """Greedy chunks of turns whose estimated text length fits `budget` tokens (all turns of a video in one sequence when they fit)."""
    out, cur, n = [], [], 0
    for q, a in turns:
        c = len(tok(q)["input_ids"]) + len(tok(a)["input_ids"]) + 12
        if cur and n + c > budget: out.append(cur); cur, n = [], 0
        cur.append((q, a)); n += c
    return out + ([cur] if cur else [])

def answer_loss(model, enc, labels):
    """Same value as model(**enc, labels=labels).loss, but lm_head logits only for answer positions (not the ~2.5k video tokens)."""
    lab = labels[0]; f = int((lab != -100).nonzero()[0]); keep = lab.shape[0] - f + 1
    out = model(**enc, logits_to_keep=keep)
    return torch.nn.functional.cross_entropy(out.logits[0, :-1].float(), lab[f:].to(out.logits.device), ignore_index=-100)

def assistant_labels(ids):
    """Loss on assistant answer tokens (+ <|im_end|>) only."""
    lab = torch.full_like(ids, -100); s = ids[0].tolist(); i = 0
    while i < len(s) - 2:
        if s[i] == 151644 and s[i + 1] == 77091 and s[i + 2] == 198:     # <|im_start|>assistant\n
            j = i + 3
            while j < len(s) and s[j] != 151645: j += 1
            lab[0, i + 3:min(j + 1, len(s))] = ids[0, i + 3:min(j + 1, len(s))]; i = j
        i += 1
    return lab

# ---------------------------------------------------------------- generation helpers
from transformers import LogitsProcessor, LogitsProcessorList
class GenOnlyRepetitionPenalty(LogitsProcessor):
    """Repetition penalty over GENERATED tokens only (TraSeR's convention). HF's built-in also penalises every prompt token,
    which suppresses JSON punctuation/digits when the prompt itself is JSON-like."""
    def __init__(self, prompt_len, penalty=1.05): self.n, self.p = prompt_len, penalty
    def __call__(self, input_ids, scores):
        gen = input_ids[:, self.n:]
        if gen.shape[1] == 0: return scores
        sc = scores.gather(1, gen); sc = torch.where(sc < 0, sc * self.p, sc / self.p)
        return scores.scatter(1, gen, sc)
RECORD_LP = os.environ.get("RECORD_LP", "0") == "1"; NO_PAIRS = os.environ.get("NO_PAIRS", "0") == "1"
class RecordLP(LogitsProcessor):
    """Runs after the repetition penalty: log-prob of the token greedy decoding takes (the arg-max) and of <|im_end|>, per step."""
    def __init__(self, eos): self.eos, self.top, self.arg, self.end = eos, [], [], []
    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), -1); m = lp.max(-1)
        self.top.append(m.values.cpu()); self.arg.append(m.indices.cpu()); self.end.append(lp[:, self.eos].cpu()); return scores
REC = None; LAST_LP = []
REP_PENALTY = os.environ.get("REP_PENALTY")   # ablations, only for answers written by HF generate (the graph): "1.0" = plain greedy, as slots and list. Not set = as before: 1.05 here AND the 1.05 of the
def _lp(enc):                                 # model's generation_config.json, which HF adds by itself and which also counts the prompt's tokens (the tiny test model has no such file)
    global REC
    REC = RecordLP(tok.convert_tokens_to_ids("<|im_end|>")) if RECORD_LP else None; pen = float(REP_PENALTY or 1.05)
    return LogitsProcessorList(([GenOnlyRepetitionPenalty(enc["input_ids"].shape[1], pen)] if pen != 1 else []) + ([REC] if REC else []))
def _stash(out, n_prompt):
    """LAST_LP[row] = {pieces, tok_lp, end_lp, lp_mismatch}: one entry per generated non-special token of that row."""
    global LAST_LP; LAST_LP = []
    if REC is None or not REC.top: return
    top, arg, end = torch.stack(REC.top, 1), torch.stack(REC.arg, 1), torch.stack(REC.end, 1)          # rows x steps
    special = set(tok.all_special_ids)
    for b in range(out.shape[0]):
        ids = out[b, n_prompt:].cpu().tolist(); n = min(len(ids), top.shape[1]); P, L, E, mis, stopped = [], [], [], 0, False
        for i in range(n):
            if ids[i] in special: stopped = True; break                   # <|im_end|> (then padding): the model ended by itself
            mis += int(ids[i] != int(arg[b, i])); P.append(tok.decode([ids[i]])); L.append(round(float(top[b, i]), 3)); E.append(round(float(end[b, i]), 2))
        LAST_LP.append(dict(pieces=P, tok_lp=L, end_lp=E, lp_mismatch=mis, stopped=stopped))

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception:
        try: return json.loads(m.group(0)[:m.group(0).rfind("]") + 1] + "]}")
        except Exception: return None

@torch.no_grad()
def generate(model, proc, tm, prep, mm, texts, max_new, feats_cache=None):
    """Greedy decode of several prompts that share ONE video (pair questions): the video is encoded once and reused."""
    tok = proc.tokenizer; tok.padding_side = "left"
    enc = proc(text=texts, videos=[prep["frames"]] * len(texts), return_tensors="pt", padding=True,
               videos_kwargs=dict(fps=prep["fps_used"], do_sample_frames=False, min_pixels=28 * 28, max_pixels=10 ** 8)).to(model.device)
    if feats_cache is None:                                              # encode the video once, without marks
        per = enc["pixel_values_videos"].shape[0] // len(texts)
        feats_cache = [f.detach() for f in tm.orig(enc["pixel_values_videos"][:per], enc["video_grid_thw"][:1])]
    tm.cache = list(feats_cache) * len(texts); tm.maps = [mm] * len(texts)
    model.model.rope_deltas = None
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, logits_processor=_lp(enc))
    tm.cache = None; tm.maps = None; _stash(out, enc["input_ids"].shape[1])
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out], feats_cache

@torch.no_grad()
def generate_multi(model, proc, tm, preps, mms, texts, max_new):
    """Greedy decode of one prompt per video for several DIFFERENT videos in one batch (graph mode)."""
    tok = proc.tokenizer; tok.padding_side = "left"
    fps = [p["fps_used"] for p in preps]
    enc = proc(text=texts, videos=[p["frames"] for p in preps], return_tensors="pt", padding=True,
               videos_kwargs=dict(fps=fps, do_sample_frames=False, min_pixels=28 * 28, max_pixels=10 ** 8)).to(model.device)
    tm.cache = None; tm.maps = list(mms); model.model.rope_deltas = None
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, logits_processor=_lp(enc))
    tm.maps = None
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]

"""Minimal LoRA SFT for TraSeR that reuses FastTraSeR's exact prompt construction (cpu_stage + gpu_stage), so training inputs
are identical to inference inputs. Targets follow TraSeR's training format (data_qwen._renumber_objects_and_relationships):
{"objects": [{"object k": label, "attributes": [...]?}], "relationships": [[s, p, o, [[a, b], ...]], ...]} with objects renumbered
1..K in kept order, then "<|im_end|>".

Style tags: the prompt key selects a tagged prompt (register_style_prompts). LoRA is merged into the base weights after training
(merge_lora), so the merged model runs in the fast engine unchanged."""
import json, math, torch, torch.nn as nn

CAMERA_ID = -1
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=64, alpha=128):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.to(self.A.dtype) @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)


def apply_lora(language_model, r=64, alpha=128, targets=LORA_TARGETS, freeze=None):
    """freeze: the full model (vision tower, resamplers, embeddings, lm_head are frozen too)."""
    for p in (freeze or language_model).parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(language_model.named_modules()):
        for t in targets:
            child = getattr(mod, t, None)
            if isinstance(child, nn.Linear):
                setattr(mod, t, LoRALinear(child, r, alpha)); n += 1
    return n


def lora_params(module):
    return [p for m in module.modules() if isinstance(m, LoRALinear) for p in (m.A, m.B)]


def lora_state_dict(module):
    return {f"{name}.{k}": getattr(m, k).detach().cpu() for name, m in module.named_modules() if isinstance(m, LoRALinear) for k in ("A", "B")}


def load_lora_state_dict(module, sd):
    for name, m in module.named_modules():
        if isinstance(m, LoRALinear):
            m.A.data.copy_(sd[f"{name}.A"]); m.B.data.copy_(sd[f"{name}.B"])


def merge_lora(module):
    """Fold W += scale * B @ A and put the plain nn.Linear back."""
    for name, mod in list(module.named_modules()):
        for t in LORA_TARGETS:
            child = getattr(mod, t, None)
            if isinstance(child, LoRALinear):
                W = child.base.weight
                W.data += (child.scale * (child.B @ child.A)).to(W.dtype)
                setattr(mod, t, child.base)



import json, re
REL_RX = re.compile(r'\[\s*(-?\d+)\s*,\s*"([^"]*)"\s*,\s*(-?\d+)\s*,\s*(\[[^\]]*\](?:\s*,\s*\[[^\]]*\])*\s*\]?)')
NUM2 = re.compile(r'\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]')
def parse_rels(text):
    try:
        r = json.loads(text)["relationships"]
        if isinstance(r, list): return r
    except Exception: pass
    out = []
    for a, p, b, s in REL_RX.findall(text):
        spans = [[float(x), float(y)] for x, y in NUM2.findall(s)]
        out.append([int(a), p, int(b), spans])
    return out

"""Graph-matching reward against TraSeR's own training labels (fixed a priori, benchmark-agnostic).

R = F1_rel + 0.25 * object_accuracy - 0.2 * [output not a complete JSON object]
- Relations: each predicted relation [s, p, o, spans] is matched one-to-one (greedy by temporal IoU) to a label relation with the same
  ordered object pair and the same normalized predicate. A match earns its temporal IoU (soft credit, 0..1). Duplicates and repeats
  cannot match twice, so they count as false positives. F1 = 2PR/(P+R) with P = credit/#pred, R = credit/#label.
- Objects: predicted "object k" label equals the label of kept[k-1] after normalization.
Prediction ids are 1-based over `kept` (the prompt's object order); label ids are the original object ids."""
import json, re

def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("_", " ").strip())

def secs(spans):
    out = set()
    for ab in spans or []:
        try: a, b = float(ab[0]), float(ab[1])
        except Exception: continue
        if b < a: a, b = b, a
        x = a
        while x <= b + 1e-6:
            out.add(round(x * 2) / 2); x += 0.5
    return out

def tiou(a, b):
    A, B = secs(a), secs(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0

def pred_objects(text):
    out = {}
    for m in re.finditer(r'\{\s*"object (\d+)"\s*:\s*"([^"]*)"', text):
        out[int(m.group(1))] = m.group(2)
    return out

def reward(text, kept, label_objects, label_rels, w_obj=0.25, w_fmt=0.2):
    """Returns (R, details). label_objects: [{"object_<id>": name, ...}]; label_rels: [[s, p, o, spans, ...]]."""
    idx = {oid: i + 1 for i, oid in enumerate(kept)}
    G = []
    for r in label_rels:
        s, o = int(r[0]), int(r[2])
        if s in idx and o in idx: G.append((idx[s], norm(r[1]), idx[o], r[3]))
    P = []
    for r in parse_rels(text):
        try: P.append((int(r[0]), norm(r[1]), int(r[2]), r[3]))
        except Exception: continue
    cand = []
    for i, (s, p, o, sp) in enumerate(P):
        for j, (gs, gp, go, gsp) in enumerate(G):
            if s == gs and o == go and p == gp:
                cand.append((tiou(sp, gsp), i, j))
    used_p, used_g, credit = set(), set(), 0.0
    for c, i, j in sorted(cand, reverse=True):
        if i in used_p or j in used_g or c <= 0: continue
        used_p.add(i); used_g.add(j); credit += c
    prec = credit / len(P) if P else 0.0
    rec = credit / len(G) if G else (1.0 if not P else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    lab = {}
    for ob in label_objects:
        k = next((k for k in ob if k.startswith("object_")), None)
        if k is not None: lab[int(k.split("_")[1])] = norm(ob[k])
    po = pred_objects(text)
    obj_acc = sum(1 for k, oid in enumerate(kept) if norm(po.get(k + 1, "")) == lab.get(oid, "\0")) / max(1, len(kept))
    complete = text.rstrip().endswith("}")
    try: json.loads(text); valid = True
    except Exception: valid = False
    R = f1 + w_obj * obj_acc - (0.0 if (complete and valid) else w_fmt)
    return R, dict(f1=f1, p=prec, r=rec, obj=obj_acc, n_pred=len(P), n_label=len(G), valid=valid)


def reward_g4(text, kept, label_objects, label_rels, touching_pairs=None,
              w_obj=0.25, w_fmt=0.2, lam_fp=0.15):
    """G4 reward: base F1 + geometry-gated false-positive penalty.
    
    touching_pairs: set of frozenset({obj_id_a, obj_id_b}) for pairs
                    whose masks make dilated contact on any frame.
    """
    R_base, d = reward(text, kept, label_objects, label_rels, w_obj, w_fmt)
    if touching_pairs is None:
        touching_pairs = set()
    idx = {oid: i + 1 for i, oid in enumerate(kept)}
    labelled_pairs = set()
    for r in label_rels:
        try:
            s, o = int(r[0]), int(r[2])
            if s in idx and o in idx:
                labelled_pairs.add(frozenset((s, o)))
        except Exception:
            pass
    
    n_geo_fp = 0
    for r in parse_rels(text):
        try:
            s, o = int(r[0]), int(r[2])
            s_oid = kept[s - 1] if 1 <= s <= len(kept) else -1
            o_oid = kept[o - 1] if 1 <= o <= len(kept) else -1
            pair = frozenset((s_oid, o_oid))
            if pair not in labelled_pairs and pair not in touching_pairs:
                n_geo_fp += 1
        except Exception:
            pass
    
    n_pred = d["n_pred"]
    penalty = lam_fp * n_geo_fp / max(1, n_pred)
    R = R_base - penalty
    d["n_geo_fp"] = n_geo_fp
    d["penalty"] = round(penalty, 4)
    return R, d


# ==== QTM run: ARM = "QS" (SFT: Token Marks + LoRA on all pairs/graphs/free tasks, then dev graph decode)
#                ARM = "QE" (test decode: graph mode + pair mode for QS weights; Q0 zero-shot box-text graph mode)
# Config globals (ARM, paths, sizes) are prepended by build_qtm.py.
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
T0 = time.time(); INFO = {"arm": ARM}
import threading, subprocess as _sp
def _monitor():                                                           # resource line every 60 s (sessions were dying with empty logs)
    while True:
        try:
            rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
            mem = _sp.run("free -g | awk '/Mem/{print $3\"/\"$2}'", shell=True, capture_output=True, text=True).stdout.strip()
            dsk = _sp.run("df -BG --output=used /kaggle/working /tmp 2>/dev/null | tail -2 | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout.strip()
            gpu = (torch.cuda.memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else (0, 0)
            print(f"MON t={time.time() - T0:.0f}s rss={rss:.1f}G sys_mem={mem}G disk(work,tmp)={dsk} gpu={gpu[0]:.1f}/{gpu[1]:.1f}G threads={threading.active_count()}", flush=True)
        except Exception as e: print("MON err", e, flush=True)
        time.sleep(60)
threading.Thread(target=_monitor, daemon=True).start()
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- model
proc = BKB.processor(PROC_DIR) if BKB else AutoProcessor.from_pretrained(PROC_DIR); tok = proc.tokenizer; add_mark_tokens(tok)
if BKB: model = BKB.model(QWEN_DIR, PROC_DIR, LOCAL, ATTN, dev)
elif LOCAL:
    from transformers import Qwen2_5_VLConfig
    c = json.load(open(f"{PROC_DIR}/config.json"))
    c.update(hidden_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, intermediate_size=512, max_window_layers=2)
    c["vision_config"].update(depth=2, hidden_size=64, out_hidden_size=512, num_heads=2, intermediate_size=128, fullatt_block_indexes=[1])
    if "text_config" in c: c["text_config"].update(hidden_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, intermediate_size=512, layer_types=["full_attention"] * 2)
    if "layer_types" in c: c["layer_types"] = ["full_attention"] * 2
    cfg = Qwen2_5_VLConfig(**c); cfg._attn_implementation = "sdpa"; torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration(cfg).float().eval()
else:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN_DIR, torch_dtype=(torch.float16 if os.environ.get("DTYPE") == "fp16" else torch.bfloat16), attn_implementation=ATTN).to(dev).eval()
model.generation_config.temperature = None; model.generation_config.top_p = None; model.generation_config.top_k = None
if REP_PENALTY: model.generation_config.repetition_penalty = 1.0           # HF's own one off: REP_PENALTY alone decides
if os.environ.get("INIT_SEED"): torch.manual_seed(int(os.environ["INIT_SEED"]))   # ablations: same fresh marks in every arm
tm = TokenMarks(model, tok).to(dev); lm = model.model.language_model
if BKB: BKB.after_marks(model, tm)
print("model ready", f"{time.time()-T0:.0f}s", flush=True)

def add_fetch_sources():
    """Extra TraSeR-split training data from the CPU fetch notebooks (packed frames). Appended AFTER the original sources, so
    the original dev split (Random(0), sequential per source) is unchanged."""
    for d in FETCH_DIRS:
        sm = json.load(open(f"{d}/fetch_summary.json")); name = f"{sm['mode']}_{os.path.basename(d.rstrip('/'))}"
        n = index_fetch_dir(d); TRAIN_DIRS[name] = d; print("fetch source", name, "videos", n, flush=True)
if globals().get("FETCH_DIRS"): add_fetch_sources()

def load_train_sources():
    srcs = {}
    for name, d in TRAIN_DIRS.items():
        masks, labels, meta = load_rows(f"{d}/masks_train.parquet"), load_rows(f"{d}/labels_train.parquet"), json.load(open(f"{d}/meta_train.json"))
        vids = [v for v in sorted(masks) if v in labels and list_frames(d, v)]
        srcs[name] = dict(dir=d, masks=masks, labels=labels, meta=meta, vids=vids)
    import zlib; tr, dv = {}, {}
    for name, S in srcs.items():
        vv = list(S["vids"]); random.Random(zlib.crc32(name.encode())).shuffle(vv); dv[name] = vv[:N_DEV]; tr[name] = vv[N_DEV:]
    for name, ids in (globals().get("DEV_FIXED") or {}).items():
        if name in srcs:
            have = set(srcs[name]["vids"]); fixed = [v for v in ids if v in have]
            dv[name] = fixed; tr[name] = [v for v in srcs[name]["vids"] if v not in set(fixed)]
            print("fixed dev", name, len(fixed), "of", len(ids), flush=True)
    return srcs, tr, dv

def train_src(S, v):
    return VideoSrc(v, S["masks"][v], list_frames(S["dir"], v), S["meta"][v]["fps_eff"], stride=1)

def video_turns(name, S, v, prep, rng, cands):
    L = S["labels"][v]; kept = prep["kept"]; ks = set(kept); pos = {o: i + 1 for i, o in enumerate(kept)}
    rels = json.loads(L["relationships"])
    lab = sorted({tuple(sorted((int(r[0]), int(r[2])))) for r in rels if int(r[0]) in ks and int(r[2]) in ks and int(r[0]) != int(r[2])})
    turns = []
    for a, b in lab:
        i, j = sorted((pos[a], pos[b])); turns.append((TASK_PAIR.format(i=i, j=j), pair_target(L, kept, a, b)))
    labset = set(lab); nneg = math.ceil(NEG_RATIO * len(lab)); negs = []
    for e in cands.get(name, {}).get(v, []):
        a, b, p = int(e[0]), int(e[1]), float(e[2])
        if p >= 0.3 and a in ks and b in ks and tuple(sorted((a, b))) not in labset and len(negs) < nneg:
            i, j = sorted((pos[a], pos[b])); negs.append((TASK_PAIR.format(i=i, j=j), pair_target(L, kept, a, b)))
    return turns, negs

# ---------------------------------------------------------------- SFT
def save_ckpt(lm, tm, opt, step_abs, items_done, n_items):
    """Atomic checkpoint (LoRA, marks, optimiser, position): a stopped job resumes from here."""
    t = time.time()
    for obj, name in ((lora_state_dict(lm), "lora_QS.pt"), (tm.M.detach().cpu(), "marks_QS.pt"),
                      ({"opt": opt.state_dict(), "step": step_abs, "items_done": items_done, "n_items": n_items}, "train_state.pt")):
        torch.save(obj, f"{OUT}/{name}.tmp"); os.replace(f"{OUT}/{name}.tmp", f"{OUT}/{name}")
    print("CKPT", json.dumps({"step": step_abs, "items_done": items_done, "of": n_items, "save_s": round(time.time() - t, 1)}), flush=True)

def run_sft():
    srcs, tr, dv = load_train_sources(); cands = json.load(open(CANDS)) if CANDS else {}
    nl = apply_lora(lm, r=LORA_R, alpha=2 * LORA_R, freeze=model); tm.to(dev)
    if globals().get("RESUME_LORA"):                                      # continue from earlier SFT weights (QS v2)
        load_lora_state_dict(lm, torch.load(RESUME_LORA, map_location=dev)); tm.M.data.copy_(torch.load(RESUME_MARKS, map_location=dev)); tm.scaled = True
        print("resumed from", RESUME_LORA, flush=True)
    loras = lora_params(lm); opt = torch.optim.AdamW([{"params": loras, "lr": LR}, {"params": [tm.M], "lr": LR_MARK}], weight_decay=0.0, fused=FUSED_ADAM and dev == "cuda")
    items = [(n, v) for n in sorted(tr) if globals().get("TRAIN_FILTER", "") in n for v in tr[n]][:LIMIT_VIDS * len(tr)]; random.Random(1).shuffle(items)   # v4: new videos only
    print(f"SFT videos {len(items)} | lora layers {nl} | dev {[(n, len(x)) for n, x in dv.items()]}", flush=True)
    print("DEV IDS", json.dumps({n: dv[n] for n in sorted(dv)}), flush=True)
    FAST, PACK, CKPT = globals().get("FAST_SFT", False), globals().get("PACK_TURNS", False), globals().get("GRAD_CKPT", True)
    total_steps = max(1, EPOCHS * len(items) * (2 if PACK else 3) // ACCUM)
    CHUNKED = globals().get("CHUNKED", False); start = 0; step0 = 0          # chained runs: each kernel trains the next slice of `items`
    if globals().get("RESUME_STATE"):
        st = torch.load(RESUME_STATE, map_location=dev); opt.load_state_dict(st["opt"]); start, step0 = st["items_done"], st["step"]
        assert st["n_items"] == len(items), (st["n_items"], len(items)); print("resume state: items_done", start, "step", step0, flush=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + step0 + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s + step0) / total_steps)))))
    if not LOCAL and CKPT: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print("SFT speed config", json.dumps(dict(fast=FAST, pack=PACK, ckpt=CKPT, accum=ACCUM, max_len=MAX_LEN)), flush=True)
    model.train(); rng = random.Random(2); stats = collections.defaultdict(list); nseq = 0; step = 0; nvid = 0; nverify = 0
    TB = time.time() if (globals().get("SPEED") or CHUNKED) else T0         # budget counts from the first training step
    if start: rng = random.Random(2 + start)
    ncons = 0
    import concurrent.futures as cf
    def prep_item(it):
        n, v = it; S = srcs[n]
        try:
            src = train_src(S, v); prep = prepare_video(src, MAX_FRAMES, MAX_PIXELS); return n, v, prep
        except Exception as e: return n, v, e
    stop = False
    for ep in range(EPOCHS):
        def bounded(ex, its, depth=64):                                   # at most `depth` prepared videos in RAM
            q = collections.deque()
            for it in its:
                q.append(ex.submit(prep_item, it))
                if len(q) >= depth:
                    tw = time.time(); r = q.popleft().result(); stats["wait_s"].append(time.time() - tw); yield r   # data-loading stall
            while q: yield q.popleft().result()
        with cf.ThreadPoolExecutor(12) as ex:
            for n, v, prep in bounded(ex, items[start:]):
                ncons += 1
                if isinstance(prep, Exception): stats["prep_err"].append(1); continue
                S = srcs[n]; mm = mark_map(prep["cover"]); nobj = len(prep["kept"])
                pos_t, neg_t = video_turns(n, S, v, prep, rng, cands); free = free_tasks(None, prep, rng)
                rest = pos_t + neg_t + free; rng.shuffle(rest)
                if PACK: chunks = pack_turns(tok, rest, MAX_LEN - mm.shape[0] - 8 * nobj - 300)   # video + objects line + template margin
                else: chunks = [rest[i:i + TURNS_PER_SEQ] for i in range(0, len(rest), TURNS_PER_SEQ)]
                seqs = [[(TASK_GRAPH, graph_target(S["labels"][v], prep["kept"]))]] + chunks   # graph alone: never sees pair answers
                vid = None; feats = None; nvid += 1; stats["seq_per_vid"].append(len(seqs))
                for sq in seqs:
                    text = build_chat(proc, nobj, sq)
                    try:
                        if FAST:
                            first = vid is None; enc, vid = encode_fast(proc, text, prep, mm, vid)
                            if first: vid = {k: x.to(dev) for k, x in vid.items()}
                            elif nverify < 20:                           # the hand-expanded tokens must equal the processor's
                                ref = encode(proc, text, prep, mm)["input_ids"]; nverify += 1
                                assert torch.equal(ref, enc["input_ids"]), ("encode_fast mismatch", ref.shape, enc["input_ids"].shape)
                        else: enc = encode(proc, text, prep, mm)
                        labels = assistant_labels(enc["input_ids"])
                        if enc["input_ids"].shape[1] > MAX_LEN: stats["too_long"].append(1); continue
                        stats["too_long"].append(0); tm.maps = [mm]; enc = {k: v_.to(dev) for k, v_ in enc.items()}
                        if FAST:
                            if feats is None:                            # frozen vision tower: once per video, no graph
                                with torch.no_grad(): feats = [f.detach() for f in tm.orig(enc["pixel_values_videos"], enc["video_grid_thw"])]
                            tm.cache = list(feats); loss = answer_loss(model, enc, labels)
                            if len(stats["verify_loss"]) < 3:                # same loss as the plain HF path
                                with torch.no_grad():
                                    tm.cache = None; ref = model(**enc, labels=labels.to(dev)).loss; tm.cache = list(feats)
                                stats["verify_loss"].append(abs(float(ref) - float(loss)))
                                print("VERIFY loss fast %.5f ref %.5f" % (float(loss), float(ref)), flush=True)
                        else:
                            tm.cache = None; loss = model(**enc, labels=labels.to(dev)).loss
                        (loss / ACCUM).backward(); stats["loss_graph" if len(sq) == 1 and sq[0][0] == TASK_GRAPH else "loss_turns"].append(float(loss))
                        stats["len"].append(enc["input_ids"].shape[1]); nseq += 1
                        if nseq <= LOSSLOG: print("LOSS", nseq, v, round(float(loss), 6), flush=True)
                    except torch.OutOfMemoryError:
                        opt.zero_grad(set_to_none=True); tm.cache = None; feats = None; torch.cuda.empty_cache(); stats["oom"].append(1)
                        if not CKPT and not LOCAL:                       # fall back to checkpointing for the rest of the run
                            CKPT = True; model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                            print("OOM -> gradient checkpointing ON", flush=True)
                        continue
                    finally:
                        tm.maps = None; tm.cache = None
                    if nseq % 2000 == 0: print("PROGRESS", json.dumps({"epoch": ep, "seq": nseq, "videos": nvid, "sec": round(time.time() - T0)}), flush=True)
                    if nseq % ACCUM == 0:
                        torch.nn.utils.clip_grad_norm_(loras + [tm.M], 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                        if step % SAVE_EVERY == 0: save_ckpt(lm, tm, opt, step0 + step, start + ncons, len(items))
                        if step % LOG_EVERY == 0:
                            print("SFT", json.dumps({"step": step, "seq": nseq, "videos": nvid, "sec": round(time.time() - T0), **{k: round(float(np.mean(x[-200:])), 4) for k, x in stats.items()}}), flush=True)
                    if time.time() - TB > TRAIN_SECONDS or time.time() - T0 > globals().get("HARD_CAP", 10 ** 9): stop = True; break   # HARD_CAP: wall clock from session start (12 h kill)
                if stop: break
        if stop: print("time budget reached", flush=True); break
    model.eval()
    if not LOCAL: model.gradient_checkpointing_disable()
    torch.save(lora_state_dict(lm), f"{OUT}/lora_{ARM}.pt"); torch.save(tm.M.detach().cpu(), f"{OUT}/marks_{ARM}.pt")
    if CHUNKED:
        torch.save({"opt": opt.state_dict(), "step": step0 + step, "items_done": start + ncons, "n_items": len(items)}, f"{OUT}/train_state.pt")
        INFO.update(items_done=start + ncons, n_items=len(items))
        print("CHUNK DONE items", start, "->", start + ncons, "of", len(items), flush=True)
    INFO.update(train_seconds=round(time.time() - T0), steps=step, sequences=nseq, videos=nvid, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev == "cuda" else 0, **{k: round(float(np.mean(x)), 4) for k, x in stats.items()})
    if SKIP_DEV: return
    # dev graph decode (single pass) -> scored locally with engine/reward.py (exact)
    with open(f"{OUT}/dev_graph.jsonl", "w") as fo:
        last = not CHUNKED or start + ncons >= len(items)                 # chained runs: dev decode only after the final slice
        for n in sorted(dv):
            if not last or n not in (globals().get("DEV_SOURCES") or dv): continue
            for v in (dv[n][:LIMIT_VIDS][int(os.environ["SHARD"].split("/")[0])::int(os.environ["SHARD"].split("/")[1])] if os.environ.get("SHARD") else dv[n][:LIMIT_VIDS]):
                if time.time() - T0 > DEV_DEADLINE: INFO["dev_skipped"] = INFO.get("dev_skipped", 0) + 1; continue   # never risk the 12 h kill
                try:
                    prep = prepare_video(train_src(srcs[n], v), MAX_FRAMES, MAX_PIXELS); mm = mark_map(prep["cover"])
                    txt, _ = generate(model, proc, tm, prep, mm, [build_chat(proc, len(prep["kept"]), [(TASK_GRAPH, None)])], MAX_NEW_GRAPH)
                    fo.write(json.dumps({"source": n, "video_id": v, "kept_obj_ids": prep["kept"], "text": txt[0], **(LAST_LP[0] if LAST_LP else {})}) + "\n")
                except Exception as e:
                    fo.write(json.dumps({"source": n, "video_id": v, "error": str(e)[:200]}) + "\n")
    print("DEV DONE", flush=True)

# ---------------------------------------------------------------- test decode
def bench_sources():
    out = {}
    for bn, b in BENCHES.items():
        masks, gt = load_rows(b["masks"]), load_rows(b["gt"]); meta = json.load(open(b["meta"])) if b.get("meta") else None
        vids = [v for v in sorted(masks) if v in gt and list_frames(b["root"], v)]
        if os.environ.get("MIN_FRAMES"): vids = [v for v in vids if len(list_frames(b["root"], v)) > int(os.environ["MIN_FRAMES"])]
        vids = vids[:LIMIT_VIDS]
        if os.environ.get("SHARD"):                                      # 2026-11-18: "i/n" -> every n-th video from i (parallel workers, one GPU)
            si, sn = (int(x) for x in os.environ["SHARD"].split("/")); vids = vids[si::sn]; print("SHARD", bn, si, "of", sn, "videos", len(vids), flush=True)
        out[bn] = dict(b=b, masks=masks, meta=meta, vids=vids)
    return out

def bench_src(B, v):
    b = B["b"]; fps = B["meta"][v]["fps_eff"] if B["meta"] else b["fps"]
    return VideoSrc(v, B["masks"][v], list_frames(b["root"], v), fps, stride=b["stride"])

Q0_COMPACT = " Output compact JSON on a single line (no code fence, no indentation); give each object a short name."
def boxes_line(prep, n_times=8):
    """Q0 (zero-shot) object reference: per-object boxes (pixels of the model's input frames) at up to n_times moments."""
    cov = prep["cover"]; t2 = cov.shape[0]; ts = sorted(set(np.linspace(0, t2 - 1, min(n_times, t2)).round().astype(int).tolist()))
    lines = []
    for j in range(cov.shape[-1]):
        parts = []
        for t in ts:
            ys, xs = np.nonzero(cov[t, :, :, j] > 0)
            if len(ys): parts.append(f"t={prep['times'][2 * t]:.0f}s [{xs.min()*28},{ys.min()*28},{(xs.max()+1)*28},{(ys.max()+1)*28}]")
        lines.append(f"object {j + 1}: " + ("; ".join(parts) if parts else "not visible"))
    return "Objects (bounding boxes [x1,y1,x2,y2] in pixels of the video frames):\n" + "\n".join(lines) + "\n"

def run_eval():
    BS = bench_sources(); tcands = json.load(open(TEST_CANDS)) if TEST_CANDS and not NO_PAIRS else {}
    weights = {}
    if QS_LORA:
        apply_lora(lm, r=LORA_R, alpha=2 * LORA_R, freeze=model); load_lora_state_dict(lm, torch.load(QS_LORA, map_location=dev))
        tm.M.data.copy_(torch.load(QS_MARKS, map_location=dev)); tm.scaled = True; tm.to(dev)
    if not ZERO_SHOT and not globals().get("SKIP_DEV") and TRAIN_DIRS:  # held-out dev graphs with the corrected decoder (pre-registered dev check)
        srcs, tr, dv = load_train_sources()
        if os.environ.get("CROWD"):
            _nc, _mo = int(os.environ["CROWD"]), int(os.environ.get("CROWD_MIN", 25))
            for n in list(dv):
                cand = sorted(v for v in srcs[n]["vids"] if int(srcs[n]["masks"][v]["num_objects"]) >= _mo and len(json.loads(srcs[n]["labels"][v]["relationships"])) >= 15)
                random.Random(7).shuffle(cand); dv[n] = cand[:_nc]; print("crowded dev", n, len(cand), "->", len(dv[n]), flush=True)
        if os.environ.get("PAIRQ"):
            import re as _re
            prev = {(o["source"], str(o["video_id"])): o for o in map(json.loads, open(os.environ["PAIRQ"])) if "error" not in o}
            _sh = [int(x) for x in os.environ.get("SHARD", "0/1").split("/")]; _nq, _bq, _top = int(os.environ.get("PAIRQ_N", 24)), int(os.environ.get("PAIRQ_BATCH", 2)), int(os.environ.get("PAIRQ_TOP", 45))
            with open(f"{OUT}/dev_pairq_{TAG}.jsonl", "w") as fo:
                for n, v in sorted(prev)[_sh[0]::_sh[1]]:
                    if n not in srcs: continue
                    try:
                        prep = prepare_video(train_src(srcs[n], v), MAX_FRAMES, MAX_PIXELS); mm = mark_map(prep["cover"]); kept = prep["kept"]
                        wrote = {frozenset((int(x), int(y))) for x, y in _re.findall(r'\[(\d+), "[^"]*", (\d+), \[', prev[(n, v)]["text"])}
                        ask = [(x + 1, y + 1) for x, y, _, _ in prep["pairs"][:_top] if frozenset((x + 1, y + 1)) not in wrote][:_nq]; ans = []; feats = None
                        for c0 in range(0, len(ask), _bq):
                            outs, feats = generate(model, proc, tm, prep, mm, [build_chat(proc, len(kept), [(TASK_PAIR.format(i=i, j=j), None)]) for i, j in ask[c0:c0 + _bq]], MAX_NEW_PAIR, feats_cache=feats)
                            ans += outs
                        fo.write(json.dumps({"source": n, "video_id": v, "kept_obj_ids": kept, "cand": prep["pairs"], "asked": ask, "answers": ans, "n_wrote": len(wrote), "label_rel": srcs[n]["labels"][v]["relationships"]}) + "\n"); fo.flush()
                    except Exception as e: fo.write(json.dumps({"source": n, "video_id": v, "error": str(e)[:200]}) + "\n"); fo.flush(); print("PAIRQ ERR", v, str(e)[:160], flush=True); torch.cuda.empty_cache()
            print("PAIRQ DONE", flush=True); sys.exit(0)
        with open(f"{OUT}/dev_graph_{TAG}.jsonl", "w") as fo:
            for n in sorted(dv):
                for v in (dv[n][:LIMIT_VIDS][int(os.environ["SHARD"].split("/")[0])::int(os.environ["SHARD"].split("/")[1])] if os.environ.get("SHARD") else dv[n][:LIMIT_VIDS]):
                    try:
                        prep = prepare_video(train_src(srcs[n], v), MAX_FRAMES, MAX_PIXELS); mm = mark_map(prep["cover"])
                        txt, _ = generate(model, proc, tm, prep, mm, [build_chat(proc, len(prep["kept"]), [(TASK_GRAPH, None)])], MAX_NEW_GRAPH)
                        fo.write(json.dumps({"source": n, "video_id": v, "kept_obj_ids": prep["kept"], "text": txt[0], "grid": list(prep["cover"].shape[:3]), "area": [round(float(prep["cover"][..., j].mean()), 5) for j in range(prep["cover"].shape[-1])], "label_rel": srcs[n]["labels"][v]["relationships"], "label_obj": srcs[n]["labels"][v]["objects"], **(LAST_LP[0] if LAST_LP else {})}) + "\n"); fo.flush()
                    except Exception as e: fo.write(json.dumps({"source": n, "video_id": v, "error": str(e)[:200]}) + "\n"); fo.flush(); print("DEV ERR", v, str(e)[:160], flush=True)
        print("DEV DONE", flush=True)
    for bn, B in BS.items():
        t1 = time.time(); fg = open(f"{OUT}/{bn}_graph_{TAG}.jsonl", "w"); fp = open(f"{OUT}/{bn}_pairs_{TAG}.jsonl", "w"); npairs = 0
        if ZERO_SHOT:                                                    # graph mode only: batch several videos per generate call
            for c0 in range(0, len(B["vids"]), GRAPH_BATCH):
                if time.time() - T0 > EVAL_SECONDS: INFO.setdefault("skipped", {})[bn] = len(B["vids"]) - c0; break
                ch = B["vids"][c0:c0 + GRAPH_BATCH]; preps, mms, prompts, ok = [], [], [], []
                for v in ch:
                    try:
                        pr = prepare_video(bench_src(B, v), MAX_FRAMES, MAX_PIXELS); preps.append(pr); mms.append(torch.zeros(mark_map(pr["cover"]).shape)); ok.append(v)
                        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": boxes_line(pr) + TASK_GRAPH + Q0_COMPACT}]}]
                        prompts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                    except Exception as e: fg.write(json.dumps({"video_id": v, "error": str(e)[:300]}) + "\n")
                try: outs = generate_multi(model, proc, tm, preps, mms, prompts, MAX_NEW_GRAPH) if ok else []
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache(); outs = [generate_multi(model, proc, tm, [p], [m], [t], MAX_NEW_GRAPH)[0] for p, m, t in zip(preps, mms, prompts)]
                for v, pr, o in zip(ok, preps, outs): fg.write(json.dumps({"video_id": v, "kept_obj_ids": pr["kept"], "text": o}) + "\n")
                fg.flush(); gc.collect(); torch.cuda.empty_cache()
            fg.close(); fp.close(); INFO[bn] = dict(videos=len(B["vids"]), seconds=round(time.time() - t1)); print("BENCH", bn, INFO[bn], flush=True)
            continue
        for v in B["vids"]:
            if time.time() - T0 > EVAL_SECONDS: INFO.setdefault("skipped", {})[bn] = INFO.get("skipped", {}).get(bn, 0) + 1; continue
            try:
                prep = prepare_video(bench_src(B, v), MAX_FRAMES, MAX_PIXELS); kept = prep["kept"]; n = len(kept)
                if ZERO_SHOT:
                    mm = torch.zeros(mark_map(prep["cover"]).shape)                 # no marks: objects given as box text
                    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": boxes_line(prep) + TASK_GRAPH + Q0_COMPACT}]}]
                    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                else:
                    mm = mark_map(prep["cover"]); prompt = build_chat(proc, n, [(TASK_GRAPH, None)])
                g, feats = generate(model, proc, tm, prep, mm, [prompt], MAX_NEW_GRAPH)
                fg.write(json.dumps({"video_id": v, "kept_obj_ids": kept, "text": g[0], "time_norm": prep.get("time_norm", False), "n_frames_all": len(bench_src(B, v).frames), "frame_times": [round(float(t), 2) for t in prep["times"]], **(LAST_LP[0] if LAST_LP else {})}) + "\n"); fg.flush()
                if ZERO_SHOT or not tcands: continue
                J = parse_json(g[0]) or {}; men = set()
                for r in J.get("relationships", []) if isinstance(J, dict) else []:
                    try: men.add(frozenset((kept[int(r[0]) - 1], kept[int(r[2]) - 1])))
                    except Exception: pass
                ks = set(kept); pos = {o: i + 1 for i, o in enumerate(kept)}
                C = [e for e in tcands.get(bn, {}).get(v, []) if float(e[2]) >= 0.5 and int(e[0]) in ks and int(e[1]) in ks and frozenset((int(e[0]), int(e[1]))) not in men][:40]
                # batch only prompts of IDENTICAL token length (no padding: padded multi-row generation was corrupt on Kaggle, §94)
                allp = [(e, build_chat(proc, n, [(TASK_PAIR.format(i=min(pos[int(e[0])], pos[int(e[1])]), j=max(pos[int(e[0])], pos[int(e[1])])), None)])) for e in C]
                bylen = collections.defaultdict(list)
                for e, q in allp: bylen[len(tok(q)["input_ids"])].append((e, q))
                groups = [g[c0:c0 + PAIR_BATCH] for g in bylen.values() for c0 in range(0, len(g), PAIR_BATCH)]
                for grp in groups:
                    ch = [e for e, _ in grp]; prompts = [q for _, q in grp]
                    outs, _ = generate(model, proc, tm, prep, mm, prompts, MAX_NEW_PAIR, feats_cache=feats)
                    for e, o in zip(ch, outs):
                        fp.write(json.dumps({"video_id": v, "pair": [int(e[0]), int(e[1])], "p": float(e[2]), "kept_obj_ids": kept, "text": o}) + "\n"); npairs += 1
            except Exception as e:
                fg.write(json.dumps({"video_id": v, "error": str(e)[:300]}) + "\n")
            gc.collect(); torch.cuda.empty_cache()
        fg.close(); fp.close(); INFO[bn] = dict(videos=len(B["vids"]), pairs=npairs, seconds=round(time.time() - t1))
        print("BENCH", bn, INFO[bn], flush=True)


# ---------------------------------------------------------------- GRPO on pairs (QG): same reward as PG, starting from QS
def pair_reward_q(text, kept, a, b, L):
    """PG's pair reward with global object numbering: labelled pair -> rel F1 (engine/reward.py rule) + 0.25 x name accuracy over
    the TWO objects - 0.2 if the answer is not complete valid JSON; unlabelled pair -> W_NONE if no relation else 0."""
    rels = json.loads(L["relationships"]); pr = [r for r in rels if {int(r[0]), int(r[2])} == {a, b}]
    npred = len(parse_rels(text))
    if not pr: return (W_NONE if npred == 0 else 0.0), dict(labelled=False, none=npred == 0)
    _, d = reward(text, kept, json.loads(L["objects"]), pr, w_obj=0.0, w_fmt=0.0)
    pos = {o: i + 1 for i, o in enumerate(kept)}; nm = names_of(json.loads(L["objects"])); po = pred_objects(text)
    obj = np.mean([norm(po.get(pos[o], "")) == norm(nm.get(o, "\0")) for o in (a, b)])
    try: json.loads(text.strip()); ok = text.strip().endswith("}")
    except Exception: ok = False
    return d["f1"] + 0.25 * obj - (0.0 if ok else 0.2), dict(labelled=True, none=npred == 0, f1=d["f1"])

def seq_logprob(enc, n_prompt, mm, feats):
    """Mean log-prob of the completion tokens of each row (rows share one video; prompt length n_prompt incl. left padding)."""
    B = enc["input_ids"].shape[0]; tm.cache = list(feats) * B; tm.maps = [mm] * B; model.model.rope_deltas = None
    keep = enc["input_ids"].shape[1] - n_prompt + 1                      # logits only for the completion positions
    out = model(**enc, logits_to_keep=keep); tm.cache = None; tm.maps = None
    lp = torch.log_softmax(out.logits[:, :-1].float(), -1)
    tgt = enc["input_ids"][:, n_prompt:]; m = enc["attention_mask"][:, n_prompt:].float()
    tl = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (tl * m).sum(1) / m.sum(1).clamp(min=1)

def run_grpo():
    srcs, tr, dv = load_train_sources(); cands = json.load(open(CANDS)) if CANDS else {}
    apply_lora(lm, r=LORA_R, alpha=2 * LORA_R, freeze=model); load_lora_state_dict(lm, torch.load(QS_LORA, map_location=dev))
    tm.M.data.copy_(torch.load(QS_MARKS, map_location=dev)); tm.scaled = True; tm.to(dev)
    loras = lora_params(lm); opt = torch.optim.AdamW([{"params": loras, "lr": GR_LR}, {"params": [tm.M], "lr": GR_LR}], weight_decay=0.0)
    rng = random.Random(3); vids = [(n, v) for n in sorted(tr) for v in tr[n]]; rng.shuffle(vids)
    if not LOCAL: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tok.padding_side = "left"; hist = []; vi = 0
    for step in range(1, GR_STEPS + 1):
        if time.time() - T0 > TRAIN_SECONDS: print("time budget reached", step, flush=True); break
        st = collections.defaultdict(list); opt.zero_grad(set_to_none=True); nupd = 0
        for _ in range(GR_VIDEOS):                                      # GR_VIDEOS videos x GR_PAIRS pairs x G samples per step
            n, v = vids[vi % len(vids)]; vi += 1; S = srcs[n]
            try: prep = prepare_video(train_src(S, v), MAX_FRAMES, MAX_PIXELS)
            except Exception: continue
            mm = mark_map(prep["cover"]); kept = prep["kept"]; L = S["labels"][v]
            pos_t, neg_t = video_turns(n, S, v, prep, rng, cands)
            pool = [(t, True) for t in pos_t] + [(t, False) for t in neg_t]; rng.shuffle(pool)
            feats = None
            for (q, _tgt), _lab in pool[:GR_PAIRS]:
                prompt = build_chat(proc, len(kept), [(q, None)])
                i, j = [int(x) for x in re.findall(r"object (\d+)", q)[:2]]; a, b = kept[i - 1], kept[j - 1]
                model.eval()
                with torch.no_grad():
                    enc = proc(text=[prompt], videos=[prep["frames"]], return_tensors="pt", videos_kwargs=dict(fps=prep["fps_used"], do_sample_frames=False, min_pixels=784, max_pixels=10 ** 8)).to(dev)
                    if feats is None: feats = [f.detach() for f in tm.orig(enc["pixel_values_videos"], enc["video_grid_thw"])]
                    encG = dict(input_ids=enc["input_ids"].repeat(G_SAMPLES, 1), attention_mask=enc["attention_mask"].repeat(G_SAMPLES, 1),
                                pixel_values_videos=enc["pixel_values_videos"].repeat(G_SAMPLES, 1), video_grid_thw=enc["video_grid_thw"].repeat(G_SAMPLES, 1),
                                second_per_grid_ts=enc["second_per_grid_ts"].repeat(G_SAMPLES))      # G copies = G samples (video encoded once, cached)
                    tm.cache = list(feats) * G_SAMPLES; tm.maps = [mm] * G_SAMPLES; model.model.rope_deltas = None
                    gen = model.generate(**encG, max_new_tokens=MAX_NEW_PAIR, do_sample=True, temperature=1.0, top_p=0.95)
                    tm.cache = None; tm.maps = None
                np_ = enc["input_ids"].shape[1]; texts = [tok.decode(g[np_:], skip_special_tokens=True) for g in gen]
                rd = [pair_reward_q(t, kept, a, b, L) for t in texts]; rs = np.array([r for r, _ in rd])
                if globals().get("NOISE_REWARD"): rs = rs + np.random.rand(len(rs))           # local smoke only: exercise the update path
                lab = rd[0][1]["labelled"]; st["R_lab" if lab else "R_neg"].append(rs.mean()); st["none_lab" if lab else "none_neg"].append(np.mean([d["none"] for _, d in rd]))
                if rs.std() < 1e-6: st["zero_var"].append(1); continue
                st["zero_var"].append(0); adv = torch.tensor(rs - rs.mean(), device=dev, dtype=torch.float32)
                model.train()
                att = (gen != tok.pad_token_id).long(); att[:, :np_] = enc["attention_mask"].expand(G_SAMPLES, -1)
                encg = dict(input_ids=gen, attention_mask=att, pixel_values_videos=enc["pixel_values_videos"].repeat(G_SAMPLES, 1),
                            video_grid_thw=enc["video_grid_thw"].repeat(G_SAMPLES, 1), second_per_grid_ts=enc["second_per_grid_ts"].repeat(G_SAMPLES))
                try:
                    lp = seq_logprob(encg, np_, mm, feats); loss = -(adv * lp).mean() / (GR_VIDEOS * GR_PAIRS)
                    loss.backward(); nupd += 1
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache(); st["oom"].append(1)
        if nupd: torch.nn.utils.clip_grad_norm_(loras + [tm.M], 1.0); opt.step()
        rec = dict(step=step, upd=nupd, sec=round(time.time() - T0), **{k: round(float(np.mean(x)), 4) for k, x in st.items()}); hist.append(rec)
        print("QG", json.dumps(rec), flush=True)
    model.eval()
    if not LOCAL: model.gradient_checkpointing_disable()
    torch.save(lora_state_dict(lm), f"{OUT}/lora_QG.pt"); torch.save(tm.M.detach().cpu(), f"{OUT}/marks_QG.pt"); json.dump(hist, open(f"{OUT}/qg_hist.json", "w"))
    INFO.update(steps=len(hist), train_seconds=round(time.time() - T0))

# ---- pair-feature functions copied verbatim from kt_tail.py (same maths as the dump)
GDIM = 9                                                                     # per-frame ordered-pair geometry
GNAMES = ["vis_s", "vis_o", "touch", "contact", "box_iou", "box_ios", "dy_s_minus_o", "dx_s_minus_o", "log_area_s_over_o"]
_dil = lambda x, k: [x := _d1(x) for _ in range(k)][-1] if k else x
def _d1(x):
    y = x.copy(); y[..., 1:, :] |= x[..., :-1, :]; y[..., :-1, :] |= x[..., 1:, :]; y[..., :, 1:] |= x[..., :, :-1]; y[..., :, :-1] |= x[..., :, 1:]; return y
# ---- section 157's 22 static pair features (pair_geom.py, verbatim maths)
NAMES22 = ["covis", "touch_frac", "contact_mean", "contact_max", "encl_small_by_large", "encl_large_by_small", "box_iou", "box_inter_over_small",
           "abs_dy", "abs_dx", "small_above", "area_small", "area_large", "vis_small", "vis_large", "idx_min", "idx_max", "n_obj", "move_small", "move_large", "touch_first", "touch_last"]
def feats22(masks):
    T, n, h, w = masks.shape; P = h * w
    S = {k: np.zeros((n, n)) for k in ("co", "touch", "contact", "enc", "iou", "ios", "dy", "dx")}; cmax = np.zeros((n, n)); tf = np.full((n, n), -1.0); tl = np.full((n, n), -1.0)
    area = np.zeros(n); vis = np.zeros(n); cys, cxs = [[] for _ in range(n)], [[] for _ in range(n)]
    yy, xx = np.mgrid[0:h, 0:w]; yy = yy.reshape(-1) / h; xx = xx.reshape(-1) / w
    for t in range(T):
        c = masks[t]; a = c.reshape(n, -1).sum(1).astype(float); v = a > 0
        if v.sum() == 0: continue
        cf = c.reshape(n, -1).astype(np.float32); d1 = _dil(c, 1).reshape(n, -1).astype(np.float32); ring = (_dil(c, 3) & ~c).reshape(n, -1).astype(np.float32)
        C = d1 @ cf.T; np.fill_diagonal(C, 0); C = (C + C.T) / 2; sq = np.sqrt(np.minimum(a[:, None], a[None]) + 1e-9); con = C / sq
        E = (ring @ cf.T) / (ring.sum(1, keepdims=True) + 1e-9)
        cy = (cf @ yy) / (a + 1e-9); cx = (cf @ xx) / (a + 1e-9)
        y0 = np.array([yy[m].min() if m.any() else 0 for m in c.reshape(n, -1)]); y1 = np.array([yy[m].max() + 1 / h if m.any() else 0 for m in c.reshape(n, -1)])
        x0 = np.array([xx[m].min() if m.any() else 0 for m in c.reshape(n, -1)]); x1 = np.array([xx[m].max() + 1 / w if m.any() else 0 for m in c.reshape(n, -1)])
        ih = np.clip(np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]), 0, None); iw = np.clip(np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]), 0, None)
        ba = (y1 - y0) * (x1 - x0); inter = ih * iw; iou = inter / (ba[:, None] + ba[None] - inter + 1e-9); ios = inter / (np.minimum(ba[:, None], ba[None]) + 1e-9)
        co = v[:, None] & v[None]; S["co"] += co; tch = (C > 0) & co; S["touch"] += tch; S["contact"] += con * co; cmax = np.maximum(cmax, con * co)
        S["enc"] += E * co; S["iou"] += iou * co; S["ios"] += ios * co; S["dy"] += (cy[:, None] - cy[None]) * co; S["dx"] += np.abs(cx[:, None] - cx[None]) * co
        tf[(tf < 0) & tch] = t / max(T - 1, 1); tl[tch] = t / max(T - 1, 1)
        area += a / P; vis += v
        for o in np.nonzero(v)[0]: cys[o].append(cy[o]); cxs[o].append(cx[o])
    mv = np.array([np.std(cys[o]) + np.std(cxs[o]) if len(cys[o]) > 1 else 0.0 for o in range(n)]); am = area / np.maximum(vis, 1); vf = vis / T
    pairs, F = [], []
    for a in range(n):
        for b in range(a + 1, n):
            k = S["co"][a, b]
            if k == 0: continue
            s, l = (a, b) if am[a] <= am[b] else (b, a)
            F.append([k / T, S["touch"][a, b] / k, S["contact"][a, b] / k, cmax[a, b], S["enc"][s, l] / k, S["enc"][l, s] / k, S["iou"][a, b] / k, S["ios"][a, b] / k,
                      abs(S["dy"][a, b]) / k, S["dx"][a, b] / k, float(S["dy"][s, l] < 0), am[s], am[l], vf[s], vf[l], a, b, n, mv[s], mv[l], tf[a, b], tl[a, b]]); pairs.append([a, b])
    return pairs, F
def static22(r):
    H, W, nf, no = r["mask_height"], r["mask_width"], r["num_frames"], r["num_objects"]; n = min(no, 40); sy, sx = max(1, H // 96), max(1, W // 96)
    fr = sorted(set(np.linspace(0, nf - 1, min(nf, 48)).round().astype(int).tolist())); out = None
    for i, f in enumerate(fr):
        for o in range(n):
            c = r["counts"][f * no + o]; m = Mk.decode({"size": [H, W], "counts": c.encode() if isinstance(c, str) else c})[::sy, ::sx].astype(bool)
            if out is None: out = np.zeros((len(fr), n) + m.shape, bool)
            out[i, o] = m
    return feats22(out)
def frame_geom(src, idx):
    """[T, n, n, 9] ordered-pair geometry at every used frame (subject = first index), masks at ~96 px height."""
    n = len(src.kept); sy, sx = max(1, src.H // 96), max(1, src.W // 96); G = None
    for t, fi in enumerate(idx):
        ms = np.stack([src.mask(fi, ob)[::sy, ::sx] for ob in src.kept]); h, w = ms.shape[1:]
        if G is None: G = np.zeros((len(idx), n, n, GDIM), np.float32); yy, xx = np.mgrid[0:h, 0:w]; yy = yy.reshape(-1) / h; xx = xx.reshape(-1) / w
        a = ms.reshape(n, -1).sum(1).astype(np.float32); v = a > 0; cf = ms.reshape(n, -1).astype(np.float32); d1 = _d1(ms).reshape(n, -1).astype(np.float32)
        C = d1 @ cf.T; np.fill_diagonal(C, 0); C = (C + C.T) / 2; con = C / np.sqrt(np.minimum(a[:, None], a[None]) + 1e-9)
        cy = (cf @ yy) / (a + 1e-9); cx = (cf @ xx) / (a + 1e-9)
        R = ms.reshape(n, -1)
        y0 = np.array([yy[m].min() if m.any() else 0 for m in R]); y1 = np.array([yy[m].max() + 1 / h if m.any() else 0 for m in R])
        x0 = np.array([xx[m].min() if m.any() else 0 for m in R]); x1 = np.array([xx[m].max() + 1 / w if m.any() else 0 for m in R])
        ih = np.clip(np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]), 0, None); iw = np.clip(np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]), 0, None)
        ba = (y1 - y0) * (x1 - x0); inter = ih * iw
        co = (v[:, None] & v[None]).astype(np.float32)
        G[t, :, :, 0] = v[:, None]; G[t, :, :, 1] = v[None]; G[t, :, :, 2] = (C > 0) * co; G[t, :, :, 3] = con * co
        G[t, :, :, 4] = inter / (ba[:, None] + ba[None] - inter + 1e-9) * co; G[t, :, :, 5] = inter / (np.minimum(ba[:, None], ba[None]) + 1e-9) * co
        G[t, :, :, 6] = (cy[:, None] - cy[None]) * co; G[t, :, :, 7] = (cx[:, None] - cx[None]) * co; G[t, :, :, 8] = np.log((a[:, None] + 1) / (a[None] + 1)) * co
    return G

# ==================================================================== KILL TEST D: SetGraph-Lite vs autoregressive JSON, both continued from v1
# Pre-registered in RESEARCH_LOG 182. Both arms: v1 (base + v4c2 LoRA r64, unmerged and trainable, + marks), same 1,500 unseen training
# videos (kt pack, role train) in the same order, same frames (v1's 32 frames / 197,568 px), same optimiser, LR, schedule and steps.
#   CTL: v1's own task: the whole graph as JSON, token by token (TASK_GRAPH + graph_target), loss on the answer.
#   SG : ONE prefill (video + objects line + TASK_SG), then one slot per ordered candidate pair (i -> j) from the 26-feature boosted
#        tree's top 45 (pairs45.json: 5-fold out-of-fold on training videos, full-train tree on dev). Each slot sees only the prefill and
#        itself (4D block mask). Slot target = v1-native JSON list of that ordered pair's relations, " []" when it has none.
# Decode: CTL greedy graph (v1 settings); SG parallel greedy slots off one shared prefill cache. Writes dev_<ARM>.jsonl for the scorer.
import re as _re
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor; import contextlib
# ==== ABLATION SWITCHES (ablations/SPEC.md). All off = final_run/training/kt_D.py for D_ARM=SG (tests/test_core_parity.py).
_sw = lambda k: os.environ.get(k) == "1"
FIX_DECIMAL = _sw("FIX_DECIMAL")      # soft copies write whole-number times ("35", not "35.0"), like every real label
FIX_CUT = {"1": "first", "all": "all"}.get(os.environ.get("FIX_CUT"))   # decode: an answer cut at SLOT_MAXTOK keeps its first complete word (all: every one), marked "cut": true
NO_NEG_CORR = _sw("NO_NEG_CORR")      # sampled negatives without the log(1/q) correction of the "no relation" logit
NO_EXTRA = _sw("NO_EXTRA")            # only the picker's first N_SLOTS pairs: no sampled negatives, no labelled pairs beyond them
PLAIN_TASK = _sw("PLAIN_TASK")        # the plain prompt for every source, words still normalised (the runners set it for TASKCOND=0)
BOX_REF = _sw("BOX_REF")              # objects are given as boxes written as text; nothing is added to the visual tokens
SEE_ALL = _sw("SLOTS_SEE_EACH_OTHER") # decode of a model trained with separate slots: pair slots see each other, same rule as JOINT_SLOTS (in training the self-test must then fail)
JOINT = _sw("JOINT_SLOTS")            # training AND decode: pair slots are written in parallel but see each other. A token sees every pair prompt and all answer tokens written in earlier decoding steps
                                      # (same step: of the pairs before it), as they were committed: " []" where the pair says no. Name slots stay separate. Everything else as in the slots arm
OBJ_PICK = json.load(open(os.environ["OBJ_FILE"])) if os.environ.get("OBJ_PICK") == "picker" else {}   # {"source/video": [object ids to keep]}; other videos keep the first 40
GT_OUT = _sw("GT_OUT")                # decode rows also list the labels on objects that were not kept (field gt_out)
CTL_MAXTOK = int(os.environ.get("CTL_MAXTOK", 10 ** 9))   # graph arm: longest training answer; relations beyond it are dropped from the end
ARM_D = os.environ.get("D_ARM", "SG"); PACKS = os.environ["PACK_DIR"].split(","); PACK = PACKS[0]
ROLES, SRC_DIR = {}, {}
for _pi, _pk in enumerate(PACKS):
    for _n, _rl in json.load(open(f"{_pk}/kt_roles.json")).items():
        _key = _n if _n not in ROLES else f"{_n}@{_pi}"; ROLES[_key] = _rl; SRC_DIR[_key] = f"{_pk}/{_n}"
base_name = lambda n: n.split("@")[0]
_P45 = os.environ.get("PAIRS45") or os.path.join(os.path.dirname(os.path.abspath(__file__)), {"D2": "pairs45_d2.json", "D3": "pairs45_d3.json"}.get(os.environ.get("D_MODE"), "pairs45.json"))
UNORD = os.environ.get("D_MODE") == "D4"                                 # D4: unordered pair slots {a, b}, pairs from table v2
PAIRS = (json.load(__import__("gzip").open(_P45, "rt")) if _P45.endswith(".gz") else json.load(open(_P45))) if os.path.exists(_P45) else {}
N_SLOTS, SLOT_MAXTOK = int(os.environ.get("N_SLOTS", 45)), int(os.environ.get("SLOT_MAXTOK", 96 if os.environ.get("D_MODE") == "D4" else 72))
D_LR, D_LR_MARK, D_ACCUM = float(os.environ.get("D_LR", 1e-4)), float(os.environ.get("D_LR_MARK", 1e-3)), int(os.environ.get("D_ACCUM", 8))
D_LIMIT, D_DEV_LIMIT = int(os.environ.get("D_LIMIT", 10 ** 9)), int(os.environ.get("D_DEV_LIMIT", 10 ** 9))
STOP_AT_D = float(os.environ.get("KG_DEADLINE_TS", 1e18)) - float(os.environ.get("STOP_MARGIN_S", 900))
TASK_SG = "For each object pair asked below, output its relations from the first object to the second as JSON: [[subject, predicate, object, [[start_sec, end_sec]]], ...], or [] if none."
NODE = os.environ.get("NODE_SLOTS") == "1"                            # Step 3: per-object name slots off the same prefill
NODE_ONLY = set(x for x in os.environ.get("NODE_ONLY_SRC", "").split(",") if x)   # object-only sources (VIPSeg): node slots only
if NODE: TASK_SG = ("For each object asked below, output its name. For each object pair asked below, output its relations from the first object "
                    "to the second as JSON: [[subject, predicate, object, [[start_sec, end_sec]]], ...], or [] if none.")
if os.environ.get("D_MODE") == "D4": TASK_SG = "For each object pair asked below, output the relations between the two objects, in either direction, as JSON: [[subject, predicate, object, [[start_sec, end_sec]]], ...], or [] if none."
T_ = lambda s: tok(s, add_special_tokens=False).input_ids
EXTRA_SLOTS = os.environ.get("EXTRA_SLOTS") == "1" and not NO_EXTRA; EXTRA_NEG = float(os.environ.get("EXTRA_NEG", "10")); EXTRA_R1 = int(os.environ.get("EXTRA_R1", "150"))
NODE_A, NODE_C = T_("Object"), T_(":"); LAST_PARTS = {}; LAMBDA_NODE = float(os.environ.get("LAMBDA_NODE", "0.5"))
print("TASK_SG sha1", __import__("hashlib").sha1(TASK_SG.encode()).hexdigest()[:12], "NODE", NODE, "LAMBDA_NODE", LAMBDA_NODE, flush=True)
EDGE_A, EDGE_B, EDGE_C = (T_("Relations between"), T_(" and"), T_(":")) if os.environ.get("D_MODE") == "D4" else (T_("Relations from"), T_(" to"), T_(":")); IM_END = 151645; MARK0 = tm.base_id
NONE_IDS = T_(" []"); NONE_T0 = NONE_IDS[0]; assert len(NONE_IDS) == 1, f'" []" must be one token, got {NONE_IDS}'
assert T_(" [[")[0] != NONE_T0, "positive answers must not start with the none token"
nrm = lambda s: " ".join(str(s).lower().replace("_", " ").split())
def obj_ref(k): return T_(f" object {k + 1}") if BOX_REF else [MARK0 + k]        # how a slot names object number k + 1
def node_ref(k): return T_(f" {k + 1}") if BOX_REF else [MARK0 + k]
# ---- Step 3V (RESEARCH_LOG 214): predicate vocabulary in the prompt. Lists come from TRAINING labels (vidor / vidvrd closed sets, pvd / sav
# frequency pools) and the official PVSG list; never from a video's own labels or from test GT. Training: every source gets a sampled list
# (subset of its own vocabulary + distractors from the other training vocabularies, size 40-80, shuffled); PVD / SA-V also get the plain
# Step 3 prompt (open vocabulary) with prob VOCAB_OPEN_P. Targets keep only relations whose predicate is in the list. Decode: VidOR -> its 50,
# VidVRD -> its 132, PVSG (val / train-dev) -> official 57, everything else (SVG2test, PVD / SA-V dev) -> open (plain Step 3 prompt).
_HARD_ERR = []
VOCAB = os.environ.get("VOCAB") == "1"
if VOCAB:
    VOC = json.load(open(os.environ["VOCAB_FILE"])); VOCAB_OPEN_P = float(os.environ.get("VOCAB_OPEN_P", "0.4"))
    _grp = lambda s_: "vidor" if s_.startswith("vidor") or s_ == "b_vidor" else "vidvrd" if s_.startswith("vidvrd") else "pvsg" if s_ in ("b_pvsg", "b_pvsgtr") else "sav" if "sav" in s_ else "pvd" if "pvd" in s_ else "open"
    _BASE = {"vidor": VOC["lists"]["vidor"], "vidvrd": VOC["lists"]["vidvrd"]}; _POOL = {g: VOC["pools"][g] for g in ("pvd", "sav")}
    _TRAINW = sorted(set(_BASE["vidor"]) | set(_BASE["vidvrd"]) | set(_POOL["pvd"]) | set(_POOL["sav"]))
    def vocab_train(n_, v_):
        g = _grp(base_name(n_)); r = random.Random(f"vocab|{base_name(n_)}|{v_}")
        if g == "open": return None                                     # node-only / unlisted sources (VIPSeg): plain Step 3 prompt (214 amendment; kts3v-s1 dropped all 639 here)
        if g in ("pvd", "sav") and r.random() < VOCAB_OPEN_P: return None
        N = r.randint(40, 80)
        if g in _BASE: own = list(_BASE[g])
        else:
            items = list(_POOL[g].items()); w = [c ** 0.5 for _, c in items]; own = []
            while len(own) < min(len(items), 150):
                x = r.choices(items, weights=w)[0][0]
                if x not in own: own.append(x)
        k = min(len(own), max(1, round(N * r.uniform(0.6, 0.9)))); sub = r.sample(own, k); _own = set(own)
        dis = [x for x in _TRAINW if x not in _own]; sub += r.sample(dis, min(len(dis), max(0, N - k))); r.shuffle(sub); return sub
    def vocab_test(n_):
        g = _grp(base_name(n_))
        return VOC["lists"]["pvsg"] if g == "pvsg" else VOC["lists"][g] if g in ("vidor", "vidvrd") else None
    TASKCOND = os.environ.get("TASKCOND") == "1"                       # RESEARCH_LOG 215: TraSeR-style task prompt per data convention (no lists)
    TASK_REL = "List the relationships in the style of academic relationship datasets. " + TASK_SG
    if TASKCOND:
        _flip = os.environ.get("TASK_FLIP") == "1"; _pv = os.environ.get("PVSG_TASK", "sg")
        def vocab_train(n_, v_): return "REL" if _grp(base_name(n_)) in ("vidor", "vidvrd") else None
        def vocab_test(n_):
            g = _grp(base_name(n_)); t_ = "REL" if g in ("vidor", "vidvrd") or (g == "pvsg" and _pv == "rel") else None
            if _flip and g in ("vidor", "vidvrd", "pvsg"): t_ = None if t_ == "REL" else "REL"
            return t_
        print("TASKCOND on: REL prompt =", repr(TASK_REL[:80]), "| flip", _flip, "| PVSG_TASK", _pv, flush=True)
    def task_with(lst): return TASK_SG if lst is None else TASK_REL if lst == "REL" else TASK_SG + " Use only these predicates: " + ", ".join(lst) + "."
    if PLAIN_TASK:                                                     # ablation "no task prompt": same words, same prompt for every source
        def vocab_train(n_, v_): return None
        def vocab_test(n_): return None
    print("VOCAB on: lists", {k_: len(x) for k_, x in VOC["lists"].items()}, "pools", {k_: len(x) for k_, x in _POOL.items()}, "open_p", VOCAB_OPEN_P, flush=True)
def say(*a): print("[D %6.0fs]" % (time.time() - T0), *a, flush=True)
# ---- sources (as kt_dump.py)
def tar_index(root):
    """_index_fetch_dir_scan, remembered in TAR_CACHE (key: real path, size and time of every tar). Off without TAR_CACHE."""
    import pickle, hashlib
    c = os.environ.get("TAR_CACHE"); fs = sorted(glob.glob(f"{root}/frames_*.tar*") + glob.glob(f"{root}/frames_*.bin"))
    p = f"{c}/{hashlib.sha1(json.dumps([(os.path.realpath(f), os.path.getsize(f), int(os.path.getmtime(f))) for f in fs]).encode()).hexdigest()[:20]}.pkl"
    if c and fs and os.path.exists(p): TAR_INDEX[root] = {v: [(f"{root}/{fn}", o, z) for fn, o, z in L] for v, L in pickle.load(open(p, "rb")).items()}; return
    _index_fetch_dir_scan(root)
    if c and fs and TAR_INDEX.get(root):
        os.makedirs(c, exist_ok=True); t = f"{p}.{os.getpid()}"; pickle.dump({v: [(os.path.basename(fn), o, z) for fn, o, z in L] for v, L in TAR_INDEX[root].items()}, open(t, "wb"), protocol=5); os.replace(t, p)
SRCS = {}
for name in ROLES:
    d = SRC_DIR[name]
    if not os.path.exists(f"{d}/labels_train.parquet"): continue
    if os.path.isdir(f"{d}/frames"): root = d
    elif base_name(name) == "vidor" and os.path.exists(f"{d}/frames_vidor.tar"):   # legacy single-tar VidOR packs; Step 3b packs use frames_NNN.tar
        import tarfile
        root = f"{os.environ.get('SCRATCH', '/tmp')}/kt_vidor_{name.replace('@', '_')}"
        if not os.path.isdir(f"{root}/frames"):
            os.makedirs(root, exist_ok=True)
            with tarfile.open(f"{d}/frames_vidor.tar") as tf: tf.extractall(root)
    else: root = d; TAR_INDEX.pop(root, None); tar_index(root)
    if os.path.isdir(f"{root}/frames") and not glob.glob(f"{root}/frames_*.tar"): TAR_INDEX.pop(root, None)
    SRCS[name] = dict(root=root, masks=load_rows(f"{d}/masks_train.parquet"), labels=load_rows(f"{d}/labels_train.parquet"), meta=json.load(open(f"{d}/meta_train.json")))
D_MODE = os.environ.get("D_MODE", "D"); assert not JOINT or (ARM_D == "SG" and not SEE_ALL and os.environ.get("PSEUDO_SOFT") != "1"), "JOINT_SLOTS: slots arm only, hard labels only"
# ---- RESEARCH_LOG 219: plain-prompt copies of VidOR videos ("plvidor": _grp -> open -> plain Step 3 prompt) labelled by the init model's own decode
PSEUDO_SOFT = os.environ.get("PSEUDO_SOFT") == "1"; SOFT_STATS = collections.Counter()   # RESEARCH_LOG 227
def whole(sp): return [[int(t) if float(t).is_integer() else t for t in x] for x in sp] if FIX_DECIMAL else sp   # 35.0 -> 35
def pseudo_labels(L, row, tau):
    """Labels for a plain copy: relations of the slots kept at tau and the node names of a decode row, in the video's original object ids."""
    kept = row["kept"]; keep = {i for i, sl in enumerate(row["slots"]) if 1 - sl["p_none"] >= tau}
    if PSEUDO_SOFT: keep = set(range(len(row["slots"])))                # soft: every slot's text; the emit decision is trained on p_none instead
    rels = [[kept[x["s"]], x["p"], kept[x["o"]], whole(x["spans"])] for x in row["rels"] if x["slot"] in keep and x["s"] != x["o"]]
    out = dict(L, relationships=json.dumps(rels), objects=json.dumps([{f"object_{kept[q['j']]}": q["name"]} for q in row["nodes"]]))
    if PSEUDO_SOFT: out["_soft"] = {(kept[sl["pair"][0]], kept[sl["pair"][1]]): float(sl["p_none"]) for sl in row["slots"]}   # original object ids -> Step 3's P(" []")
    return out
if os.environ.get("PSEUDO_IDS"):                                        # stage 0: role "pseudo" = these VidOR training videos
    _pids = set(json.load(open(os.environ["PSEUDO_IDS"])))
    for n in list(SRCS):
        if base_name(n) in ("vidor", "vidvrd"): ROLES[n] = dict(ROLES[n], pseudo=[v for v in ROLES[n].get("train", []) if f"{base_name(n)}/{v}" in _pids])
if os.environ.get("PSEUDO_ROWS"):                                       # training: add the copies next to the originals
    _PL = {(r["source"], r["video_id"]): r for r in map(json.loads, open(os.environ["PSEUDO_ROWS"])) if r["role"] == "pseudo" and "error" not in r}; _ptau = float(os.environ["PSEUDO_TAU"]); _got = set()
    for n in sorted(x for x in SRCS if base_name(x) in ("vidor", "vidvrd")):
        b_ = base_name(n); ids = [v for v in ROLES[n].get("train", []) if (b_, v) in _PL and (b_, v) not in _got]
        if not ids: continue
        _got.update((b_, v) for v in ids); m = "pl" + n
        SRCS[m] = dict(SRCS[n], labels={v: pseudo_labels(SRCS[n]["labels"][v], _PL[b_, v], _ptau) for v in ids}); ROLES[m] = {"train": ids}; SRC_DIR[m] = SRC_DIR[n]
        for v in ids: PAIRS[f"pl{b_}/{v}"] = PAIRS[f"{b_}/{v}"]
    assert _got == set(_PL), ("pseudo rows without a vidor source", len(set(_PL) - _got))
    print("PSEUDO copies", len(_got), "| relations", sum(len(json.loads(L_["relationships"])) for n in SRCS if base_name(n) in ("plvidor", "plvidvrd") for L_ in SRCS[n]["labels"].values()), flush=True)
_TI = json.load(open(os.environ["TRAIN_IDS"])) if os.environ.get("TRAIN_IDS") else None   # Step 3: exact training set {source: [ids]}
_TIS = {(s_, v_) for s_, vv_ in _TI.items() for v_ in vv_} if _TI else None; _seen = set(); TRAIN = []
for n in sorted(SRCS):
    for v in ROLES[n].get("train", []):
        if (_TIS is None or (base_name(n), v) in _TIS) and (base_name(n), v) not in _seen: _seen.add((base_name(n), v)); TRAIN.append((n, v))
if _TIS is not None: assert _seen == _TIS, ("TRAIN_IDS not all found", len(_TIS - _seen), sorted(_TIS - _seen)[:3])
random.Random(1).shuffle(TRAIN); TRAIN = TRAIN[:D_LIMIT]
TRAIN = TRAIN * int(os.environ.get("TRAIN_REPEAT", "1"))                        # smoke only (loss-decrease check)
if os.environ.get("TRAIN_EXPECT"): assert len(TRAIN) == int(os.environ["TRAIN_EXPECT"]), ("TRAIN size", len(TRAIN))
D3_ROLES = os.environ.get("D3_ROLES", "devf,vidor").split(","); D3_CLOCK = set(os.environ.get("D3_CLOCK", "vidor").split(","))
DEVS = ([(n, v, "devc") for n in sorted(SRCS) for v in ROLES[n].get("devc", [])][:D_DEV_LIMIT] if D_MODE == "D2" else []) + [(n, v, "dev") for n in sorted(SRCS) for v in ROLES[n].get("dev", [])][:D_DEV_LIMIT] + [(n, v, "vidor") for n in sorted(SRCS) for v in ROLES[n].get("vidor", [])][:D_DEV_LIMIT]
if D_MODE == "D4" or os.environ.get("D_ALLROLES") == "1":   # S1 (RESEARCH_LOG 191): D3 decode over both packs, deduped like D4
    _seen = set(); DEVS = []
    for rl in (D3_ROLES if D_MODE == "D3" else os.environ.get("D4_ROLES", "devc,dev,devf,vidor").split(",")):
        for n in sorted(SRCS):
            for v in ROLES[n].get(rl, [])[:D_DEV_LIMIT]:
                if (base_name(n), v) not in _seen: _seen.add((base_name(n), v)); DEVS.append((n, v, rl))
    D3_CLOCK = set(os.environ.get("D3_CLOCK", "vidor").split(","))
if D_MODE == "D3" and os.environ.get("D_ALLROLES") != "1": DEVS = [(n, v, rl) for rl in D3_ROLES for n in sorted(SRCS) for v in ROLES[n].get(rl, [])][:10 ** 9 if D_DEV_LIMIT >= 10 ** 9 else D_DEV_LIMIT * len(D3_ROLES)]; TRAIN = []
if D_MODE == "D3": TRAIN = []
if os.environ.get("D_SHARD"): _i, _n = map(int, os.environ["D_SHARD"].split("/")); DEVS = DEVS[_i::_n]   # 234: decode shards
say("ARM", ARM_D, "train videos", len(TRAIN), "dev videos", len(DEVS), "pairs45 entries", len(PAIRS))
def pair_table_v2(sm, K=60):
    """sm: bool [T, n, h, w], object masks at reduced size. -> [[a, b, touch 0-9, box 0-9], ...], 0-based positions, a < b, best first.
    Label-free and fixed. Every pair that is ever visible together is ranked: first the pairs whose boxes overlap or whose masks
    touch, by (share of the smaller object's box inside the other box, mean over co-visible frames) x (share of frames co-visible),
    then the remaining pairs by share of frames co-visible and by centre distance. touch = share of co-visible frames touching."""
    T, n, h, w = sm.shape; co = np.zeros((n, n)); tc = np.zeros((n, n)); bi = np.zeros((n, n)); ds = np.zeros((n, n))
    yy, xx = np.mgrid[0:h, 0:w]; yy = (yy.reshape(-1) / h).astype(np.float32); xx = (xx.reshape(-1) / w).astype(np.float32)
    for t in range(T):
        c = sm[t]; v = c.reshape(n, -1).any(1)
        if v.sum() < 2: continue
        d = c.copy(); d[:, 1:] |= c[:, :-1]; d[:, :-1] |= c[:, 1:]; d[:, :, 1:] |= c[:, :, :-1]; d[:, :, :-1] |= c[:, :, 1:]
        cf = c.reshape(n, -1).astype(np.float32); C = d.reshape(n, -1).astype(np.float32) @ cf.T; C = (C + C.T) > 0
        ar = cf.sum(1) + 1e-9; cy = (cf @ yy) / ar; cx = (cf @ xx) / ar
        rows, cols = c.any(2), c.any(1)
        y0 = rows.argmax(1); y1 = h - rows[:, ::-1].argmax(1); x0 = cols.argmax(1); x1 = w - cols[:, ::-1].argmax(1)
        ih = np.clip(np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]), 0, None)
        iw = np.clip(np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]), 0, None)
        ba = ((y1 - y0) * (x1 - x0)).astype(float); ios = ih * iw / (np.minimum(ba[:, None], ba[None]) + 1e-9)
        m = v[:, None] & v[None]; co += m; tc += C & m; bi += ios * m; ds += np.hypot(cy[:, None] - cy[None], cx[:, None] - cx[None]) * m
    out = []
    for a in range(n):
        for b in range(a + 1, n):
            k = co[a, b]
            if k == 0: continue
            box, tch = bi[a, b] / k, tc[a, b] / k
            out.append((not (box > 0 or tch > 0), -box * k / T, -tch * k / T, -k / T, ds[a, b] / k, a, b, int(round(9 * tch)), int(round(9 * min(box, 1.0)))))
    out.sort()
    return [[a, b, t_, b_] for *_, a, b, t_, b_ in out[:K]]
if UNORD: pair_table = pair_table_v2                                   # prepare_video's label-free pair list becomes table v2 (D4 only)
def src_of(n, v):
    S = SRCS[n]; src = VideoSrc(v, S["masks"][v], list_frames(S["root"], v), S["meta"][v]["fps_eff"]); ob = OBJ_PICK.get(f"{base_name(n)}/{v}")
    if ob: assert len(set(ob)) == len(ob) <= K_MARKS and max(ob) < src.no; src.kept = [int(x) for x in ob]     # the pair file must use positions in this list
    return src
def cand_pairs(n, v, nobj, prep=None):
    if UNORD: return [(int(a), int(b)) for a, b, *_ in prep["pairs"][:N_SLOTS] if int(a) < nobj and int(b) < nobj and int(a) != int(b)]
    key = f"{base_name(n)}/{v}"
    if key in PAIRS: return [(int(a), int(b)) for a, b, *_ in PAIRS[key] if int(a) < nobj and int(b) < nobj and int(a) != int(b)][:N_SLOTS]
    assert os.environ.get("D_PAIRS_FALLBACK") == "1", f"no candidate pairs for {key}"
    return [(a, b) for a in range(nobj) for b in range(nobj) if a != b][:N_SLOTS]          # smoke only (mini pack is not in pairs45)
def rels_of(L, kept):
    pos = {o: i for i, o in enumerate(kept)}
    return [(pos[int(r[0])], str(r[1]), pos[int(r[2])], r[3]) for r in json.loads(L["relationships"]) if int(r[0]) in pos and int(r[2]) in pos and int(r[0]) != int(r[2])]
MARK_SHUFFLE = os.environ.get("MARK_SHUFFLE") == "1"                 # Step 3 (RESEARCH_LOG 193): per-video permutation of mark ids within 1..n
def mark_perm(n_, v, nobj):
    if not MARK_SHUFFLE: return list(range(nobj))
    return random.Random(f"perm|{base_name(n_)}|{v}").sample(range(nobj), nobj)    # pi[j] = mark index (0-based) of object position j
def slot_target(rels, a, b, pi=None):
    pi = pi or list(range(max([a, b] + [max(s, o) for s, _, o, _ in rels] + [0]) + 1))
    mine = [[pi[s] + 1, p, pi[o] + 1, sp] for s, p, o, sp in rels if (s == a and o == b) or (UNORD and s == b and o == a)]
    while True:
        t = T_(" " + json.dumps(mine)) + [IM_END]
        if len(t) <= SLOT_MAXTOK or not mine: return t
        mine = mine[:-1]
def chat(prep, turns):
    n = len(prep["kept"]); t = build_chat(proc, n, turns)
    if not BOX_REF: return t
    ln = objects_line(n) + "\n"; assert t.count(ln) == 1
    return t.replace(ln, boxes_line(dict(prep, cover=prep.get("num_cover", prep["cover"])), max(2, min(8, 160 // n))))   # at most ~160 boxes, on the marks' own 28-px grid
def prefill_enc(prep, task_text):
    text = chat(prep, [(task_text, None)])
    return proc(text=[text], videos=[prep["frames"]], return_tensors="pt", videos_kwargs=dict(fps=prep["fps_used"], do_sample_frames=False, min_pixels=28 * 28, max_pixels=10 ** 8))
def rope_pos(enc):
    p, _ = model.model.get_rope_index(enc["input_ids"], None, enc["video_grid_thw"], enc.get("second_per_grid_ts"), enc["attention_mask"]); return p
HID = 10 ** 6                                                          # "step" of an end token: at decode it is never fed, so no other slot may see it
def block_mask(slot_ids, dtype, see=None, step=None):
    """see (list arm with side branches only): row r also sees the list tokens (slot id 0) before absolute position see[r].
    step (JOINT_SLOTS only): decoding step at which a pair token is fed (0 = the pair's prompt, HID = its end token), -1 prefill, -2 name slots; a pair token also sees the pair tokens fed before it."""
    L = slot_ids.shape[0]; Lp = (L + 15) // 16 * 16; q = slot_ids[:, None]; k = slot_ids[None, :]
    ok = torch.ones(L, L, dtype=torch.bool, device=slot_ids.device).tril_()
    if not SEE_ALL: ok = ok & ((k == -1) | (k == q) | ((k == 0) & (torch.arange(L, device=see.device)[None, :] < see[:, None])) if see is not None else (k == -1) | (k == q))
    if step is not None:
        r_, c_ = step[:, None], step[None, :]; ok = ok | ((r_ >= 0) & (c_ >= 0) & (c_ < HID) & ((c_ < r_) | ((c_ == r_) & torch.ones_like(ok).tril_(-1))))
    m = torch.full((Lp, Lp), torch.finfo(dtype).min, dtype=dtype, device=slot_ids.device); m[:L, :L].masked_fill_(ok, 0)
    return m[None, None, :L, :L]
# ---- graph arm (CTL): the same task prompt, words and shuffled numbers as the other arms
TASK_GRAPH_REL = "List the relationships in the style of academic relationship datasets. " + TASK_GRAPH
def ctl_task(lst): assert lst in (None, "REL"), "word lists are not supported in the graph arm"; return TASK_GRAPH if lst is None else TASK_GRAPH_REL
def ctl_target(L, kept, pi, node_only=False):
    """-> (answer text, number of relations, start of the relationships part if it carries no labels). Objects in number order; relations by (subject, object) number: some sources sort their labels
    by the original object number, which the model cannot see after the shuffle, so label order would look random to it. Relations of one pair stay in label order, as in the slots."""
    nm = names_of(json.loads(L["objects"]) if isinstance(L["objects"], str) else L["objects"]); objs = [{f"object {pi[j] + 1}": nm.get(kept[j], "object")} for j in np.argsort(pi)]
    rels = [] if node_only else sorted(([pi[s] + 1, nrm(p) if VOCAB else p, pi[o] + 1, sp] for s, p, o, sp in rels_of(L, kept)), key=lambda r: (r[0], r[2]))
    t = json.dumps({"objects": objs, "relationships": rels})
    while rels and len(T_(t)) > CTL_MAXTOK: rels = rels[:max(0, len(rels) - 1 - len(rels) // 50)]; t = json.dumps({"objects": objs, "relationships": rels})
    return t, len(rels), t.index('"relationships"') if node_only else None
# ---- per-video training example (CPU worker)
AUG_SUB_P = float(os.environ.get("AUG_SUB_P", "0"))                   # S2 (RESEARCH_LOG 192): temporal-subsampling augmentation with the frame clock
def clock_t(t, ft):                                                    # real seconds -> frame-clock units (inverse of back_t), clamped to the fed frames
    ft = np.asarray(ft, float); return float(np.interp(float(t), ft, np.arange(len(ft))))
def aug_choice(n, v, nf):
    if AUG_SUB_P <= 0 or random.Random(f"aug|{base_name(n)}|{v}").random() >= AUG_P_EFF(): return 0
    k = random.Random(f"augk|{base_name(n)}|{v}").choice((2, 3)); return k if len(range(0, nf, k)) >= 4 else 0
AUG_P_EFF = lambda: AUG_SUB_P
def prep_train(it):
    n, v = it
    try:
        src = src_of(n, v); k_aug = aug_choice(n, v, len(src.frames)) if ARM_D in ("SG", "SEQ") else 0
        if k_aug:                                                      # every k-th fed frame (masks follow), real-second frame times kept
            src.rows = src.rows[::k_aug]; src.frames = src.frames[::k_aug]; src.fps = src.fps / k_aug
        prep = prepare_video(src, MAX_FRAMES, MAX_PIXELS)
        if k_aug: prep["fps_used"] = 1.0; prep["time_norm"] = True     # declared 1 fps = the decode-time frame clock
        mm = mark_map(prep["cover"]); kept = prep["kept"]; L = SRCS[n]["labels"][v]
        pi = mark_perm(n, v, len(kept))
        if MARK_SHUFFLE:                                               # object position j is drawn with mark pi[j]; numbering stays contiguous 1..n
            mm2 = torch.zeros_like(mm); mm2[:, pi] = mm[:, :len(kept)]
            assert sorted(pi) == list(range(len(kept))) and all(torch.equal(mm2[:, pi[j]], mm[:, j]) for j in range(len(kept))) and not mm2[:, len(kept):].any()
            mm = mm2
        if BOX_REF: prep["num_cover"] = prep["cover"][..., np.argsort(pi)]; mm = torch.zeros_like(mm)     # box list in the order of the (shuffled) object numbers
        if not kept: raise ValueError("no objects")
        node_only = base_name(n) in NODE_ONLY
        if not node_only and not cand_pairs(n, v, len(kept), prep): raise ValueError("no candidate pairs")   # same rule in both arms: same training videos
        if ARM_D == "CTL":
            assert not PSEUDO_SOFT, "the graph arm cannot use soft targets: PSEUDO_SOFT=0 (copies become hard labels at PSEUDO_TAU)"
            tgt, n_rel, cutc = ctl_target(L, kept, pi, node_only); text = chat(prep, [(ctl_task(vocab_train(n, v) if VOCAB else None), tgt)])
            enc = proc(text=[text], videos=[prep["frames"]], return_tensors="pt", videos_kwargs=dict(fps=prep["fps_used"], do_sample_frames=False, min_pixels=28 * 28, max_pixels=10 ** 8))
            lab = assistant_labels(enc["input_ids"])
            if cutc is not None:                                       # object-only source (VIPSeg): it has no relation labels, so no loss on '"relationships": []'
                of = tok(tgt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]; w_ = (lab[0] != -100).nonzero().flatten(); assert len(w_) == len(of) + 1, (len(w_), len(of))
                lab[0, w_[[i for i, (a_, _) in enumerate(of) if a_ >= cutc] + [len(of)]]] = -100
            return n, v, dict(enc=enc, mm=mm, labels=lab, n_slots=0, n_pos=n_rel)
        _vl = vocab_train(n, v) if VOCAB else None
        enc = prefill_enc(prep, task_with(_vl) if VOCAB else TASK_SG); ids0 = enc["input_ids"]; L0 = ids0.shape[1]; pos0 = rope_pos(enc); start = int(pos0.max()) + 1
        rels = rels_of(L, kept)
        if VOCAB:                                                      # normalised predicates; listed mode keeps only in-list relations
            rels = [(s_, nrm(p_), o_, sp_) for s_, p_, o_, sp_ in rels]
            if isinstance(_vl, list): _vs = set(_vl); rels = [x for x in rels if x[1] in _vs]; assert all(x[1] in _vs for x in rels)
            if os.environ.get("VOCAB_LOG") == "1": print("VOCABEX", n, v, "list", _vl if not isinstance(_vl, list) else len(_vl), (_vl if isinstance(_vl, list) else [])[:6], "rels", len(rels), flush=True)
        if k_aug: rels = [(s_, p_, o_, [[round(clock_t(a_, prep["times"]), 1), round(clock_t(b_, prep["times"]), 1)] for a_, b_ in sp_]) for s_, p_, o_, sp_ in rels]
        if k_aug and os.environ.get("AUG_LOG") == "1": print("AUG", n, v, "k", k_aug, "fed", len(prep["times"]), "times", [round(x, 2) for x in prep["times"][:4]], "rel0", rels[:1], flush=True)
        ids, sid, pp, lab_pos, lab_tgt, lab_kind, lab_off, lab_soft, lab_w = [], [], [], [], [], [], [], [], []; g = L0; npos = 0; SOFT_ = L.get("_soft") if PSEUDO_SOFT else None
        top_ = [] if node_only else cand_pairs(n, v, len(kept), prep); kinds_ = [(0, 0.0)] * len(top_)
        if EXTRA_SLOTS and not node_only:                              # Option A (193 amendment): every labelled pair outside the proposer's pairs +
            labp_ = {(s_, o_) for s_, _, o_, _ in rels}; tops_ = set(top_)  # Bernoulli negatives per label-free stratum of proposer rank (46-150 | rest),
            nob_ = len(kept); key_ = f"{base_name(n)}/{v}"              # q_b = min(1, EXTRA_NEG / |S_b|) over ALL pairs of the stratum; abstain logit -
            rk_ = [(int(a_), int(b_)) for a_, b_, *_ in PAIRS.get(key_, []) if int(a_) < nob_ and int(b_) < nob_ and int(a_) != int(b_)]   # log(1/q_b)
            s1_ = [p_ for p_ in rk_[N_SLOTS:EXTRA_R1] if p_ not in tops_]; s1s_ = set(s1_)
            s2_ = [(a_, b_) for a_ in range(nob_) for b_ in range(nob_) if a_ != b_ and (a_, b_) not in tops_ and (a_, b_) not in s1s_]
            r_ = random.Random(f"neg|{base_name(n)}|{v}")
            for S_ in (s1_, s2_):
                if not S_: continue
                q_ = min(1.0, EXTRA_NEG / len(S_)); ex_ = [p_ for p_ in S_ if (r_.random() < q_) or p_ in labp_]   # draw for every pair: label-free
                top_ = top_ + ex_; kinds_ = kinds_ + [(2, 0.0 if NO_NEG_CORR else math.log(1 / q_))] * len(ex_)
                if os.environ.get("EXTRA_LOG") == "1": print("EXTRA", n, v, "stratum", len(S_), "q", round(q_, 4), "delta", round(math.log(1 / q_), 3), "slots", len(ex_), "pos", sum(p_ in labp_ for p_ in ex_), flush=True)
        lab_slot, side, stp = [], [], [-1] * L0                         # stp: see block_mask; lab_slot: which pair / object a target token belongs to (read by the tests only)
        for si, (a, b) in enumerate(top_):
            inp = EDGE_A + obj_ref(pi[a]) + EDGE_B + obj_ref(pi[b]) + EDGE_C; tgt = slot_target(rels, a, b, pi); npos += tgt[:len(NONE_IDS)] != NONE_IDS
            if MARK_SHUFFLE and tgt[:len(NONE_IDS)] != NONE_IDS:          # smoke-asserted invariant: slot marks == target object numbers
                _tj = json.loads(tok.decode(tgt[:-1]))
                assert all(x[0] == pi[a] + 1 and x[2] == pi[b] + 1 for x in _tj), ("pi(a)->pi(b) mismatch", n, v, a, b, pi[a], pi[b], _tj[:2])
            t_ = SOFT_.get((kept[a], kept[b])) if SOFT_ is not None and kinds_[si][0] == 0 else None   # soft only on proposer slots Step 3 decoded
            # List arm, soft copy whose teacher says "no relation" (P(" []") >= .5) but whose text is still a (down-weighted) target: later pairs must see the committed answer " []",
            # as in seq_decode, not that text. The text goes on a side branch that sees the list only up to its own prompt. Same targets and weights as in the slots arm.
            br_ = ARM_D == "SEQ" and t_ is not None and t_ >= 0.5 and tgt[0] != NONE_T0
            if br_: side.append((si, tgt, len(ids) + len(inp), t_))
            toks = inp + ([NONE_T0, IM_END] if br_ else tgt); p0_ = start + len(ids) if ARM_D == "SEQ" else start   # SEQ (RESEARCH_LOG 234): one sequential list
            ids += toks; sid += [0 if ARM_D == "SEQ" else si] * len(toks); pp += list(range(p0_, p0_ + len(toks))); stp += [0] * len(inp) + list(range(1, len(tgt))) + [HID]
            if SOFT_ is not None and kinds_[si][0] == 0: SOFT_STATS["soft" if t_ is not None else "hard_missing"] += 1
            for j in range(1 if br_ else len(tgt)):
                lab_slot.append(si); lab_pos.append(g + len(inp) + j - 1); lab_tgt.append(tgt[j]); lab_kind.append(kinds_[si][0]); lab_off.append(kinds_[si][1] if j == 0 else 0.0)
                lab_soft.append(-1.0 if t_ is None or j else t_); lab_w.append(1.0 if t_ is None or not j else 1.0 - t_)
            g += len(toks)
        see = [0] * len(ids)
        for bi, (si, tgt, c_, t_) in enumerate(side):                  # branch tokens: positions continue after the pair's own prompt
            ids += tgt; sid += [1 + bi] * len(tgt); see += [L0 + c_] * len(tgt); pp += list(range(start + c_, start + c_ + len(tgt)))
            for j in range(1, len(tgt)): lab_slot.append(si); lab_pos.append(g + j - 1); lab_tgt.append(tgt[j]); lab_kind.append(0); lab_off.append(0.0); lab_soft.append(-1.0); lab_w.append(1.0 - t_)
            g += len(tgt)
        if NODE:                                                       # node slot j: "Object <mark pi[j]>:" -> " name"
            nm_ = names_of(json.loads(L["objects"]) if isinstance(L["objects"], str) else L["objects"]); si0 = max(sid) + 1 if sid else 0
            for j, ob in enumerate(kept):
                inp = NODE_A + node_ref(pi[j]) + NODE_C; tgt = T_(" " + nm_.get(ob, "object").strip()[:60]) + [IM_END]
                toks = inp + tgt; ids += toks; sid += [si0 + j] * len(toks); stp += [-2] * len(toks); pp += list(range(start, start + len(toks)))
                for t_ in range(len(tgt)): lab_slot.append(len(top_) + j); lab_pos.append(g + len(inp) + t_ - 1); lab_tgt.append(tgt[t_]); lab_kind.append(1); lab_off.append(0.0); lab_soft.append(-1.0); lab_w.append(1.0)
                g += len(toks)
        if not ids: raise ValueError("no candidate pairs")
        full = torch.cat([ids0, torch.tensor([ids])], 1); P = torch.cat([pos0, torch.tensor(pp).view(1, 1, -1).expand(3, 1, -1)], 2)
        enc = {k: x for k, x in enc.items() if k != "attention_mask"}; enc["input_ids"] = full
        return n, v, dict(enc=enc, mm=mm, pos=P, slot_ids=torch.tensor([-1] * L0 + sid), lab_pos=torch.tensor(lab_pos), lab_tgt=torch.tensor(lab_tgt), L0=L0,
                          n_slots=len(set(sid)) if ARM_D != "SEQ" else len(top_) + len(kept), n_pos=int(npos), lab_kind=torch.tensor(lab_kind), lab_off=torch.tensor(lab_off), lab_soft=torch.tensor(lab_soft), lab_w=torch.tensor(lab_w),
                          n_extra=sum(k_ == 2 for k_, _ in kinds_), lab_slot=torch.tensor(lab_slot), top=top_, see=torch.tensor([0] * L0 + see + [0] * (len(ids) - len(see))) if side else None, **(dict(step=torch.tensor(stp)) if JOINT else {}))
    except Exception as e: return n, v, e
def sg_forward(encd, ex):
    sl = ex["slot_ids"].to(dev); bm = block_mask(sl, model.dtype, ex["see"].to(dev) if ex.get("see") is not None else None, ex["step"].to(dev) if ex.get("step") is not None else None)
    if FAST and fast_train.ON["attn"]: bm = fast_train.plan(bm)
    out = model.model(input_ids=encd["input_ids"], pixel_values_videos=encd["pixel_values_videos"], video_grid_thw=encd["video_grid_thw"],
                      second_per_grid_ts=encd.get("second_per_grid_ts"), position_ids=ex["pos"].to(dev), attention_mask=bm,
                      use_cache=False, return_dict=True)
    return out.last_hidden_state[0]
def soft_ce(lg, ce, soft, w):
    """RESEARCH_LOG 227: where soft >= 0 (first token of a plain-copy slot), replace the hard CE by the binary CE between the model's P(" []") and
    Step 3's P(" []"); every token is then weighted by w (content tokens: Step 3's p_emit; everything else 1)."""
    m = soft >= 0; ln = F.log_softmax(lg, -1)[:, NONE_T0]; l1 = torch.log1p(-ln.exp().clamp(max=1 - 1e-6))
    bce = -(soft * ln + (1 - soft) * l1); return torch.where(m, bce, ce) * w
def loss_of(ex):
    encd = {k: x.to(dev) for k, x in ex["enc"].items()}
    if "pixel_values_videos" in encd: encd["pixel_values_videos"] = encd["pixel_values_videos"].to(model.dtype)
    tm.maps = [ex["mm"].to(dev)]; tm.cache = None; model.model.rope_deltas = None
    try:
        if ARM_D == "CTL": return answer_loss(model, encd, ex["labels"])
        H = sg_forward(encd, ex); lp = ex["lab_pos"].to(dev)
        lg = model.lm_head(H[lp]).float(); kd = ex["lab_kind"].to(dev)
        if "lab_off" in ex and bool(ex["lab_off"].any()): lg[:, NONE_T0] = lg[:, NONE_T0] - ex["lab_off"].to(dev)   # prior correction, first token only
        ce = F.cross_entropy(lg, ex["lab_tgt"].to(dev), reduction="none"); kd = torch.where(kd == 2, torch.zeros_like(kd), kd)
        if "lab_soft" in ex and bool((ex["lab_soft"] >= 0).any()): ce = soft_ce(lg, ce, ex["lab_soft"].to(dev), ex["lab_w"].to(dev))
        LAST_PARTS.clear(); LAST_PARTS.update({nm: float(ce[kd == i].mean()) for i, nm in ((0, "loss_edge"), (1, "loss_node")) if (kd == i).any()})
        if (kd == 1).any() and (kd == 0).any(): return ce[kd == 0].mean() + LAMBDA_NODE * ce[kd == 1].mean()
        return ce.mean() if (kd == 0).any() else LAMBDA_NODE * ce.mean()
    finally: tm.maps = None
# ---- slot isolation / parity self-test (SG): perturbing slot a never changes slot b; slot b alone == slot b among all slots
@torch.no_grad()
def d_selftest(ex):
    encd = {k: x.to(dev) for k, x in ex["enc"].items()}
    if "pixel_values_videos" in encd: encd["pixel_values_videos"] = encd["pixel_values_videos"].to(model.dtype)
    sl = ex["slot_ids"]; L0 = ex["L0"]; S = sorted(set(sl[L0:].tolist()))
    if len(S) < 2: return None
    see = ex.get("see")
    if see is not None and int(see[sl == S[-1]].max()) > 0: return None         # list arm without node slots: nothing isolated to test
    stp = ex.get("step")
    if stp is not None and int(stp[sl == S[-1]].min()) > -2: return None        # joint slots without name slots: the same. With them: a name slot must not feel a pair slot
    def fwd(ids, slots_keep):
        keep = torch.tensor([s_ == -1 or s_ in slots_keep for s_ in sl.tolist()]); e2 = dict(encd); e2["input_ids"] = ids[:, keep.to(ids.device)]
        ex2 = dict(slot_ids=sl[keep], pos=ex["pos"][:, :, keep], see=None if see is None else see[keep], step=None if stp is None else stp[keep]); tm.maps = [ex["mm"].to(dev)]; tm.cache = None; model.model.rope_deltas = None
        try: return sg_forward(e2, ex2).float(), keep
        finally: tm.maps = None
    a_, b_ = S[0], S[-1]; ids = encd["input_ids"]
    fwd(ids, set(S))                                                   # warm-up: the first forward rescales the marks (smoke / fresh marks)
    h_all, _ = fwd(ids, set(S)); ids2 = ids.clone(); pa = (sl == a_).nonzero().flatten(); ids2[0, pa[-2:]] = 1234
    h_pert, _ = fwd(ids2, set(S)); pb = (sl == b_).nonzero().flatten()
    leak = (h_all[pb] - h_pert[pb]).abs().max().item(); selfc = (h_all[pa] - h_pert[pa]).abs().max().item()
    h_one, keep = fwd(ids, {b_}); idx_one = (sl[keep] == b_).nonzero().flatten()
    alone = ((h_one[idx_one] - h_all[pb]).abs().max() / h_all[pb].abs().max()).item()
    res = dict(slots=len(S), leak=leak, self_change=selfc, slot_alone_vs_all_rel=alone); say("SELFTEST", json.dumps(res))
    tol = 1e-4 if LOCAL else 3e-2
    assert selfc > 0 and leak <= 1e-6 * max(selfc, 1) + (0 if LOCAL else 1e-3 * selfc), f"SELFTEST FAILED: slot leak {res}"
    assert alone <= tol, f"SELFTEST FAILED: a slot alone differs from the same slot among all slots {res}"
    return res
# ---- D2: top-45 pairs for the calibration videos (devc) from the SAME tree (refit on the training dumps, B1 settings)
def d2_devc_pairs():
    ns = {}; hs = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kt_heads.py")).read()
    os.environ["KT_DUMPS"] = ",".join(sorted(glob.glob(os.environ.get("KT_DUMPS_GLOB", "/kaggle/input/**/kt/dump_s*_*.pt"), recursive=True)))
    assert os.environ["KT_DUMPS"], "D2 needs the ktdump outputs"
    exec(hs[:hs.index("class PairNet")], ns)
    from sklearn.ensemble import HistGradientBoostingClassifier
    Dtr = [dict(zip(("X", "Y", "P", "nlab"), ns["ord_feats"](r_))) for r_ in ns["TR"]]
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(np.concatenate([d["X"] for d in Dtr if len(d["X"])]), np.concatenate([d["Y"] for d in Dtr if len(d["X"])]))
    def top(r_):
        X, Y, P, _ = ns["ord_feats"](r_)
        if not len(X): return []
        sc = m.predict_proba(X)[:, 1]; o = np.argsort(-sc, kind="stable")[:N_SLOTS]; return [[int(P[i][0]), int(P[i][1]), round(float(sc[i]), 4)] for i in o]
    import sklearn
    ov, ex_ = [], 0
    for r_ in ns["DV"]:
        A = [tuple(x[:2]) for x in top(r_)]; B = [tuple(x[:2]) for x in PAIRS.get(f'{r_["source"]}/{r_["video_id"]}', [])]
        ov.append(len(set(A) & set(B)) / max(len(set(A) | set(B)), 1)); ex_ += A == B
    say("D2 tree check (sklearn", sklearn.__version__, "): dev top-45 pair lists identical", ex_, "of", len(ov), "| mean Jaccard", round(float(np.mean(ov)), 4), "| min", round(float(np.min(ov)), 4))
    assert float(np.mean(ov)) >= 0.95, "refit tree differs from the one that made pairs45.json"
    k = 0
    for n_, v_, role in DEVS:
        if role != "devc": continue
        try:
            S = SRCS[n_]; src = src_of(n_, v_); idx = pick_frames(len(src.frames), MAX_FRAMES); G = frame_geom(src, idx); P22, F22 = static22(S["masks"][v_])
            r_ = dict(n=len(src.kept), geom=torch.from_numpy(G).half(), pairs22=P22, f22=torch.tensor(F22, dtype=torch.float32) if F22 else torch.zeros(0, 22), G={})
            PAIRS[f"{n_}/{v_}"] = top(r_); k += 1
        except Exception as e: say("devc pair err", n_, v_, repr(e)[:150])
    say("D2 devc pairs for", k, "videos")
if D_MODE in ("D2", "D3"):                                             # devc / devf pairs made on sbilab by the tree that made pairs45.json (kt_pairs_devc.py)
    _rl = "devc" if D_MODE == "D2" else "devf"
    _nd = sum(f"{base_name(n_)}/{v_}" in PAIRS for n_, v_, r_ in DEVS if r_ == _rl); say(D_MODE, _rl, "videos with tree pairs:", _nd, "of", sum(r_ == _rl for _, _, r_ in DEVS))
    assert _nd >= float(os.environ.get("D2_MIN_FRAC", "0.95")) * sum(r_ == _rl for _, _, r_ in DEVS), "PAIRS45 must be pairs45_d2.json in D2 mode"
# ---- model: v1 LoRA (unmerged, trainable) + v1 marks
if os.environ.get("INIT_SEED"): torch.manual_seed(int(os.environ["INIT_SEED"]) + 1)   # ablations: same fresh LoRA in every arm
nl = apply_lora(lm, r=LORA_R, alpha=2 * LORA_R, freeze=model)
if not LOCAL and QS_LORA != "none": load_lora_state_dict(lm, torch.load(QS_LORA, map_location=dev)); tm.M.data.copy_(torch.load(QS_MARKS, map_location=dev)); tm.scaled = True
if QS_LORA == "none": say("LORA none: fresh LoRA (B = 0) and fresh marks (orthogonal, scaled to half a visual token's norm at the first forward), as in RESEARCH_LOG 199; a decode or resume overwrites them")
model.to(dev); tm.to(dev); LORAS = lora_params(lm); tm.M.requires_grad_(True)
say("LoRA layers", nl, "params (M)", round(sum(p.numel() for p in LORAS) / 1e6, 1))
FAST = os.environ.get("FAST_TRAIN", "0") == "1"                        # the same training step computed faster (core/fast_train.py): same loss, gradient, order and number of steps
if FAST: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fast_train; fast_train.install(model)
# ---- training
def prep_item(it):
    b = dict(SOFT_STATS); n, v, ex = prep_train(it); d = {k: SOFT_STATS[k] - b.get(k, 0) for k in SOFT_STATS}
    return n, v, (RuntimeError(f"{type(ex).__name__}: {ex}") if isinstance(ex, Exception) else ex), d
def prepared(items, workers):
    """(source, video, example) of every item, in the order of the list. FAST: prepared in processes, because prep_train is mostly Python: 12 threads prepare no more videos per second than one, and slow the training thread down."""
    if FAST:
        import resource, tempfile; tempfile.tempdir = "/dev/shm" if os.path.isdir("/dev/shm") else None                       # the workers' sockets: on the NAS they cannot be removed at the end
        lim = resource.getrlimit(resource.RLIMIT_NOFILE); resource.setrlimit(resource.RLIMIT_NOFILE, (lim[1], lim[1])); gc.collect(); gc.freeze()
        for n, v, ex, d in torch.utils.data.DataLoader(_Items(items), batch_size=None, num_workers=workers, prefetch_factor=max(2, 48 // workers), collate_fn=_same, worker_init_fn=_one_thread, multiprocessing_context="fork"): SOFT_STATS.update(d); yield n, v, ex
        return
    with ThreadPoolExecutor(workers) as exe:
        futs = collections.deque(exe.submit(prep_train, it) for it in items[:48]); nxt = 48
        while futs:
            r = futs.popleft().result()
            if nxt < len(items): futs.append(exe.submit(prep_train, items[nxt])); nxt += 1
            yield r
class _Items(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return prep_item(self.items[i])
def _same(x): return x
def _one_thread(_): torch.set_num_threads(1); os.environ["TOKENIZERS_PARALLELISM"] = "false"
def fast_step(ex):
    """loss_of and its backward. The gradient collected so far is set aside, so a video that does not fit is simply done again with every layer recomputed, as the slower code always does."""
    fast_train.first_step(model); P_ = LORAS + [tm.M]; old = [p.grad for p in P_]; n_ = fast_train.n_ckpt(model, ex["enc"]["input_ids"].shape[1], len(ex["lab_pos"]) if "lab_pos" in ex else int((ex["labels"] != -100).sum())); NL_ = len(fast_train.layers_of(model))
    while True:
        for p in P_: p.grad = None
        fast_train.set_ckpt(model, n_)
        try:
            loss = loss_of(ex); (loss / D_ACCUM).backward(); loss = loss.detach(); fast_train.G["done"] = fast_train.G.get("done", 0) + 1
            if n_ < NL_ and str(fast_train.G["done"]) in os.environ.get("FAST_TEST_OOM", "").split(","): raise torch.OutOfMemoryError("test")        # tests only: as if the video had not fitted
            break
        except torch.OutOfMemoryError:
            for p, g in zip(P_, old): p.grad = g
            if n_ >= NL_: raise
        loss = None; torch.cuda.empty_cache(); fast_train.G["room"] *= 0.85; say("did not fit with", NL_ - n_, "layers kept: done again with all layers recomputed; tokens", ex["enc"]["input_ids"].shape[1]); n_ = NL_
    with torch.no_grad():
        for p, g in zip(P_, old):
            if g is not None: p.grad = g if p.grad is None else g.add_(p.grad)
    return loss
def run_train():
    if D_MODE in ("D2", "D3") and os.environ.get("D_WEIGHTS_GLOB") == "none": say("NO trained weights: the untouched base model (LoRA B = 0)"); return   # zero-shot rows
    if D_MODE in ("D2", "D3"):
        w = sorted(glob.glob(os.environ.get("D_WEIGHTS_GLOB", f"/kaggle/input/**/D_{ARM_D}_lora.pt"), recursive=True)); assert w, f"{D_MODE} needs D_{ARM_D}_lora.pt from ktd-{ARM_D.lower()}-s1"
        load_lora_state_dict(lm, torch.load(w[0], map_location=dev)); tm.M.data.copy_(torch.load(os.path.join(os.path.dirname(w[0]), os.path.basename(w[0]).replace("_lora", "_marks")), map_location=dev)); tm.scaled = True
        say(D_MODE, ": loaded trained", ARM_D, "weights", w[0]); return
    if all(os.path.exists(f"{OUT}/D_{ARM_D}_{x}") for x in ("lora.pt", "marks.pt", "train.json")):        # a kill between the final files: train on from the last state
        load_lora_state_dict(lm, torch.load(f"{OUT}/D_{ARM_D}_lora.pt", map_location=dev)); tm.M.data.copy_(torch.load(f"{OUT}/D_{ARM_D}_marks.pt", map_location=dev)); tm.scaled = True   # saved marks are already scaled
        say("weights exist: loaded, skip training"); return
    opt = torch.optim.AdamW([{"params": LORAS, "lr": D_LR}, {"params": [tm.M], "lr": D_LR_MARK}], weight_decay=0.0)
    total = max(1, math.ceil(len(TRAIN) / D_ACCUM)); warm = max(1, total // 20)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    for f_ in glob.glob(f"{OUT}/D_*_PARTIAL"): os.remove(f_)
    ST_PATH = f"{OUT}/D_{ARM_D}_state.pt"; MILES = [int(x) for x in os.environ.get("MILESTONES", "").split(",") if x]
    cand = [ST_PATH] + ([f"{os.environ['KG_RESUME']}/out/D_{ARM_D}_state.pt"] if os.environ.get("KG_RESUME") else []) + \
           sorted(glob.glob(os.environ.get("RESUME_GLOB", "/nonexistent")))
    rs = next((c for c in cand if os.path.exists(c)), None); consumed0 = 0; step0 = 0; stats0 = {}; lost = dict(oom=[], prep_err=[], dropped=[]); since = []      # since: videos whose gradient waits for the next step
    if rs:
        st = torch.load(rs, map_location=dev, weights_only=False); load_lora_state_dict(lm, st["lora"]); tm.M.data.copy_(st["marks"]); tm.scaled = True
        opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"]); consumed0, step0, stats0 = st["consumed"], st["step"], st["stats"]; lost.update(st.get("lost", {}))
        assert st["n_train"] == len(TRAIN) and st["train_head"] == [list(x) for x in TRAIN[:3]], "resume: TRAIN list differs"
        say("RESUMED from", rs, "consumed", consumed0, "step", step0, "lr", sch.get_last_lr())
    def save_state(consumed, step, stats):
        tmp = ST_PATH + ".tmp"
        torch.save(dict(lora=lora_state_dict(lm), marks=tm.M.detach().cpu(), opt=opt.state_dict(), sch=sch.state_dict(), consumed=consumed, step=step,
                        stats={x: list(y) for x, y in stats.items()}, lost=lost, n_train=len(TRAIN), train_head=[list(x) for x in TRAIN[:3]]), tmp)
        os.replace(tmp, ST_PATH); say("STATE SAVED consumed", consumed, "step", step)
    if not LOCAL: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if FAST: fast_train.start(model)
    model.train(); stats = collections.defaultdict(list, {x: list(y) for x, y in stats0.items()}); k = 0; step = step0; tested = ARM_D not in ("SG", "SEQ"); t0 = time.time()
    consumed = consumed0; at_step = consumed0; partial = False; CK = int(os.environ.get("CKPT_STEPS", "250")); STOP_AFTER = int(os.environ.get("STOP_AFTER_CONSUMED", "0"))
    with contextlib.closing(prepared(TRAIN[consumed0:], int(os.environ.get("WORKERS", 12)))) as items_:
        for n, v, ex in items_:
            consumed += 1
            if isinstance(ex, Exception):
                lost["prep_err"].append(f"{base_name(n)}/{v}"); say("PREP ERR", n, v, repr(ex)[:200])
                if "no candidate pairs" not in repr(ex): _HARD_ERR.append(1)
                assert len(_HARD_ERR) <= 50, "FAIL FAST: > 50 training items failed PREP for a reason other than 'no candidate pairs'"
                continue
            if not tested:
                model.eval(); r_ = d_selftest(ex); model.train(); tested = r_ is not None
            try:
                loss = fast_step(ex) if FAST else loss_of(ex); FAST or (loss / D_ACCUM).backward(); since.append(f"{base_name(n)}/{v}"); stats["loss"].append(float(loss)); stats["slots"].append(ex["n_slots"]); stats["pos_slots"].append(ex["n_pos"]); stats["extra_slots"].append(ex.get("n_extra", 0))
                for nm_, x_ in LAST_PARTS.items(): stats[nm_].append(x_)
                if os.environ.get("LOSS_TRACE") == "1": print("LOSS_TRACE", consumed, json.dumps(LAST_PARTS), flush=True)
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); lost["oom"].append(f"{base_name(n)}/{v}"); lost["dropped"] += since; since.clear()          # its half-made gradient cannot be told from the others'
                say("OOM", n, v, "| lost so far: too large", len(lost["oom"]), "thrown away with them", len(lost["dropped"])); continue
            k += 1
            if k == 1:
                gl = sum(float(p.grad.abs().sum()) for p in LORAS if p.grad is not None); gm = float(tm.M.grad.abs().sum()) if tm.M.grad is not None else 0.0
                say("GRADCHECK lora", gl, "marks", gm); assert gl > 0 and (gm > 0 or BOX_REF), "no gradient into LoRA or marks"
            if k % D_ACCUM == 0 or consumed == len(TRAIN):
                torch.nn.utils.clip_grad_norm_(LORAS + [tm.M], 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1; since.clear()
                prev_at, at_step = at_step, consumed
                if step % CK == 0: save_state(at_step, step, stats)
                for m_ in MILES:
                    if prev_at < m_ <= at_step:                # milestone weights (dev checkpoints), by training videos consumed
                        torch.save(lora_state_dict(lm), f"{OUT}/D_{ARM_D}_lora_v{m_}.pt"); torch.save(tm.M.detach().cpu(), f"{OUT}/D_{ARM_D}_marks_v{m_}.pt"); say("MILESTONE", m_)
                if step % 10 == 0 or step == 1:
                    print("KG_PROGRESS", at_step, "|", json.dumps({"step": step, "of": total, "s_per_video": round((time.time() - t0) / k, 2), **{x: round(float(np.mean(y[-80:])), 4) for x, y in stats.items()}}), flush=True)
                    if PSEUDO_SOFT:                                     # 227 fail-fast: every proposer slot of a plain copy must find Step 3's p_none
                        print("SOFT slots", dict(SOFT_STATS), flush=True); assert SOFT_STATS["hard_missing"] <= 0.01 * max(1, sum(SOFT_STATS.values())), "soft targets missing for >1% of plain-copy slots"
            if time.time() > STOP_AT_D or (STOP_AFTER and at_step >= STOP_AFTER and at_step == consumed):
                say("stop: checkpoint at consumed", at_step, "(items since the last step are redone next session)"); opt.zero_grad(set_to_none=True)
                save_state(at_step, step, stats); partial = True; break
    if since and not partial:                                          # the last item(s) of the list failed: the waiting gradients still get their step
        torch.nn.utils.clip_grad_norm_(LORAS + [tm.M], 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
    model.eval()
    if partial:                                                        # kgo contract: unfinished -> job_done false -> chain next session
        open(f"{OUT}/D_{ARM_D}_PARTIAL", "w").write(str(consumed)); say("PARTIAL: exiting for the next session"); sys.exit(0)
    if not LOCAL: model.gradient_checkpointing_disable()
    if FAST: fast_train.stop(model)                                         # decoding runs the plain code
    # items_trained = items whose gradient is in the weights; oom / prep_err / dropped = NUMBER of items lost to memory / not usable / thrown away with an OOM in the same step; the videos are listed in *_videos
    INFO = dict(arm=ARM_D, videos=k, items_trained=len(stats["loss"]) - len(lost["dropped"]), steps=step, train_s=round(time.time() - t0), **{x: round(float(np.mean(y)), 4) for x, y in stats.items()}, **{x: len(y) for x, y in lost.items()}, **{x + "_videos": y for x, y in lost.items()})
    INFO.update(soft_slots=dict(SOFT_STATS)) if PSEUDO_SOFT else None; INFO.update(peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)) if torch.cuda.is_available() else None; 
    def put(name, save): p_ = f"{OUT}/D_{ARM_D}_{name}"; save(p_ + ".tmp"); os.replace(p_ + ".tmp", p_)                    # complete or not there; the LoRA last
    put("marks.pt", lambda p_: torch.save(tm.M.detach().cpu(), p_)); put("train.json", lambda p_: open(p_, "w").write(json.dumps(INFO))); put("lora.pt", lambda p_: torch.save(lora_state_dict(lm), p_)); say("TRAIN DONE", json.dumps(INFO))
# ---- decoding
# ---- RESEARCH_LOG 219: restrict the predicate strings of a slot answer to the task's given list (every quoted string in an answer is a predicate)
def preds_ok(text, words, prefixes):
    q = text.split('"'); return all(x in words for x in q[1:-1:2]) and (len(q) % 2 == 1 or q[-1] in prefixes)
def token_ok(dec, gen, t, words, prefixes):
    if t == IM_END: s = dec(gen); return len(s.split('"')) % 2 == 1 and preds_ok(s, words, prefixes)
    return preds_ok(dec(gen + [t]), words, prefixes)
def pick_ok(dec, gen, row, words, prefixes, k=2000):
    """best-scoring token of this log-prob row that keeps the answer inside the list -> (token, logp) or None"""
    v, i = row.topk(min(k, row.shape[0]))
    for t, lp in zip(i.tolist(), v.tolist()):
        if token_ok(dec, gen, t, words, prefixes): return t, lp
def allow_of(words):
    w = set(words); return w, {x[:i] for x in w for i in range(len(x) + 1)}
PIECE_ = r"\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\]"
CUT_RX = _re.compile(r'\[\s*(-?\d+)\s*,\s*"([^"]+)"\s*,\s*(-?\d+)(?:\s*,\s*(?:\[\s*)?((?:' + PIECE_ + r"\s*,?\s*)*))?")
def cut_answer(txt, times):
    """FIX_CUT: '[[3, "on", 7, [[0, 2], [4, 6], [8' -> [[3, "on", 7, [[0, 2], [4, 6]]]]: the first complete word with its finished time pieces (none finished: the whole clip). FIX_CUT=all: every complete word."""
    out = [[m[1], m[2], m[3], [json.loads(x) for x in _re.findall(PIECE_, m[4] or "")] or [[float(times[0]), float(times[-1])]]] for m in CUT_RX.finditer(txt)]
    return out if FIX_CUT == "all" else out[:1]
def slot_rels(txt, si, a, b, p_none, cut, prep):
    """relations of one slot's answer (0-based positions). cut: the answer reached SLOT_MAXTOK without its end token."""
    out = []; was = False
    try: lst = json.loads(txt)
    except Exception: lst = cut_answer(txt, prep["times"]) if FIX_CUT and cut else []; was = bool(lst)
    for x in lst if isinstance(lst, list) else []:
        try:
            s_, p_, o_, sp = int(x[0]) - 1, str(x[1]), int(x[2]) - 1, [[float(u), float(w)] for u, w in x[3]]
            if {s_, o_} == {a, b}: out.append(dict(s=s_, p=p_, o=o_, spans=sp, slot=si, score=1 - p_none, **({"cut": True} if was else {})))
        except Exception: pass
    return out
@torch.no_grad()
def sg_decode(prep, mm, pairs, task=None, allow=None):
    enc = prefill_enc(prep, task or TASK_SG).to(dev); L0 = enc["input_ids"].shape[1]; pos0 = rope_pos(enc); start = int(pos0.max()) + 1
    if "pixel_values_videos" in enc: enc["pixel_values_videos"] = enc["pixel_values_videos"].to(model.dtype)
    tm.maps = [mm.to(dev)]; tm.cache = None; model.model.rope_deltas = None
    try:
        out = model.model(input_ids=enc["input_ids"], pixel_values_videos=enc["pixel_values_videos"], video_grid_thw=enc["video_grid_thw"],
                          second_per_grid_ts=enc.get("second_per_grid_ts"), position_ids=pos0, attention_mask=torch.ones_like(enc["input_ids"]), use_cache=True, return_dict=True)
    finally: tm.maps = None
    cache = out.past_key_values; cslot = torch.full((L0,), -1, device=dev); S = len(pairs)
    gen = [[] for _ in range(S)]; lps = [[] for _ in range(S)]; plen = [0] * S; done = [False] * S; p_none = [0.0] * S; forced = stuck = 0; dead = set()
    new_ids, new_sl, new_pos = [], [], []; joint = JOINT or SEE_ALL; says_no = set()      # says_no: pairs whose greedy answer is " []"; the others see that, not the answer they are made to write
    for si, (a, b) in enumerate(pairs):
        inp = EDGE_A + obj_ref(a) + EDGE_B + obj_ref(b) + EDGE_C; new_ids += inp; new_sl += [si] * len(inp); new_pos += list(range(start, start + len(inp))); plen[si] = len(inp)
    step = 0; ckd = torch.zeros(L0, dtype=torch.long, device=dev); new_kd = [0] * len(new_ids)       # kinds (joint only): 0 prompt, 1 answer the others see, 2 answer only the pair itself sees
    while new_ids:
        ni = torch.tensor([new_ids], device=dev); ns = torch.tensor(new_sl, device=dev); A = len(new_ids); past = cslot.shape[0]
        mask = torch.cat([(cslot[None] == -1) | (cslot[None] == ns[:, None]), (ns[:, None] == ns[None]) & torch.ones(A, A, dtype=torch.bool, device=dev).tril()], 1)[None, None]
        if joint:
            nk = torch.tensor(new_kd, device=dev); sees = lambda s_, k_: (s_[None] == -1) | torch.where(s_[None] == ns[:, None], (k_[None] == 0) | (k_[None] == nk[:, None]), k_[None] != 2)
            mask = torch.cat([sees(cslot, ckd), sees(ns, nk) & torch.ones(A, A, dtype=torch.bool, device=dev).tril()], 1)[None, None]; ckd = torch.cat([ckd, nk])
        o = model.model(input_ids=ni, position_ids=torch.tensor(new_pos, device=dev).view(1, 1, -1).expand(3, 1, -1), attention_mask=mask, past_key_values=cache,
                        use_cache=True, cache_position=torch.arange(past, past + A, device=dev), return_dict=True)
        cache = o.past_key_values; Hn = o.last_hidden_state[0]; cslot = torch.cat([cslot, ns]); last = {}
        for q, si in enumerate(new_sl):
            if not (joint and new_kd[q] == 1 and si in says_no): last[si] = q           # a committed " []" asks for no next token
        order = sorted(last); lsm = torch.log_softmax(model.lm_head(Hn[[last[si] for si in order]]).float(), -1)
        if step == 0:
            pn = lsm[:, NONE_T0].exp().tolist()
            if joint: says_no = {si for si, no in zip(order, (lsm.argmax(-1) == NONE_T0).tolist()) if no}
            if D_MODE in ("D2", "D3", "D4"): lsm[:, NONE_T0] = -float("inf")                # D2: every slot writes its best non-empty answer; P(none) kept
        am = lsm.argmax(-1); amv = am.tolist(); aml = lsm.gather(1, am[:, None])[:, 0].tolist()
        if allow:
            for r, si in enumerate(order):
                if si in dead or token_ok(tok.decode, gen[si], amv[r], *allow): continue
                got = pick_ok(tok.decode, gen[si], lsm[r], *allow)
                if got: amv[r], aml[r] = got; forced += 1
                else: stuck += 1; dead.add(si)                          # no listed continuation in the top 2000: stop checking this slot
        new_ids, new_sl, new_pos, new_kd = [], [], [], []
        for r, si in enumerate(order):
            if step == 0: p_none[si] = pn[r]
            nx = amv[r]; gen[si].append(nx); lps[si].append(aml[r])
            if step == 0 and si in says_no: new_ids.append(NONE_T0); new_sl.append(si); new_kd.append(1); new_pos.append(start + plen[si])
            if nx == IM_END or len(gen[si]) >= SLOT_MAXTOK: done[si] = True; continue
            new_ids.append(nx); new_sl.append(si); new_kd.append(2 if si in says_no else 1); new_pos.append(start + plen[si] + len(gen[si]) - 1)
        step += 1
    rels = []
    for si, (a, b) in enumerate(pairs):
        rels += slot_rels(tok.decode([t for t in gen[si] if t != IM_END]).strip(), si, a, b, p_none[si], len(gen[si]) >= SLOT_MAXTOK and gen[si][-1] != IM_END, prep)
    res_ = dict(rels=rels, slots=[dict(pair=[a, b], p_none=round(p_none[si], 5), text=tok.decode([t for t in gen[si] if t != IM_END])[:300]) for si, (a, b) in enumerate(pairs)], steps=step)
    if allow: res_.update(forced=forced, stuck=stuck)
    if os.environ.get("D_LOGP") == "1":                               # decode-only readout (user 2026-12-09): output only, decoding above unchanged
        for si, sl_ in enumerate(res_["slots"]): sl_["slp"] = round(float(sum(lps[si])), 4); sl_["ntok"] = len(gen[si]); sl_["lps"] = [round(float(x), 4) for x in lps[si]]; sl_["tok"] = [int(t) for t in gen[si]]
        res_["nodes"] = _node_pass(cache, cslot, start, prep)       # node slots off the SAME prefill cache; each sees only the prefill + itself
    return res_
# ---- RESEARCH_LOG 234: ONE sequential list over the same candidate pairs. Pair k's answer sees the prefill + every earlier pair and its committed answer.
# Commit rule (what later pairs see): SEQ_COMMIT=argmax -> greedy; a float t -> the best non-empty answer iff 1 - P(" []") >= t.
# Runs of " []" are proposed SEQ_CHUNK pairs at a time and verified (exact: a wrong guess is cropped from the cache).
# Every uncommitted pair with 1 - P(" []") >= SEQ_BRANCH also writes its best non-empty answer on a side branch (its own prefix only), so tau can be tuned.
SEQ_COMMIT, SEQ_CHUNK, SEQ_BRANCH = os.environ.get("SEQ_COMMIT", "argmax"), int(os.environ.get("SEQ_CHUNK", "8")), float(os.environ.get("SEQ_BRANCH", "0.01"))
SEQ_CHECK = os.environ.get("SEQ_CHECK") == "1"; assert not SEQ_CHECK or LOCAL, "SEQ_CHECK biases logits: smoke only"
def seq_prompt(a, b): return EDGE_A + obj_ref(a) + EDGE_B + obj_ref(b) + EDGE_C
def seq_bias(lg, sis):                                                 # smoke only: the tiny random model never prefers " []" -> plant it on ~70% of pairs
    if SEQ_CHECK:
        for r, si in enumerate(sis):
            u = random.Random(f"bias|{si}").random(); lg[r, NONE_T0] = lg[r].max() + (5.0 if u < 0.4 else 1.0 if u < 0.7 else -1.0)
    return lg
@torch.no_grad()
def seq_decode(prep, mm, pairs, chunk=None, task=None):
    enc = prefill_enc(prep, task or TASK_SG).to(dev); L0 = enc["input_ids"].shape[1]; pos0 = rope_pos(enc); start = int(pos0.max()) + 1; chunk = chunk or SEQ_CHUNK
    if "pixel_values_videos" in enc: enc["pixel_values_videos"] = enc["pixel_values_videos"].to(model.dtype)
    tm.maps = [mm.to(dev)]; tm.cache = None; model.model.rope_deltas = None
    try:
        out = model.model(input_ids=enc["input_ids"], pixel_values_videos=enc["pixel_values_videos"], video_grid_thw=enc["video_grid_thw"],
                          second_per_grid_ts=enc.get("second_per_grid_ts"), position_ids=pos0, attention_mask=torch.ones_like(enc["input_ids"]), use_cache=True, return_dict=True)
    finally: tm.maps = None
    cache = out.past_key_values; S = len(pairs); nf = 0
    def fwd(toks, pos, mask, past):
        nonlocal nf; nf += 1; A = len(toks)
        return model.model(input_ids=torch.tensor([toks], device=dev), position_ids=torch.tensor(pos, device=dev).view(1, 1, -1).expand(3, 1, -1), attention_mask=mask, past_key_values=cache,
                           use_cache=True, cache_position=torch.arange(past, past + A, device=dev), return_dict=True).last_hidden_state[0]
    def feed(toks, past):                                              # append to the list: sees everything before it
        A = len(toks); m = torch.ones(A, past + A, dtype=torch.bool, device=dev).tril_(past)[None, None]; q = start + past - L0
        return fwd(toks, list(range(q, q + A)), m, past)
    gen = [[] for _ in range(S)]; lps = [[] for _ in range(S)]; p_none = [0.0] * S; pend = [0] * S; com = [False] * S; seq = []; past = L0; carry = []; si = 0
    while si < S:
        m = min(chunk, S - si); toks = list(carry); ends = []
        for q in range(m):
            toks += seq_prompt(*pairs[si + q]); ends.append(len(toks) - 1)
            if q < m - 1: toks += [NONE_T0, IM_END]
        lsm = torch.log_softmax(seq_bias(model.lm_head(feed(toks, past)[ends]).float(), range(si, si + m)), -1)
        pn = lsm[:, NONE_T0].exp().tolist(); greedy_none = (lsm.argmax(-1) == NONE_T0).tolist(); lsm[:, NONE_T0] = -float("inf"); fv, fi = lsm.max(-1); fv, fi = fv.tolist(), fi.tolist()
        for q in range(m):
            k = si + q; p_none[k] = pn[q]; gen[k], lps[k] = [fi[q]], [fv[q]]; pend[k] = past + ends[q] + 1
            com[k] = (not greedy_none[q]) if SEQ_COMMIT == "argmax" else 1 - pn[q] >= float(SEQ_COMMIT)
            if com[k]: break
        seq += toks[:ends[q] + 1]; cache.crop(pend[k]); past = pend[k]; carry = [NONE_T0, IM_END]
        if com[k]:
            while gen[k][-1] != IM_END and len(gen[k]) < SLOT_MAXTOK:
                seq.append(gen[k][-1]); l_ = torch.log_softmax(model.lm_head(feed([gen[k][-1]], past)[-1:]).float(), -1)[0]; past += 1
                t_ = int(l_.argmax()); gen[k].append(t_); lps[k].append(float(l_[t_]))
            carry = [gen[k][-1]] if gen[k][-1] == IM_END else [gen[k][-1], IM_END]
        si = k + 1
    C = past; assert C == L0 + len(seq), (C, L0, len(seq)); bs = torch.zeros(0, dtype=torch.long, device=dev); pe = torch.tensor(pend, device=dev); ar = torch.arange(C, device=dev)
    skipped = [k for k in range(S) if not com[k] and 1 - p_none[k] < SEQ_BRANCH]
    live = [k for k in range(S) if not com[k] and 1 - p_none[k] >= SEQ_BRANCH and gen[k][-1] != IM_END]
    while live:                                                        # side branches, all in parallel; never seen by the list or by each other
        ns = torch.tensor(live, device=dev); A = len(live)
        mk = torch.cat([ar[None] < pe[ns][:, None], bs[None] == ns[:, None], torch.eye(A, dtype=torch.bool, device=dev)], 1)[None, None]
        h = fwd([gen[k][-1] for k in live], [start + pend[k] - L0 + len(gen[k]) - 1 for k in live], mk, C + bs.shape[0]); bs = torch.cat([bs, ns])
        l_ = torch.log_softmax(model.lm_head(h).float(), -1); v_, i_ = l_.max(-1); nx = []
        for k, a_, b_ in zip(live, i_.tolist(), v_.tolist()):
            gen[k].append(a_); lps[k].append(b_)
            if a_ != IM_END and len(gen[k]) < SLOT_MAXTOK: nx.append(k)
        live = nx
    for k in skipped: gen[k], lps[k] = [], []
    rels, texts = [], [tok.decode([t for t in g_ if t != IM_END]) for g_ in gen]
    for k, (a, b) in enumerate(pairs):
        rels += slot_rels(texts[k].strip(), k, a, b, p_none[k], len(gen[k]) >= SLOT_MAXTOK and gen[k][-1] != IM_END, prep)
    res_ = dict(rels=rels, slots=[dict(pair=[a, b], p_none=round(p_none[k], 5), text=texts[k][:300], com=int(com[k]), slp=round(float(sum(lps[k])), 4), ntok=len(gen[k]),
                                       lps=[round(float(x), 4) for x in lps[k]], tok=[int(t) for t in gen[k]]) for k, (a, b) in enumerate(pairs)], steps=nf, commit=SEQ_COMMIT, n_skipped=len(skipped))
    res_["nodes"] = _node_pass(cache, torch.cat([torch.full((L0,), -1, device=dev), torch.zeros(C - L0, dtype=torch.long, device=dev), bs + 1]), start, prep)
    if SEQ_CHECK and chunk != 1:
        # (1) one pair at a time gives the same answers; (2) the TRAINING forward (no cache, block_mask with slot id 0, sequential positions) gives the same P(" []") and tokens
        one = seq_decode(prep, mm, pairs, 1, task); assert [x["text"] for x in one["slots"]] == [x["text"] for x in res_["slots"]] and [x["com"] for x in one["slots"]] == [x["com"] for x in res_["slots"]], "SEQ_CHECK: chunked != one by one"
        assert [x["name"] for x in one["nodes"]] == [x["name"] for x in res_["nodes"]], "SEQ_CHECK: nodes differ"
        ed = {k_: x for k_, x in enc.items() if k_ != "attention_mask"}; worst = 0.0; nb = 0
        def full(tail):
            e2 = dict(ed); e2["input_ids"] = torch.cat([ed["input_ids"], torch.tensor([tail], device=dev)], 1); n_ = len(tail); tm.maps = [mm.to(dev)]; tm.cache = None; model.model.rope_deltas = None
            pp_ = torch.cat([pos0.cpu(), torch.arange(start, start + n_).view(1, 1, -1).expand(3, 1, -1)], 2)
            try: return sg_forward(e2, dict(slot_ids=torch.tensor([-1] * L0 + [0] * n_), pos=pp_))
            finally: tm.maps = None
        H = full(seq); pf = torch.log_softmax(seq_bias(model.lm_head(H[[x - 1 for x in pend]]).float(), range(S)), -1)[:, NONE_T0].exp().tolist(); worst = max(abs(a - b) for a, b in zip(pf, p_none))
        assert worst < 1e-3, f"SEQ_CHECK: training forward P(none) differs by {worst}"
        chk = [k for k in range(S) if gen[k] and not com[k]][-3:] + [k for k in range(S) if com[k]][-3:]
        for k in chk:
            H = full(seq[:pend[k] - L0] + gen[k][:-1]); am = model.lm_head(H[pend[k]:]).float().argmax(-1).tolist(); assert am == gen[k][1:], ("SEQ_CHECK: branch/commit tokens differ", k); nb += 1
        n_none = sum(1 for k in range(S) if not com[k]); print("SEQCHECK ok pairs", S, "committed", S - n_none, "skipped", len(skipped), "forwards", nf, "vs one-by-one", one["steps"], "worst dP", f"{worst:.1e}", "token checks", nb, flush=True)
    return res_
def _node_pass(cache, cslot, start, prep):
    n = len(prep["kept"]); gen = [[] for _ in range(n)]; lps = [[] for _ in range(n)]; plen = [0] * n; off = 10 ** 6
    new_ids, new_sl, new_pos = [], [], []
    for j in range(n):
        inp = NODE_A + node_ref(j) + NODE_C; new_ids += inp; new_sl += [off + j] * len(inp); new_pos += list(range(start, start + len(inp))); plen[j] = len(inp)
    step = 0
    while new_ids:
        ni = torch.tensor([new_ids], device=dev); ns = torch.tensor(new_sl, device=dev); A = len(new_ids); past = cslot.shape[0]
        mask = torch.cat([(cslot[None] == -1) | (cslot[None] == ns[:, None]), (ns[:, None] == ns[None]) & torch.ones(A, A, dtype=torch.bool, device=dev).tril()], 1)[None, None]
        o = model.model(input_ids=ni, position_ids=torch.tensor(new_pos, device=dev).view(1, 1, -1).expand(3, 1, -1), attention_mask=mask, past_key_values=cache,
                        use_cache=True, cache_position=torch.arange(past, past + A, device=dev), return_dict=True)
        cache = o.past_key_values; Hn = o.last_hidden_state[0]; cslot = torch.cat([cslot, ns]); last = {}
        for q, si in enumerate(new_sl): last[si] = q
        order = sorted(last); lsm = torch.log_softmax(model.lm_head(Hn[[last[si] for si in order]]).float(), -1)
        am = lsm.argmax(-1); amv = am.tolist(); aml = lsm.gather(1, am[:, None])[:, 0].tolist(); new_ids, new_sl, new_pos = [], [], []
        for r, si in enumerate(order):
            j = si - off; nx = amv[r]; gen[j].append(nx); lps[j].append(aml[r])
            if nx == IM_END or len(gen[j]) >= 24: continue
            new_ids.append(nx); new_sl.append(si); new_pos.append(start + plen[j] + len(gen[j]) - 1)
        step += 1
    return [dict(j=j, name=tok.decode([t for t in gen[j] if t != IM_END]).strip(), slp=round(float(sum(lps[j])), 4), ntok=len(gen[j])) for j in range(n)]
REL_RX4 = _re.compile(r'\[\s*(-?\d+)\s*,\s*"([^"]*)"\s*,\s*(-?\d+)\s*,\s*(\[\s*(?:\[[^\]]*\]\s*,?\s*)*\])')
CTL_TAIL = _re.compile(r'\[\s*(-?\d+)\s*,\s*"([^"]+)"\s*,\s*(-?\d+)\s*,\s*(?:\[\s*)?((?:' + PIECE_ + r'\s*,?\s*)*)[\s\d.,\[-]*$')      # the text stops inside a relation, after its complete word
def ctl_rels(txt, lps, ends, cut):
    """relations of a graph answer. cut (only with FIX_CUT, as for slots and list): the answer reached its token limit; the relation it stops in is kept with its finished time pieces, marked "cut": true (none finished: no pieces, the scorer gives it the whole clip)"""
    p_ = lambda m: {"p_rel": round(math.exp(sum(l_ for l_, e0, e1 in zip(lps, [0] + ends, ends) if e1 > m.start(1) and e0 < m.end(3))), 5)} if lps else {}   # P(subject, word, object) given the text before: this arm's own threshold score
    rels = []; at = 0
    for m in REL_RX4.finditer(txt):
        s_, p, o_, sp = m.groups(); at = m.end()
        try: r_ = dict(s=int(s_) - 1, p=p, o=int(o_) - 1, spans=[[float(u), float(w)] for u, w in json.loads(sp)], score=None)
        except Exception: continue
        rels.append(dict(r_, **p_(m)))
    m = CTL_TAIL.search(txt, at) if cut else None
    if m: rels.append(dict(s=int(m[1]) - 1, p=m[2], o=int(m[3]) - 1, spans=[[float(u), float(w)] for u, w in map(json.loads, _re.findall(PIECE_, m[4]))], score=None, cut=True, **p_(m)))
    return rels
def ctl_decode(prep, mm, task=None):
    txt = generate_multi(model, proc, tm, [prep], [mm], [chat(prep, [(task or TASK_GRAPH, None)])], MAX_NEW_GRAPH)[0]
    lps, ends = [], []
    if REC is not None and REC.top:                                    # RECORD_LP=1: log-prob of every greedy token, and where its text ends
        n_ = 0
        for t_, l_ in zip(REC.arg, REC.top): n_ += len(tok.decode([int(t_[0])], skip_special_tokens=True)); ends.append(n_); lps.append(float(l_[0]))
    rels = ctl_rels(txt, lps, ends, bool(FIX_CUT) and len(lps) >= MAX_NEW_GRAPH)
    return dict(rels=rels, text=txt[:4000], ntok=len(lps) or None)
def back_t(t, ft):                                                     # frame-count clock -> real seconds, linear between fed frames
    t = max(0.0, float(t)); i = int(math.floor(t)); f = t - i
    if i >= len(ft) - 1: return float(ft[-1])
    return float(ft[i] + f * (ft[i + 1] - ft[i]))
def run_dev():
    global TIME_NORM
    path = f"{OUT}/dev_{ARM_D}{dict(D2='2', D3='3', D4='4').get(D_MODE, '')}.jsonl"; done_ = set()
    if os.path.exists(path): done_ = {(o["source"], o["video_id"]) for o in map(json.loads, open(path))}
    model.eval(); t0 = time.time(); fast = os.environ.get("FAST_DEC") == "1"
    if fast:                                                           # many videos at once: fast_decode.py next to this file (or FAST_FILE); what it does not cover takes the loop below
        fp_ = os.environ.get("FAST_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast_decode.py"); exec(compile(open(fp_).read(), fp_, "exec"), globals()); fast = fast_ok(); say("FAST_DEC", "on" if fast else "not possible here: one video at a time")
        if fast: run_fast(path, [i for i, (n, v, _) in enumerate(DEVS) if (n, v) not in done_])
    with open(path, "a") as f:
        for i, (n, v, role) in enumerate(DEVS if not fast else []):
            if (n, v) in done_: continue
            if time.time() > STOP_AT_D: say("deadline: dev stopped at", i); break
            try:
                if D_MODE in ("D3", "D4"): TIME_NORM = role in D3_CLOCK                       # frame clock only for the clock-test role (VidOR)
                src = src_of(n, v); prep = prepare_video(src, MAX_FRAMES, MAX_PIXELS); mm = mark_map(prep["cover"]); mm = torch.zeros_like(mm) if BOX_REF else mm; kept = prep["kept"]
                row = dict(source=base_name(n), video_id=v, role=role, n=len(kept), kept=[int(k_) for k_ in kept], times=[round(float(t), 3) for t in prep["times"]],
                           vis=(prep["cover"].reshape(prep["cover"].shape[0], -1, len(kept)).max(1) > 0).astype(int).tolist(),
                           gt=[[s, nrm(p), o, sp] for s, p, o, sp in rels_of(SRCS[n]["labels"][v], kept)])
                if GT_OUT: _k = set(kept); row["gt_out"] = sorted({(int(r[0]), nrm(r[1]), int(r[2])) for r in json.loads(SRCS[n]["labels"][v]["relationships"]) if int(r[0]) != int(r[2]) and min(int(r[0]), int(r[2])) >= 0 and not {int(r[0]), int(r[2])} <= _k})   # original object ids
                tt = time.time()
                if ARM_D in ("SG", "SEQ"):
                    pairs = cand_pairs(n, v, len(kept), prep); _tl = vocab_test(n) if VOCAB else None
                    _al = allow_of(VOC["lists"][_grp(base_name(n))]) if VOCAB and os.environ.get("PRED_VOCAB") == "1" and _grp(base_name(n)) in ("pvsg", "vidor", "vidvrd") else None
                    row.update(seq_decode(prep, mm, pairs, task=task_with(_tl) if VOCAB else None) if ARM_D == "SEQ" else sg_decode(prep, mm, pairs, task_with(_tl) if VOCAB else None, _al)); row["pred_list"] = len(_al[0]) if _al else 0; row["vocab"] = _tl if not isinstance(_tl, list) else len(_tl)
                    if os.environ.get("D_LOGP") == "1":
                        _L = SRCS[n]["labels"][v]; _nm = names_of(json.loads(_L["objects"]) if isinstance(_L["objects"], str) else _L["objects"]); row["node_gt"] = [_nm.get(ob, "object") for ob in kept]
                    row["pairs"] = [list(p_) for p_ in pairs] + ([[b_, a_] for a_, b_ in pairs] if UNORD else []); row["unordered"] = UNORD
                else: _tl = vocab_test(n) if VOCAB else None; row.update(ctl_decode(prep, mm, ctl_task(_tl))); row["vocab"] = _tl
                row["latency_s"] = round(time.time() - tt, 2); row["time_norm"] = bool(prep.get("time_norm", False))
                if row["time_norm"]:                                           # frame-clock seconds -> real seconds (score_long_clock.py back())
                    for x in row.get("rels", []): x["spans_raw"] = x["spans"]; x["spans"] = [[round(back_t(a, prep["times"]), 3), round(back_t(b, prep["times"]), 3)] for a, b in x["spans"] if True] if all(len(sp) == 2 for sp in x["spans"]) else x["spans"]
            except Exception as e: row = dict(source=base_name(n), video_id=v, role=role, error=repr(e)[:300]); torch.cuda.empty_cache()
            f.write(json.dumps(row) + "\n"); f.flush()
            if (i + 1) % 10 == 0: print("KG_PROGRESS", len(TRAIN) + i + 1, "| dev", i + 1, "of", len(DEVS), round((time.time() - t0) / (i + 1), 1), "s/video", flush=True)
    if D_MODE in ("D3", "D4"):
        rows = [json.loads(l) for l in open(path)]; cnt = {rl: [sum(1 for o in rows if o.get("role") == rl and o.get("time_norm")), sum(1 for o in rows if o.get("role") == rl and "error" not in o)] for rl in sorted({o.get("role") for o in rows})}
        say("D3 frame-clock rows per role [clock on, rows]:", cnt); assert cnt.get("devf", [0])[0] == 0, "frame clock must be off on devf"
    if torch.cuda.is_available(): json.dump(dict(videos=len(DEVS), seconds=round(time.time() - t0), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)), open(f"{path}.meta", "w"))
    say("DEV DONE", path)
if os.environ.get("D_NO_RUN") != "1": run_train(); run_dev()
