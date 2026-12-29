"""One scoring library for the dev sets and the benchmarks: answers -> keep rule -> time rule -> matching -> P / R / F1 with paired bootstrap. CPU, no masks, no model.
Ported from final_run/scoring/score.py (benchmark) and out/deepdive/base.py (dev); tests/test_scoring.py checks that both are reproduced.

  KEEP  a slot if (1 - P("[]")) x P(first predicate token) >= tau. Arms without slots (free graph, TraSeR, zero-shot graph) have no threshold at the registered rule: everything they wrote counts.
        For "each arm at its own best threshold", Rule(graph="p_rel") keeps a graph relation if its own probability P(subject, word, object | text before) >= tau (field p_rel of core/kt_D.py; relations without it always stay).
  CUT   an answer cut at the token cap parses to nothing. "first" (FIX_CUT): keep its first complete word, with its finished time pieces (none finished: the whole clip); "all": every complete word; "off": drop it (old).
        A free-form answer (TraSeR, graph) that stops inside a relation is read in the same way: its last complete word stays, with its finished time pieces or the whole clip. "off": as before, only with a finished piece.
  TIME  windows where both objects are visible, from every stored mask. "forward": stored frame i stands for [i, i+1) steps; "centred" (old): [i-1/2, i+1/2]. Last fed frame > 32 s: a relation lasts for all its windows;
        otherwise its own span is cut to them, and a relation with nothing left is dropped. In long clips the own times are not looked at at all (SPEC fix 4); score.py still dropped relations by them (time_test).
  MATCH same ordered pair + same normalised word (judged: any verdict but "mismatch") + time overlap >= 0.5. "piece" = best single pair of time pieces (as always); "overlap" = total overlap / total union.
Rows of any arm are accepted: ours / SEQ (slots + rels), graph (rels only), TraSeR (kept_obj_ids + text)."""
import collections, dataclasses, gzip, hashlib, json, math, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = f"{HERE}/data"; IM_END = 151645

@dataclasses.dataclass(frozen=True)
class Rule:
    tau: float = 0.20
    windows: str = "forward"        # forward | centred
    cut: str = "first"              # first | all | off
    long_s: float = 32.0
    time_test: bool = False         # True = score.py's fault: also in long clips a relation whose (ignored) own span misses every window is dropped
    graph: str = "written"          # written = a graph arm keeps everything it wrote, whatever tau is; p_rel = it keeps relations with p_rel >= tau
    vis: str = "masks"              # masks = every stored mask; fed = the fed frame pairs in the row (base.py; dev only), which also keeps relations with nothing left
    def __str__(s): return f"tau {s.tau:.2f}, {s.windows} windows, cut answers {s.cut}, {s.long_s:g} s rule" + (", old test on own times" if s.time_test else "") + (", graph relations by p_rel" if s.graph == "p_rel" else "") + ("" if s.vis == "masks" else ", visibility from fed frames")
PRIMARY = Rule()                                                       # pre-registered for every new run (SPEC, fixes 2-4; REVIEW_A)
HIGH_RECALL = 0.10                                                     # secondary keep threshold (SPEC)
LOCKED = Rule(windows="centred", cut="off", time_test=True)                         # the present model's rule C, RESEARCH_LOG 244
BASEPY = Rule(cut="off", vis="fed")                                    # out/deepdive/base.py
def cli_rule(a, tau=None):                                             # the shared command line options. "centred" = the old timing code, so it brings the old test with it unless --time-test says otherwise
    return Rule(tau=PRIMARY.tau if tau is None else tau, windows=a.windows, cut=a.cut, time_test=a.windows == "centred" if a.time_test == "auto" else a.time_test == "on")
def cli(ap):
    ap.add_argument("--windows", choices=("forward", "centred"), default=PRIMARY.windows, help="centred = the old timing code (with its test on own times in long clips)")
    ap.add_argument("--cut", choices=("first", "all", "off"), default=PRIMARY.cut, help="answers cut at the token cap"); ap.add_argument("--time-test", choices=("auto", "on", "off"), default="auto")
norm = lambda s: " ".join(str(s).lower().replace("_", " ").split())
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

# ---------------------------------------------------------------- 1. answers of one row
_TK = None
def decode(ids):
    global _TK
    if _TK is None:
        from tokenizers import Tokenizer
        _TK = Tokenizer.from_file(f"{D}/tokenizer.json")
    return _TK.decode(ids, skip_special_tokens=False)
FIRST = re.compile(r'\[\s*\[\s*-?\d+\s*,\s*"')
def p_first_word(slot):                                                # probability of the first predicate token (1 if the slot wrote none)
    toks, lps = slot.get("tok") or [], slot.get("lps") or []; m = FIRST.search(decode(toks)) if toks else None
    if m:
        for i in range(len(toks)):
            if len(decode(toks[:i + 1])) > m.end(): return math.exp(lps[i])
    return 1.0
def emit(slot): return (1 - slot["p_none"]) * p_first_word(slot) if slot.get("tok") or "ef" not in slot else slot["ef"]
HEAD = re.compile(r'\[\s*(\d+)\s*,\s*"([^"]+)"\s*,\s*(\d+)\s*,'); PIECE = re.compile(r'\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]')
def cut_words(slot, clip, mode):                                       # words of an answer that was cut at the token cap -> [(s, word, o, spans)], 0-based
    toks = slot.get("tok") or []; text = decode([t for t in toks if t != IM_END]) if toks else slot.get("text", "")
    if toks and toks[-1] == IM_END: return []                          # the model ended this answer itself: not cut
    H, out = list(HEAD.finditer(text)), []
    for i, h in enumerate(H):
        s, o = int(h[1]) - 1, int(h[3]) - 1
        if {s, o} != set(slot["pair"]): continue
        sp = [[float(x), float(y)] for x, y in PIECE.findall(text[h.end():H[i + 1].start() if i + 1 < len(H) else len(text)])]
        out.append((s, h[2], o, sp or [list(clip)]))
        if mode == "first": break
    return out
REL_RX = re.compile(r'\[\s*(-?\d+)\s*,\s*"([^"]*)"\s*,\s*(-?\d+)\s*,\s*(\[[^\]]*\](?:\s*,\s*\[[^\]]*\])*\s*\]?)')
TAIL = re.compile(r'\[\s*(-?\d+)\s*,\s*"([^"]+)"\s*,\s*(-?\d+)\s*,[\s\d.,\[-]*$')      # the text stops after a complete word, before its first finished time piece
def parse_graph(text, clip=None):                                      # free-form answers (final_run/scoring/relparse.py). clip: also the relation of TAIL, for the whole clip
    try:
        r = json.loads(text)["relationships"]
        if isinstance(r, list): return r
    except Exception: pass
    return [[int(a), p, int(b), [[float(x), float(y)] for x, y in PIECE.findall(s)]] for a, p, b, s in REL_RX.findall(text)] + [[int(m[1]), m[2], int(m[3]), [list(clip)]] for m in [clip and TAIL.search(text)] if m]
def kept_of(row): return [int(k) for k in (row["kept_obj_ids"] if "kept_obj_ids" in row else row["kept"])]
def answers(row, rule, clip=(0.0, 1e6)):
    """-> [(emit score, s, word, o, spans)], s and o = positions in the kept objects. Written once, in the order of the answer. Nothing is dropped by the keep rule here."""
    out = []; n = len(kept_of(row))
    if "error" in row: return out
    def add(e, s, p, o, sp):
        try: s, o, sp = int(s), int(o), [[float(x[0]), float(x[1])] for x in sp if len(x) == 2]
        except Exception: return
        if 0 <= s < n and 0 <= o < n: out.append((e, s, norm(p), o, sp))
    if "slots" in row:
        E = [emit(z) for z in row["slots"]]; have = set()
        for x in row.get("rels", []):
            if not x.get("cut"): have.add(x["slot"]); add(E[x["slot"]], x["s"], x["p"], x["o"], x["spans"])       # "cut": the decoder recovered it (FIX_CUT); read again below, so that rule.cut alone decides
        if rule.cut != "off":
            for i, z in enumerate(row["slots"]):
                if i not in have and E[i] >= 0.01:
                    for s, p, o, sp in cut_words(z, clip, rule.cut): add(E[i], s, p, o, sp)
    elif "rels" in row:
        for x in row["rels"]:                                          # "cut": the decoder read it from an answer that stops inside this relation (spans = finished pieces, may be empty)
            if rule.cut != "off" or not x.get("cut"): add(x["p_rel"] if rule.graph == "p_rel" and x.get("p_rel") is not None else math.inf, x["s"], x["p"], x["o"], x["spans"] or [list(clip)] * bool(x.get("cut")))
    else:
        for x in parse_graph(row["text"], clip if rule.cut != "off" else None):
            if isinstance(x, (list, tuple)) and len(x) >= 4:
                try: add(math.inf, int(x[0]) - 1, x[1], int(x[2]) - 1, x[3])
                except Exception: pass
    return out

# ---------------------------------------------------------------- 2. time
_VIS = {}
def load_vis(*files):                                                  # "visibility.npz" = benchmark videos, "dev_visibility.npz" = dev videos; objects x stored mask frames
    for f in files:
        z = np.load(f if os.path.isabs(f) else f"{D}/{f}"); info = json.loads(z["_info"].tobytes())
        _VIS.update({k.split("/", 1)[1]: (np.unpackbits(z[k], axis=1, count=i["shape"][1]).astype(bool), float(i["fps"])) for k, i in info.items()})
class Clock:
    """Visible windows of the object pairs of one row. .long = the 32 s rule applies; .clip = [start, end] of the clip."""
    def __init__(s, row, rule):
        v, K = str(row["video_id"]), kept_of(row); s.W = {}
        if rule.vis == "fed":                                          # base.py: one flag per fed frame pair, a frame lasts until the next one
            t = np.array(row["times"], float); d = np.diff(t); d = np.r_[d, np.median(d) if len(d) else 1.0]; q = np.array(row["vis"], bool)
            s.vis = q[np.minimum(np.arange(len(t)) // 2, len(q) - 1)].T; s.lo, s.hi = t, t + d; s.clip = (t[0], 2 * t[-1] - t[0] + 1e-6)
        else:
            m, fps = _VIS[v]; i = np.arange(m.shape[1]); s.vis = m[K]; a, b = (-.5, .5) if rule.windows == "centred" else (0, 1); s.lo, s.hi = i / fps + a / fps, i / fps + b / fps; s.clip = (0.0, m.shape[1] / fps)
        s.long = (row["times"][-1] if "times" in row else (_VIS[v][0].shape[1] - 1) / _VIS[v][1]) > rule.long_s
    def windows(s, a, b):
        if (a, b) not in s.W:
            f = np.flatnonzero(np.diff(np.r_[0, (s.vis[a] & s.vis[b]).astype(int), 0])); s.W[a, b] = s.W[b, a] = [[float(s.lo[x]), float(s.hi[y - 1])] for x, y in zip(f[::2], f[1::2])]
        return s.W[a, b]
def cut(spans, W): return [[round(max(min(s), x), 2), round(min(max(s), y), 2)] for s in spans for x, y in W if min(max(s), y) >= max(min(s), x)]
def cut_fed(spans, W):                                                 # base.py's version: no rounding, touching is not overlapping, a span that misses every window stays as it is
    return [z for s in spans for z in ([[max(s[0], x), min(s[1], y)] for x, y in W if s[1] > s[0] and y > s[0] and x < s[1]] or [s])]
def timed(spans, W, clock, rule):                                      # -> spans, or None = drop the relation
    if rule.vis == "fed": return (W or [list(clock.clip)]) if clock.long else cut_fed(spans, W)
    c = cut(spans, W)
    if clock.long: return [[round(x, 2), round(y, 2)] for x, y in W] if W and (c or not rule.time_test) else None
    return c or None
def predict(row, rule):                                                # -> {(subject id, word, object id): spans}, original object ids
    if "error" in row: return {}
    K, ck, M = kept_of(row), Clock(row, rule), collections.OrderedDict()
    for e, s, p, o, sp in answers(row, rule, ck.clip):
        if e >= rule.tau: M.setdefault((s, p, o), []).extend(sp)
    P = collections.OrderedDict()
    for (s, p, o), sp in M.items():
        t = timed(sp, ck.windows(s, o), ck, rule)
        if t: P[K[s], p, K[o]] = t
    return P

# ---------------------------------------------------------------- 3. matching. labels = [[s, word, o, spans]] in original object ids
def iou(a, b):
    i = max(0, min(a[1], b[1]) - max(a[0], b[0])); u = max(a[1], b[1]) - min(a[0], b[0]); return i / u if u > 0 else float(a == b)
def _merged(S):
    o = []
    for a, b in sorted(map(sorted, S)):
        if o and a <= o[-1][1]: o[-1][1] = max(o[-1][1], b)
        else: o.append([a, b])
    return o
def overlap(x, y, strict="piece"):
    x, y = [s for s in x if len(s) == 2], [s for s in y if len(s) == 2]
    if strict == "piece" or not x or not y: return max((iou(a, b) for a in x for b in y), default=0)
    x, y = _merged(x), _merged(y); i = sum(max(0, min(a[1], b[1]) - max(a[0], b[0])) for a in x for b in y); u = sum(b - a for a, b in x + y) - i; return i / u if u > 0 else float(x == y)
def merge_labels(gt):                                                  # one label per (s, word, o), all its pieces together
    G = collections.OrderedDict()
    for s, p, o, sp in gt: G.setdefault((s, norm(p), o), []).extend([list(map(float, x)) for x in sp if len(x) == 2])
    return [[s, p, o, sp] for (s, p, o), sp in G.items()]
_J, UNJUDGED = None, set()
def same_word(g, p, judged):
    global _J
    g = norm(g)
    if g == p: return True
    if not judged: return False
    if _J is None: _J = json.load(open(f"{D}/judge_verdicts.json"))
    v = _J.get(f"relation predicate|||{g}|||{p}")
    if v is None: UNJUDGED.add((g, p)); return False
    return not v.startswith("mismatch")
def count(P, gt, judged=False, strict="piece"):                        # (correct predictions, predictions, labels found, labels)
    by = collections.defaultdict(list); tp, hit = 0, set()
    for i, g in enumerate(gt): by[g[0], g[2]].append(i)
    for (s, p, o), sp in P.items():
        m = [i for i in by.get((s, o), ()) if same_word(gt[i][1], p, judged) and overlap(sp, gt[i][3], strict) >= .5]; tp += bool(m); hit.update(m)
    return [tp, len(P), len(hit), len(gt)]

# ---------------------------------------------------------------- 4. every threshold at once (exact words)
GRID = np.round(np.arange(.01, 1, .01), 2)
def sweep(row, rule, gt, taus=GRID, strict="piece"):
    """counts at each threshold, len(taus) x 4; equals count(predict(row, tau)). A relation written by two slots changes its spans when the second one comes in, so it has one state per score."""
    out = np.zeros((len(taus), 4)); out[:, 3] = len(gt)
    if "error" in row: return out
    K, ck, M = kept_of(row), Clock(row, rule), collections.OrderedDict()
    for e, s, p, o, sp in answers(row, rule, ck.clip): M.setdefault((s, p, o), []).append((e, sp))
    for (s, p, o), L in M.items():
        L.sort(key=lambda x: -x[0]); W = ck.windows(s, o); sp = []
        for i, (e, x) in enumerate(L):
            sp = sp + x; nxt = L[i + 1][0] if i + 1 < len(L) else -1.0
            if nxt == e: continue
            t = timed(sp, W, ck, rule)
            if t: on = (taus <= e) & (taus > nxt); out[on, :3] += count({(K[s], p, K[o]): t}, gt, False, strict)[:3]
    return out

# ---------------------------------------------------------------- 5. statistics over videos. x = videos x 4 counts
def prf(x): P = x[..., 0] / np.maximum(x[..., 1], 1); R = x[..., 2] / np.maximum(x[..., 3], 1); return np.stack([P, R, 2 * P * R / (P + R + 1e-9)], -1) * 100
def boot(x, B=2000, seed=0):                                           # same video draws for every system that is compared
    x = np.asarray(x, float); rng = np.random.default_rng(seed); return prf(np.stack([x[rng.integers(0, len(x), len(x))].sum(0) for _ in range(B)]))
def stats(x, b=None):
    x = np.asarray(x, float); b = boot(x) if b is None else b; m = prf(x.sum(0)); lo, hi = np.percentile(b, [2.5, 97.5], 0)
    return dict(P=m[0], R=m[1], F1=m[2], **{f"{k}_ci": [lo[i], hi[i]] for i, k in enumerate(("P", "R", "F1"))}, per_video=float(x[:, 1].mean()), videos=len(x))
def diff(x, y, bx=None, by=None):                                      # x - y, paired: [difference, low, high, two-sided bootstrap p]
    d = (boot(x) if bx is None else bx) - (boot(y) if by is None else by); m = prf(np.asarray(x, float).sum(0)) - prf(np.asarray(y, float).sum(0)); lo, hi = np.percentile(d, [2.5, 97.5], 0)
    return {k: [m[i], lo[i], hi[i], min(1.0, 2 * min((d[:, i] <= 0).mean(), (d[:, i] >= 0).mean()))] for i, k in enumerate(("P", "R", "F1"))}
f1_of = lambda c: 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 3], 1)   # exact match with merged labels: correct predictions = labels found
pv = lambda p: "< 0.001" if p < 0.001 else f"= {p:.3f}"
star = lambda d: "*" if d[1] > 0 or d[2] < 0 else " "
show = lambda s: f"P {s['P']:5.2f} [{s['P_ci'][0]:5.2f}, {s['P_ci'][1]:5.2f}]  R {s['R']:5.2f} [{s['R_ci'][0]:5.2f}, {s['R_ci'][1]:5.2f}]  F1 {s['F1']:5.2f} [{s['F1_ci'][0]:5.2f}, {s['F1_ci'][1]:5.2f}]  {s['per_video']:5.1f}/video"
show_d = lambda d: "  ".join(f"{k} {d[k][0]:+.2f} [{d[k][1]:.2f}, {d[k][2]:.2f}]{star(d[k])}" for k in ("P", "R", "F1")) + f"  (R test p {pv(d['R'][3])})"
def dump(o, p):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); json.dump(o, open(p + ".tmp", "w"), indent=1, default=float); os.replace(p + ".tmp", p)

# ---------------------------------------------------------------- 6. rows and labels
BENCH = {"b_svg2": "SVG2test", "b_sav": "SVG2test", "b_pvsg": "PVSG", "b_vidor": "VidOR"}
DEV_SETS = {"SVG2 dev+devf": ("dev", "devf"), "SVG2 devc": ("devc",), "VidOR dev": ("vidor", "vidor_s"), "VidVRD": ("vidvrd",), "PVSG practice": ("pvsgtr",)}
TUNE_ROLES = ("dev", "devf", "devc", "vidor", "vidor_s")               # SVG2 dev + VidOR dev
def read_rows(files):
    R = {}
    for f in files:
        with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as fh:
            for r in map(json.loads, fh):
                v = str(r["video_id"]); assert v not in R, f"video {v} twice in {files}"; R[v] = r
    return R
def has_p_rel(R):                                                      # rows {video: row} of a graph arm with a probability for every relation
    x = ["p_rel" in q and q["p_rel"] is not None for r in R.values() if "slots" not in r for q in r.get("rels", [])]; assert not any(x) or all(x), f"only {sum(x)} of {len(x)} relations carry p_rel: decode again"; return any(x)
def dev_labels(): return json.load(gzip.open(f"{D}/dev_labels.json.gz", "rt"))          # {video: {source, role, labels in original object ids}}
def labels_in_row(row): K = kept_of(row); return merge_labels([[K[s], p, K[o], sp] for s, p, o, sp in row["gt"]])      # only labels among the kept objects, as base.py
def labels_all(lab): return merge_labels([g for g in lab if g[0] != g[2]])              # also labels of objects past the 40-object cap: they count as missed, as on the benchmarks
