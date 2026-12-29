"""Training pairs for the 24k selection from the INDEX-FREE MLP proposer (24 features, recipe
of kt_mlp_pairs.py), 5-fold out-of-fold (folds by video, seed 193): each video's slots come from an MLP that never saw it.
Features exec'd verbatim from gate/pack_kt_ood.py (Src, pick_frames, frame_geom, static22, 32 frames) and ord_feats from kt_heads.py.
Labels = SVG2 relationships, object positions = first 40 objects (kt_D VideoSrc.kept). Also trains the FULL MLP24 on all 24k
(-> step3/mlp24_full.pt: weights + mu/sd) for dev/benchmark decoding. -> step3/pairs45_s3_train.json {source/video: [[a, b], ...]}."""
import os, sys, json, glob, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq
from multiprocessing import Pool
from pycocotools import mask as Mk
for a in sys.argv[1:]:
    if "=" in a: os.environ[a.split("=", 1)[0]] = a.split("=", 1)[1]
K = os.path.abspath(os.environ.get("SVG2_ROOT", "svg2_data")); T = f"{K}/train"; O = f"{K}/step3"; LIMIT = int(os.environ.get("LIMIT", "0")); torch.set_num_threads(16)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from geometry import *
HS = open(f"{K}/sgk_code/kt_heads_copy.py").read() if os.path.exists(f"{K}/sgk_code/kt_heads_copy.py") else None
def ord_feats(r):                                             # verbatim from kaggle/qtm/KT/code/kt_heads.py
    X, Y, P = [], [], []; lab = {(s, o) for s, _, o in r["G"] if s != o}; G = torch.from_numpy(r["geom"]).float()
    for (a, b), f in zip(r["pairs22"], r["f22"].tolist()):
        for s, o in ((a, b), (b, a)):
            if s >= r["n"] or o >= r["n"]: continue
            both = (G[:, s, o, 0] * G[:, s, o, 1]) > 0; k = max(int(both.sum()), 1)
            ex4 = [float((G[:, s, o, 6] * both).sum() / k), float((G[:, s, o, 7] * both).sum() / k), float((G[:, s, o, 8] * both).sum() / k), float((G[:, s, o, 2] * both).sum() / k)]
            X.append(f + ex4); Y.append(float((s, o) in lab)); P.append((s, o))
    return np.array(X, np.float32).reshape(-1, 26), np.array(Y, np.float32), P, len(lab)
SEL = json.load(open(f"{O}/select24k.json")); TOPK = int(os.environ.get("TOPK", "45")); KEEP = [i for i in range(26) if i not in (15, 16)]
def job(a):
    s, v, r, rels = a
    try:
        src = Src(r, int(r["num_frames"])); idx = pick_frames(len(src.frames), MAX_FRAMES); G = frame_geom(src, idx); P22, F22 = static22(r)
        n = len(src.kept); Gl = [(int(x[0]), str(x[1]), int(x[2])) for x in rels if int(x[0]) < n and int(x[2]) < n]
        X, Y, P, nlab = ord_feats(dict(n=n, geom=np.asarray(G, np.float32), pairs22=P22, f22=np.asarray(F22, np.float32) if F22 else np.zeros((0, 22), np.float32), G=Gl))
        return dict(key=f"{s}/{v}", X=X[:, KEEP].astype(np.float32), Y=Y, P=P, nlab=nlab)
    except Exception as e: return dict(key=f"{s}/{v}", error=repr(e)[:200])
D = []
for s, vv in SEL.items():
    vv = set(vv[:LIMIT] if LIMIT else vv)
    lab = {str(r["video_id"]): r["relationships"] for r in pq.read_table(f"{T}/{s}/labels_train.parquet", columns=["video_id", "relationships"]).to_pylist() if str(r["video_id"]) in vv}
    jobs = []
    for b in pq.ParquetFile(f"{T}/{s}/masks_train.parquet").iter_batches(batch_size=64):
        for r in b.to_pylist():
            v = str(r["video_id"])
            if v in vv: jobs.append((s, v, r, json.loads(lab[v]) if isinstance(lab[v], str) else lab[v]))
    with Pool(40) as pool: out = pool.map(job, jobs, chunksize=4)
    D += out; print(s, "videos", len(out), "errors", sum("error" in d for d in out), [d["error"] for d in out if "error" in d][:2], flush=True)
D = [d for d in D if "error" not in d]; print("FEATURES videos", len(D), "pairs", sum(len(d["X"]) for d in D), "pos", int(sum(d["Y"].sum() for d in D)), flush=True)
class Blk(nn.Module):
    def __init__(s, d): super().__init__(); s.n = nn.LayerNorm(d); s.l = nn.Linear(d, d)
    def forward(s, x): return x + s.l(F.silu(s.n(x)))
class MLP(nn.Module):
    def __init__(s, d=128): super().__init__(); s.i = nn.Linear(24, d); s.b = nn.Sequential(Blk(d), Blk(d)); s.o = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, 1))
    def forward(s, x): return s.o(s.b(s.i(x)))[:, 0]
def fit(rows):                                                # kt_mlp_pairs.py recipe, seed 0
    Xtr = np.concatenate([d["X"] for d in rows if len(d["X"])]); Ytr = np.concatenate([d["Y"] for d in rows if len(d["X"])]); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    torch.manual_seed(0); net = MLP(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    Xt = torch.from_numpy((Xtr - mu) / sd).float(); Yt = torch.from_numpy(Ytr).float(); g = torch.Generator().manual_seed(0)
    for ep in range(30):
        perm = torch.randperm(len(Xt), generator=g)
        for c in range(0, len(Xt), 4096):
            i = perm[c:c + 4096]; loss = F.binary_cross_entropy_with_logits(net(Xt[i]), Yt[i]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net, mu, sd
def top(net, mu, sd, d, k=45):
    if not len(d["X"]): return []
    with torch.no_grad(): s = net(torch.from_numpy((d["X"] - mu) / sd).float()).numpy()
    return [[int(d["P"][i][0]), int(d["P"][i][1])] for i in np.argsort(-s, kind="stable")[:k]]
keys = sorted(d["key"] for d in D); random.Random(193).shuffle(keys); fold = {k: i % 5 for i, k in enumerate(keys)}
OUTP, hit, nl = {}, 0, 0
for f in range(5):
    net, mu, sd = fit([d for d in D if fold[d["key"]] != f])
    for d in D:
        if fold[d["key"]] == f:
            t = top(net, mu, sd, d, TOPK); OUTP[d["key"]] = t; pos = {tuple(d["P"][i]) for i in np.nonzero(d["Y"])[0]}; hit += sum(tuple(x) in pos for x in t[:45]); nl += d["nlab"]
    print("fold", f, "done; running OOF R@45", round(100 * hit / max(nl, 1), 2), flush=True)
if TOPK == 45:
    net, mu, sd = fit(D); torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, keep=KEEP), f"{O}/mlp24_full{'_test' if LIMIT else ''}.pt")
    json.dump(OUTP, open(f"{O}/pairs45_s3_train{'_test' if LIMIT else ''}.json", "w"), separators=(",", ":"))
else:                                                                  # ranks 1..TOPK; the first 45 must equal the frozen pairs45 file
    P45 = json.load(open(f"{O}/pairs45_s3_train.json")); bad = [k for k in OUTP if OUTP[k][:45] != P45.get(k)]
    print("prefix check vs pairs45_s3_train:", len(OUTP) - len(bad), "of", len(OUTP), "identical", bad[:3], flush=True); assert not bad
    import gzip; json.dump(OUTP, gzip.open(f"{O}/pairs{TOPK}_s3_train.json.gz", "wt"), separators=(",", ":"))
print("DONE OOF R@45", round(100 * hit / max(nl, 1), 2), "videos", len(OUTP), "empty", sum(not v for v in OUTP.values()), flush=True)
