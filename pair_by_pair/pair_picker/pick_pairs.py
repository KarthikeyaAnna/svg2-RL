"""Chooses the 90 object pairs per benchmark video that the model is asked about. Reads the features of pack_benchmark.py, writes pairs90.json."""
import os
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, collections
K = os.path.abspath(os.environ.get("SVG2_ROOT", "svg2_data")); torch.set_num_threads(8)
def ord_feats(r):                                             # verbatim from s3_pairs.py (= kaggle/qtm/KT/code/kt_heads.py)
    X, Y, P = [], [], []; lab = {(s, o) for s, _, o in r.get("G", []) if s != o}; G = r["geom"].float() if torch.is_tensor(r["geom"]) else torch.from_numpy(np.asarray(r["geom"])).float()
    f22 = r["f22"].tolist() if torch.is_tensor(r["f22"]) else list(r["f22"])
    for (a, b), f in zip(r["pairs22"], f22):
        for s, o in ((a, b), (b, a)):
            if s >= r["n"] or o >= r["n"]: continue
            both = (G[:, s, o, 0] * G[:, s, o, 1]) > 0; k = max(int(both.sum()), 1)
            ex4 = [float((G[:, s, o, 6] * both).sum() / k), float((G[:, s, o, 7] * both).sum() / k), float((G[:, s, o, 8] * both).sum() / k), float((G[:, s, o, 2] * both).sum() / k)]
            X.append(f + ex4); Y.append(float((s, o) in lab)); P.append((s, o))
    return np.array(X, np.float32).reshape(-1, 26), np.array(Y, np.float32), P, len(lab)
class Blk(nn.Module):
    def __init__(s, d): super().__init__(); s.n = nn.LayerNorm(d); s.l = nn.Linear(d, d)
    def forward(s, x): return x + s.l(F.silu(s.n(x)))
class MLP(nn.Module):
    def __init__(s, d=128): super().__init__(); s.i = nn.Linear(24, d); s.b = nn.Sequential(Blk(d), Blk(d)); s.o = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, 1))
    def forward(s, x): return s.o(s.b(s.i(x)))[:, 0]
CK = torch.load(os.environ.get("MLP_CKPT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "picker.pt")), weights_only=False); KEEP = CK["keep"]; assert KEEP == [i for i in range(26) if i not in (15, 16)]
net = MLP(); net.load_state_dict(CK["state"]); net.eval(); mu, sd = CK["mu"], CK["sd"]
def top(r, k=60):
    X, Y, P, nlab = ord_feats(r)
    if not len(X): return []
    with torch.no_grad(): s = net(torch.from_numpy((X[:, KEEP] - mu) / sd).float()).numpy()
    return [[int(P[i][0]), int(P[i][1]), round(float(s[i]), 4)] for i in np.argsort(-s, kind="stable")[:k]]
FE = torch.load(os.environ.get("FEATS", f"{K}/out/kt_bench_feats.pt"), weights_only=False)
out = {f'{r["source"]}/{r["video_id"]}': top(r, 90) for r in FE if r["role"] == "test"}
json.dump(out, open(os.environ.get("OUTF", "pairs90.json"), "w")); print("videos", len(out))
