"""Geometry features of object pairs, computed from the masks only (no pixels). Used by the two scripts next to this file."""
import json, numpy as np, torch
from pycocotools import mask as Mk
MAX_FRAMES = 32
# ---- feature code copied verbatim from pack_kt_fresh.py
def pick_frames(n, max_frames):
    idx = list(range(n)) if n <= max_frames else sorted(set(np.linspace(0, n - 1, max_frames).round().astype(int).tolist()))
    if len(idx) % 2: idx = idx + [idx[-1]]
    return idx
class Src:
    def __init__(s, r, nfr, K=40):
        s.H, s.W, s.no, s.counts = int(r["mask_height"]), int(r["mask_width"]), int(r["num_objects"]), r["counts"]
        s.rows = list(range(0, int(r["num_frames"])))[:nfr]; s.frames = list(range(len(s.rows))); s.kept = list(range(min(s.no, K)))
    def mask(s, fi, ob):
        c = s.counts[s.rows[fi] * s.no + ob]; return Mk.decode({"size": [s.H, s.W], "counts": c.encode() if isinstance(c, str) else c}).astype(bool)
GDIM = 9
_dil = lambda x, k: [x := _d1(x) for _ in range(k)][-1] if k else x
def _d1(x):
    y = x.copy(); y[..., 1:, :] |= x[..., :-1, :]; y[..., :-1, :] |= x[..., 1:, :]; y[..., :, 1:] |= x[..., :, :-1]; y[..., :, :-1] |= x[..., :, 1:]; return y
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
        E_ = (ring @ cf.T) / (ring.sum(1, keepdims=True) + 1e-9)
        cy = (cf @ yy) / (a + 1e-9); cx = (cf @ xx) / (a + 1e-9)
        y0 = np.array([yy[m].min() if m.any() else 0 for m in c.reshape(n, -1)]); y1 = np.array([yy[m].max() + 1 / h if m.any() else 0 for m in c.reshape(n, -1)])
        x0 = np.array([xx[m].min() if m.any() else 0 for m in c.reshape(n, -1)]); x1 = np.array([xx[m].max() + 1 / w if m.any() else 0 for m in c.reshape(n, -1)])
        ih = np.clip(np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]), 0, None); iw = np.clip(np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]), 0, None)
        ba = (y1 - y0) * (x1 - x0); inter = ih * iw; iou = inter / (ba[:, None] + ba[None] - inter + 1e-9); ios = inter / (np.minimum(ba[:, None], ba[None]) + 1e-9)
        co = v[:, None] & v[None]; S["co"] += co; tch = (C > 0) & co; S["touch"] += tch; S["contact"] += con * co; cmax = np.maximum(cmax, con * co)
        S["enc"] += E_ * co; S["iou"] += iou * co; S["ios"] += ios * co; S["dy"] += (cy[:, None] - cy[None]) * co; S["dx"] += np.abs(cx[:, None] - cx[None]) * co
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
