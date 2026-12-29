"""Packs the benchmark videos (SVG2test 100, PVSG-val 62, VidOR-val 835) and computes the pair features that pick_pairs.py reads."""
import glob, os, json, tarfile, collections, numpy as np, torch, pyarrow.parquet as pq, pyarrow as pa
from pycocotools import mask as Mk
from multiprocessing import Pool
K = os.path.abspath(os.environ.get("SVG2_ROOT", "svg2_data")); D = f"{K}/data"; O = f"{K}/out/kt_pack_bench"; os.makedirs(O, exist_ok=True)
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from geometry import *
def masks_rows(path, keep=None):
    out = {}
    for b in pq.ParquetFile(path).iter_batches(batch_size=128):
        for r in b.to_pylist():
            if keep is None or str(r["video_id"]) in keep: out[str(r["video_id"])] = r
    return out
CFG = {"b_svg2": (f"{D}/svg2test-vipseg", "masks_vipseg.parquet", "gt_vipseg.parquet", 3, 2.0, None),
       "b_sav": (f"{D}/sav", "masks_sav.parquet", "gt_sav.parquet", 12, 2.0, None),
       "b_pvsg": (f"{D}/pvsg-val-traser", "masks.parquet", "gt.parquet", 1, None, "meta.json"),
       "b_vidor": (f"{D}/vidor", "masks_vidor.parquet", "gt_vidor.parquet", 1, None, "vidor_meta.json")}
def jpgs(root, v):
    for d in (f"{root}/frames/{v}", f"{root}/{v}"):
        f = sorted(glob.glob(f"{d}/*.jpg"))
        if f: return f
    return []
def feat_job(a):
    name, v, r = a
    try:
        src = Src(r, int(r["num_frames"])); idx = pick_frames(len(src.frames), MAX_FRAMES); G = frame_geom(src, idx); P22, F22 = static22(r)
        return dict(source=name, video_id=v, role="test", n=len(src.kept), geom=np.asarray(G, np.float16), pairs22=P22,
                    f22=np.asarray(F22, np.float32) if F22 else np.zeros((0, 22), np.float32))  # numpy: torch fd-sharing over Pool ran out of fds
    except Exception as e: return dict(source=name, video_id=v, error=repr(e)[:200])
ROLES, FEAT, INFO = {}, [], {}
for name, (root, mf, gf, stride, fps, metaf) in CFG.items():
    gt = {str(r["video_id"]): r for r in pq.read_table(f"{root}/{gf}").to_pylist()}; M = masks_rows(f"{root}/{mf}")
    meta = json.load(open(f"{root}/{metaf}")) if metaf else None; vids, rows, mt, fr = [], [], {}, {}
    for v in sorted(M):
        if v not in gt: continue
        F = jpgs(root, v)
        if not F: continue
        r = M[v]; nf, no = int(r["num_frames"]), int(r["num_objects"]); keep = list(range(0, nf, stride))[:len(F)]; F = F[:len(keep)]
        r2 = dict(video_id=v, mask_height=r["mask_height"], mask_width=r["mask_width"], num_frames=len(keep), num_objects=no,
                  counts=[r["counts"][k * no + o] for k in keep for o in range(no)])
        vids.append(v); rows.append(r2); fr[v] = F; mt[v] = dict(fps_eff=float(meta[v]["fps_eff"]) if meta else fps, jpgs=len(F), mask_stride=stride)
    o = f"{O}/{name}"; os.makedirs(o, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), f"{o}/masks_train.parquet"); pq.write_table(pa.Table.from_pylist([gt[v] for v in vids]), f"{o}/labels_train.parquet")
    json.dump(mt, open(f"{o}/meta_train.json", "w"))
    with tarfile.open(f"{o}/frames_{name}.tar", "w") as tf:
        for v in vids:
            for i, p in enumerate(fr[v]): tf.add(p, arcname=f"frames/{v}/{i:05d}.jpg")
    ROLES[name] = {"test": vids}
    with Pool(32) as pool: res = pool.map(feat_job, [(name, v, r) for v, r in zip(vids, rows)], chunksize=2)
    err = [x for x in res if "error" in x]
    for x in res:
        if "error" not in x: x["geom"] = torch.from_numpy(x["geom"]); x["f22"] = torch.from_numpy(x["f22"])
    FEAT += [x for x in res if "error" not in x]
    INFO[name] = dict(videos=len(vids), gt_rows=len(gt), feat_errors=len(err), err_examples=err[:3], clock_expected=sum(mt[v]["jpgs"] > MAX_FRAMES for v in vids),
                      no_covis=sum(1 for x in res if "error" not in x and not x["pairs22"]), MB={f: os.path.getsize(f"{o}/{f}") >> 20 for f in os.listdir(o)})
    print(name, json.dumps(INFO[name]), flush=True)
json.dump(ROLES, open(f"{O}/kt_roles.json", "w")); json.dump(INFO, open(f"{O}/pack_info.json", "w"), indent=1)
torch.save(FEAT, f"{K}/out/kt_bench_feats.pt")
print("SAVED", len(FEAT), collections.Counter((o["source"], o["role"]) for o in FEAT), flush=True); os.system(f"du -sh {O}")
