"""Precision, recall and F1 of one model against TraSeR on SVG2test (100 videos), PVSG-val (62) and VidOR-val (835). CPU, under a minute.

    python scoring/score.py --rows results/bench.jsonl.gz

A predicted relation is correct if the ordered object pair and the predicate match and its time overlaps the label by at least 0.5 IoU.
TraSeR is scored in its best of three timing versions: each relation lasts while both objects are visible."""
import argparse, collections, dataclasses, json, os, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--tau", type=float, default=0.20); a = ap.parse_args()
rule = dataclasses.replace(L.PRIMARY, tau=a.tau); GT = collections.defaultdict(dict)
for b, f in (("SVG2test", "gt_vipseg"), ("SVG2test", "gt_sav"), ("PVSG", "gt_pvsg"), ("VidOR", "gt_vidor")):
    for r in pq.read_table(f"{L.D}/gt/{f}.parquet").to_pylist():
        GT[b][str(r["video_id"])] = [[g[0], g[1], g[2], [s for s in g[3] if len(s) == 2]] for g in json.loads(r["relationships"])]
L.load_vis("visibility.npz"); R = L.read_rows([a.rows]); T = {}
assert set(R) == {v for b in GT for v in GT[b]}, "the rows must cover exactly the benchmark videos"
for f in ("svg2", "sav", "pvsg", "vidor"):
    for o in map(json.loads, open(f"{L.D}/traser/{f}_t.dd")):
        v = str(o["video_id"])
        if "error" not in o: T[v] = dict(o, times=R[v]["times"]) if "times" in R[v] else o
SYS = {"TraSeR": {v: L.predict(r, dataclasses.replace(rule, long_s=-1.0)) for v, r in T.items()}, "Ours": {v: L.predict(r, rule) for v, r in R.items()}}
for b in GT:
    print(b, f"({len(GT[b])} videos)"); X = {n: np.array([L.count(s.get(v, {}), GT[b][v]) for v in sorted(GT[b])], float) for n, s in SYS.items()}
    for n, x in X.items(): print(f"  {n:7s}", L.show(L.stats(x)))
    print("  Ours minus TraSeR", L.show_d(L.diff(X["Ours"], X["TraSeR"])))
