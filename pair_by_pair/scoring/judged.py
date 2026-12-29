"""Relation, triplet and object scores with exact words and with an LLM judge (stored verdicts), for TraSeR and our model.

    python scoring/judged.py --rows results/bench.jsonl.gz

Relation: right pair, predicate and time (IoU >= 0.5). Triplet: the relation is right and both object names are right. Object: share of labelled objects with the right name.
Judged = every verdict except "mismatch" counts, for predicates and for object names."""
import argparse, collections, dataclasses, json, os, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); a = ap.parse_args()
L.load_vis("visibility.npz"); M = L.read_rows([a.rows]); T, GT, GO = {}, collections.defaultdict(dict), {}
J = json.load(open(f"{L.D}/object_verdicts.json")); TN = json.load(open(f"{L.D}/traser/names.json"))
for f in ("svg2", "sav", "pvsg", "vidor"):
    for o in map(json.loads, open(f"{L.D}/traser/{f}_t.dd")):
        v = str(o["video_id"])
        if "error" not in o: T[v] = dict(o, times=M[v]["times"]) if "times" in M[v] else o
for b, f in (("SVG2test", "gt_vipseg"), ("SVG2test", "gt_sav"), ("PVSG", "gt_pvsg"), ("VidOR", "gt_vidor")):
    for r in pq.read_table(f"{L.D}/gt/{f}.parquet").to_pylist():
        v = str(r["video_id"]); GT[b][v] = [[g[0], g[1], g[2], [s for s in g[3] if len(s) == 2]] for g in json.loads(r["relationships"])]
        GO[v] = {int(k.split("_")[1]): L.norm(x) for ob in json.loads(r["objects"]) for k, x in ob.items() if k.startswith("object_")}
NAME = {"TraSeR": {v: {T[v]["kept_obj_ids"][int(j)]: L.norm(x) for j, x in q.items()} for v, q in TN.items() if v in T},
        "Ours": {v: {L.kept_of(r)[int(q["j"])]: L.norm(q["name"]) for q in r.get("nodes") or []} for v, r in M.items() if "error" not in r}}
PRED = {"TraSeR": {v: L.predict(r, dataclasses.replace(L.PRIMARY, long_s=-1.0)) for v, r in T.items()}, "Ours": {v: L.predict(r, L.PRIMARY) for v, r in M.items()}}
def same_name(g, p, judged):
    if not g or not p: return False
    if g == p: return True
    k = f"object name|||{g}|||{p}"
    if judged and k not in J: MISSING.add((g, p))
    return judged and not J.get(k, "mismatch").startswith("mismatch")
MISSING = set()
def triplets(P, gt, N, G, judged):
    P2 = {k: sp for k, sp in P.items() if all(same_name(G.get(x), N.get(x), judged) for x in (k[0], k[2]))}
    c = L.count(P2, gt, judged); return [c[0], len(P), c[2], c[3]]
for judged in (False, True):
    for b in GT:
        vv = sorted(GT[b]); X = {}
        for s in PRED:
            n = np.array([[sum(same_name(g, NAME[s].get(v, {}).get(i), judged) for i, g in GO[v].items()), len(GO[v])] for v in vv], float)
            X[s] = dict(relation=np.array([L.count(PRED[s].get(v, {}), GT[b][v], judged) for v in vv], float), object=np.c_[n, n],
                        triplet=np.array([triplets(PRED[s].get(v, {}), GT[b][v], NAME[s].get(v, {}), GO[v], judged) for v in vv], float))
        for m in ("triplet", "relation", "object"):
            S = {s: L.stats(X[s][m]) for s in X}; d = L.diff(X["Ours"][m], X["TraSeR"][m])
            print("judged" if judged else "exact ", f"{b:9s}{m:9s}", " | ".join(f"{k}: TraSeR {S['TraSeR'][k]:5.2f}  ours {S['Ours'][k]:5.2f}  {d[k][0]:+.2f} [{d[k][1]:.2f}, {d[k][2]:.2f}]{L.star(d[k])}" for k in (("R",) if m == "object" else ("P", "R", "F1"))))
if MISSING or L.UNJUDGED: print("without a verdict, counted as wrong:", len(MISSING), "object names,", len(L.UNJUDGED), "predicates")
