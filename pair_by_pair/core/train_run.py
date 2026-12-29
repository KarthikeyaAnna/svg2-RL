"""Train ONE config on one 48 GB card:

    python core/train_run.py --config experiments/M1.json --out DIR --check     # CPU: inputs, hashes, every training item present; no model
    python core/train_run.py --config experiments/M1.json --out DIR             # trains; started again after a kill it goes on from the last saved state

Same packs in the same order as the final run (pack order names the sources and feeds the training shuffle), so the same list gives the same videos in the same order for every arm.
Writes DIR/D_<ARM>_lora.pt, D_<ARM>_marks.pt, D_<ARM>_train.json (result; every video that was not trained, by name), train_run.json (hashes, settings, lost_videos). DIR/D_<ARM>_PARTIAL = not finished.

Config fields used here: id, arm (SG | SEQ | CTL), init (step3 | base | run id), backbone (folder in svg2/models), train_ids (file), env {kt_D switch: value}.
env keys read by the runners, not by kt_D: NO_SOFT=1 (drop the soft copies), TRAIN_PAIRS (pair file for training), TASKCOND=0 (same plain prompt for every source).
Files may be given relative to ablations/ or to svg2/ on the server."""
import argparse, collections, ctypes, glob, gzip, hashlib, json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); TI = f"{ROOT}/core_ti"; K = os.path.abspath(os.environ.get("SVG2_ROOT", "svg2_data")); V = f"{K}/s1venv/bin/python"
if __name__ == "__main__" and os.path.exists(V) and sys.executable != V: os.execv(V, [V, "-u"] + sys.argv)
O = f"{K}/out"; RES = os.environ.get("ABL_OUT", f"{K}/ablations_out")
# original order: owner 1's datasets, then owner 2's (final_run/training/train.py)
PACKS = {"svg2-kt-fresh": f"{O}/kt_pack_f", "svg2-kt-ood": f"{O}/kt_pack_ood", "svg2-kt-pack": f"{O}/kt_pack", "svg2-s3-a": f"{O}/svg2-s3-a", "svg2-s3-b": f"{O}/svg2-s3-b", "svg2-s3-c": f"{O}/svg2-s3-c",
         "svg2-s3-vipseg": f"{O}/svg2-s3-vipseg", "svg2-pvsgtr": f"{O}/kt_pack_pvsgtr", "svg2-s3-v": f"{O}/svg2-s3-v"}
D = dict(packs=PACKS, dev_pack=f"{K}/ablations/data/dev_pack", bench_pack=f"{O}/kt_pack_bench", train_pairs=f"{O}/svg2-s3b-meta/pairs150_s3b_train.json", dev_pairs=f"{O}/svg2-s3v-meta/pairs90_s3v_dev.json", bench_pairs=f"{HERE}/data/pairs90_s3_bench.json",
         pseudo=f"{HERE}/data/pseudo_s3q.jsonl.gz", vocab=f"{HERE}/data/vocab_s3v.json", models=f"{K}/models", proc=f"{K}/qwen_proc", step3=f"{K}/step3v/s3final/out", tar_cache=f"{K}/ablations/data/tar_cache")
SHA = {"pairs150_s3b_train.json": "30567b594df8", "pairs90_s3v_dev.json": "e120785bf8bc", "pairs90_s3_bench.json": "01a405b44865", "pseudo_s3q.jsonl.gz": "584c7a610cfe", "vocab_s3v.json": "740b1e92d931"}     # first characters of sha256
STEP3 = {"D_SG_lora.pt": "9af9d87daa0379b7", "D_SG_marks.pt": "2303616dc285a8e7"}
if os.environ.get("ABL_TEST"): D.update(json.load(open(os.environ["ABL_TEST"]))); print("TEST INPUTS from", os.environ["ABL_TEST"], flush=True)          # tests/test_core_*.py only
T0 = time.time()
def say(*a): print("[run %6.0fs]" % (time.time() - T0), *a, flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()
def checked(p):
    """an input file of the original run must still be that file"""
    assert os.path.exists(p), f"missing input {p}"; w = SHA.get(os.path.basename(p))
    if w and not os.environ.get("ABL_TEST"): assert sha(p).startswith(w), f"{p} is not the original file"
    return p
def resolve(p):
    for b in ("", ROOT, K):
        if os.path.exists(os.path.join(b, p)): return os.path.abspath(os.path.join(b, p))
    raise SystemExit(f"file not found (tried {ROOT} and {K}): {p}")
def load_cfg(path):
    c = json.load(open(path)); assert c["arm"] in ("SG", "SEQ", "CTL"), c["arm"]; c["env"] = {k: str(v) for k, v in (c.get("env") or {}).items()}; return c
def kt_file(cfg): return resolve(cfg.get("kt_code") or f"{HERE}/kt_D.py")            # another base model may bring its own copy of the trainer
def switches(kt): return set(re.findall(r'(?:environ(?:\.get|\.setdefault)?[\[(]|_sw\()\s*"([A-Z][A-Z0-9_]*)"', open(kt).read())) - {"SMOKE", "PYTORCH_CUDA_ALLOC_CONF", "KG_DEADLINE_TS"}
def clean_env(kt): return {k: v for k, v in os.environ.items() if k not in switches(kt)}            # a stray variable of the shell must never change a run
def model_env(cfg):
    """settings that training and decoding share"""
    m = f"{D['models']}/{cfg.get('backbone') or 'Qwen2.5-VL-3B-Instruct'}"; assert os.path.exists(f"{m}/config.json"), f"no model in {m}"
    e = dict(ATTN="sdpa", TAG="kt", SOURCES="", SKIP_PIP="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", QWEN_DIR=m, PROC_DIR=resolve(cfg["proc"]) if cfg.get("proc") else D["proc"], TAR_CACHE=D["tar_cache"], BACKBONES_DIR=f"{ROOT}/backbones", D_ARM=cfg["arm"], NODE_SLOTS="1", AUG_SUB_P="0",
             VOCAB="1", TASKCOND="1", VOCAB_FILE=checked(D["vocab"]), FIX_DECIMAL="1", FIX_CUT="1")
    return e
def finish_env(e, cfg_env, kt):
    """config values on top; paths made absolute; unknown names refused (a typo would silently train the default)"""
    bad = set(cfg_env) - switches(kt) - {"NO_SOFT", "TRAIN_PAIRS", "DECODE_PAIRS", "WORKERS", "DEC_PROCS"}; assert not bad, f"unknown switches in the config: {sorted(bad)}"
    e = dict(e, **{k: resolve(v) if v.endswith((".json", ".json.gz", ".jsonl")) else v for k, v in cfg_env.items()})
    if e.get("TASKCOND") == "0": e["PLAIN_TASK"] = "1"
    return e
def die_with_parent(): ctypes.CDLL(None).prctl(1, 15)                 # the child gets SIGTERM when we die, whatever killed us
def init_weights(cfg):
    i = cfg.get("init") or "step3"
    if i == "base": return None
    d = D["step3"] if i == "step3" else f"{RES}/weights_copy/{i}"; w = [p for p in sorted(glob.glob(f"{d}/D_*_lora.pt")) if not re.search(r"_v\d+_?|_v\d+\.pt$", os.path.basename(p))]
    if not w: return d                                                 # not trained yet: only --check may go on
    assert len(w) == 1, w; return w[0]
def train_list(cfg):
    """{source: [ids]}; "plvidor" / "plvidvrd" = the soft copies"""
    t = {s: list(map(str, v)) for s, v in json.load(open(resolve(cfg["train_ids"]))).items() if v}
    if cfg["env"].get("NO_SOFT") == "1": t = {s: v for s, v in t.items() if not s.startswith("pl")}
    return t

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    cfg = load_cfg(a.config); arm = cfg["arm"]; out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); run = f"{out}/_run"; kt = kt_file(cfg); compile(open(kt).read(), kt, "exec")
    ids = train_list(cfg); n = sum(map(len, ids.values())); soft = any(s.startswith("pl") for s in ids); tp = resolve(cfg["env"]["TRAIN_PAIRS"]) if cfg["env"].get("TRAIN_PAIRS") else checked(D["train_pairs"])
    w = init_weights(cfg); ws = {}
    if w and os.path.isfile(w):
        m = w.replace("_lora", "_marks"); ws = {os.path.basename(p): sha(p) for p in (w, m)}
        if (cfg.get("init") or "step3") == "step3" and not os.environ.get("ABL_TEST"): assert all(ws[f].startswith(h) for f, h in STEP3.items()), f"not the Step 3 starting weights: {ws}"
        say("start weights", w, {f: h[:16] for f, h in ws.items()})
    elif w: assert a.check, f"the start weights do not exist yet: {w}"; say("NOTE: start weights not there yet:", w)
    else: say("start: the public model, fresh LoRA and marks, seed 0")
    e = dict(model_env(cfg), LORA=w or "none", MARKS=w.replace("_lora", "_marks") if w else "none", D_LR="5e-5" if w else "1e-4", LAMBDA_NODE="0.5", NODE_ONLY_SRC="vipseg", EXTRA_SLOTS="1", EXTRA_NEG="10", EXTRA_R1="150", MARK_SHUFFLE="1",
             CKPT_STEPS="40", D_DEV_LIMIT="0", FAST_TRAIN="1", PAIRS45=tp, TRAIN_IDS=f"{run}/train_ids.json", WORKERS="12")
    if not w: e["INIT_SEED"] = "0"
    if soft: e.update(PSEUDO_ROWS=f"{run}/pseudo.jsonl", PSEUDO_TAU="0.10", PSEUDO_SOFT="0" if arm == "CTL" else "1")                # the graph arm has no yes/no per pair: hard labels at Step 3's own cut
    if arm == "CTL": e["CTL_MAXTOK"] = "4096"                          # = the decode limit
    card = os.environ.get("ABL_CARD") or "a6000"; assert card in ("a6000", "2080ti"), card
    if card == "2080ti":                                               # 11 GB, no bf16: its own copy of kt_D.py, which works in less memory (core_ti/), not the fast engine
        assert not cfg.get("backbone") and os.path.exists(f"{TI}/kt_D.py"), "a 2080 Ti trains the 3B only, with core_ti/kt_D.py"; kt = f"{TI}/kt_D.py"; e.update(LOWMEM="1", DTYPE="fp16", FAST_TRAIN="0", WORKERS="6")
    e = finish_env(e, cfg["env"], kt); e["TRAIN_EXPECT"] = str(min(n, int(e.get("D_LIMIT", n))) * int(e.get("TRAIN_REPEAT", 1)))
    # ---- inputs: links in the original order; kt_entry.py turns "<source>__<file>" into the folders kt_D.py reads
    for d in glob.glob(f"{run}/pack*") + [f"{run}/inputs", f"{run}/scratch"]: shutil.rmtree(d, ignore_errors=True)
    for i, (nm, p) in enumerate(D["packs"].items()): assert os.path.exists(f"{p}/kt_roles.json"), p; d = f"{run}/inputs/x/1/{i:02d}-{nm}"; os.makedirs(os.path.dirname(d), exist_ok=True); os.symlink(p, d)
    json.dump(ids, open(f"{run}/train_ids.json", "w")); P = json.load(gzip.open(tp, "rt") if tp.endswith(".gz") else open(tp))
    miss = {s: sum(not P.get(f"{s[2:] if s.startswith('pl') else s}/{v}") for v in vv) for s, vv in ids.items()}; say("items", n, {s: len(v) for s, v in ids.items()}, "| without pairs", miss); node_only = e["NODE_ONLY_SRC"].split(",")
    assert sum(m for s, m in miss.items() if s not in node_only) <= 0.005 * n, "the pair file does not cover the training list"
    planned = {f"{s}/{v}" for s, vv in ids.items() for v in vv if (e["NODE_SLOTS"] == "0" if s in node_only else not P.get(f"{s[2:] if s.startswith('pl') else s}/{v}"))}; del P      # nothing to train on: no pairs, or object-only videos without name slots
    if soft:
        need = {(s, v) for s, vv in ids.items() if s.startswith("pl") for v in vv}; rows = {("pl" + r["source"], str(r["video_id"])): l for l in gzip.open(checked(D["pseudo"]), "rt") for r in [json.loads(l)]}
        assert need <= set(rows), f"{len(need - set(rows))} soft copies without a row in the pseudo file"; open(f"{run}/pseudo.jsonl", "w").writelines(l for k, l in rows.items() if k in need)
    info = dict(id=cfg["id"], arm=arm, card=card, precision=e.get("DTYPE", "bf16"), init=cfg.get("init") or "step3", init_sha=ws, items=n, trained_items=int(e["TRAIN_EXPECT"]), code={os.path.basename(p): sha(p) for p in (kt, __file__, f"{HERE}/kt_entry.py", f"{HERE}/fast_train.py", *(glob.glob(f"{TI}/*.py") if card == "2080ti" else ()))}, train_ids_sha=sha(resolve(cfg["train_ids"])), pairs_sha=sha(tp), env=e)
    if a.check:
        import pyarrow.parquet as pq
        have = collections.defaultdict(set)
        for p in D["packs"].values():
            for s, roles in json.load(open(f"{p}/kt_roles.json")).items():
                f = next((x for x in (f"{p}/{s}/labels_train.parquet", f"{p}/{s}__labels_train.parquet") if os.path.exists(x)), None)
                if not f: continue                                     # the loader skips these too
                g = f[:-len("labels_train.parquet")]; assert all(os.path.exists(g + x) for x in ("masks_train.parquet", "meta_train.json")) and glob.glob(g + "frames*"), g
                have[s] |= set(map(str, roles.get("train", []))) & set(map(str, pq.read_table(f, columns=["video_id"]).column(0).to_pylist()))
        bad = {s: len(set(v) - have[s[2:] if s.startswith("pl") else s]) for s, v in ids.items()}; say("items not found in the packs", bad); assert not any(bad.values())
        say("frame index cache:", len(glob.glob(f"{D['tar_cache']}/*.pkl")), "files (empty = the first run scans the tars, ~15 min)"); say("settings", json.dumps({k: v for k, v in e.items() if k not in ("HF_HUB_OFFLINE", "PYTHONUNBUFFERED", "SKIP_PIP")})); shutil.rmtree(run, ignore_errors=True); say("CHECK PASSED"); return 0
    # ---- run
    old = json.load(open(f"{out}/train_run.json")) if os.path.exists(f"{out}/train_run.json") else None
    if old and any(old.get(k, "bf16") != info[k] for k in ("train_ids_sha", "pairs_sha", "init_sha", "arm", "precision")): raise SystemExit("this folder holds a run with other inputs; use another --out")
    info["starts"] = (old or {}).get("starts", 0) + 1; json.dump(info, open(f"{out}/train_run.json", "w"), indent=1)
    c = dict(clean_env(kt), **e, KG_INPUT_ROOT=f"{run}/inputs", KT_LOCAL=f"{run}/pack", KT_SCRIPT=kt, PYTHONPATH=f"{os.path.dirname(kt)}:{HERE}", TORCHINDUCTOR_CACHE_DIR=f"{RES}/_compile_cache/inductor", TRITON_CACHE_DIR=f"{RES}/_compile_cache/triton", OUT=out, SCRATCH=f"{run}/scratch"); say("start kt_D", info["code"], "| start number", info["starts"])
    rc = subprocess.Popen([sys.executable, "-u", f"{HERE}/kt_entry.py"], env=c, preexec_fn=die_with_parent).wait()
    if rc: say("kt_D ended with exit code", rc); return rc if rc > 0 else 128 - rc
    if os.path.exists(f"{out}/D_{arm}_PARTIAL"): say("PARTIAL: stopped before the last step; start again to go on"); return 0
    info["weights"] = {f: sha(f"{out}/{f}") for f in (f"D_{arm}_lora.pt", f"D_{arm}_marks.pt")}; R = info["result"] = json.load(open(f"{out}/D_{arm}_train.json")); total = info["trained_items"]
    gone = R["prep_err_videos"] + R["oom_videos"] + R["dropped_videos"]; info["lost_videos"] = bad = [v for v in gone if v not in planned]; info["wanted_items"] = total - (len(gone) - len(bad))
    say("ITEMS trained", R["items_trained"], "of", total, "| nothing to train on, known before the start", len(gone) - len(bad), "| LOST", len(bad), dict(too_large=R["oom"], thrown_away_with_them=R["dropped"], unreadable=len(bad) - R["oom"] - R["dropped"]), bad[:20])
    assert R["items_trained"] + len(gone) == total, "items are missing without a reason: the count above does not add up"        # all starts together
    assert len(bad) <= 0.02 * total + 1, f"{len(bad)} of {total} items were lost"                       # a few videos too large for the card do not stop a run (experiments/README.md, C runs); they are named here and in train_run.json
    json.dump(info, open(f"{out}/train_run.json", "w"), indent=1)
    if not os.environ.get("ABL_RUN_DIR"):                              # started by hand: second copy here (core/launch_job.py makes its own, verified, right after this stage)
        d = f"{RES}/weights_copy/{cfg['id']}"; os.makedirs(d, exist_ok=True)
        for f, h in info["weights"].items(): shutil.copy(f"{out}/{f}", f"{d}/{f}"); assert sha(f"{d}/{f}") == h, f"copy of {f} differs"
        say("weights copied and verified:", d)
    if os.path.exists(f"{out}/D_{arm}_state.pt"): os.remove(f"{out}/D_{arm}_state.pt")          # 1.4 GB of optimiser state, useless now
    shutil.rmtree(run, ignore_errors=True); say("TRAINING DONE", {f: h[:16] for f, h in info["weights"].items()}); return 0
if __name__ == "__main__": sys.exit(main())
