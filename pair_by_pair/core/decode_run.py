"""Decode ONE set of videos with one trained model on one card:

    python core/decode_run.py --config experiments/M1.json --weights DIR --out DIR --which dev [--check]
    --which dev | bench | <name of an entry of "decodes" in the config>;  --weights DIR with D_<ARM>_lora.pt + D_<ARM>_marks.pt, or "none" = the untouched public model

Card: env ABL_CARD. "a6000" (default): bf16, 3 processes, one video at a time each; with FAST_DEC=1 in the config 2 processes that answer many videos at once (core/fast_decode.py). "2080ti": fp16, 1 process, many at once. Model, weights and videos are read from RAM (/dev/shm/svg2_decode/..., always removed at the end). Rows: DIR/<which>.jsonl; settings, seconds, peak memory: DIR/<which>.meta.json.
Rows are kept per process in DIR/<which>_parts, so a killed decode goes on where it stopped; videos that failed (e.g. out of memory) are tried once more by a single process.
"bench" = the 997 benchmark videos, SEALED: rows are written and counted, never scored here. No other decode may use benchmark videos.

One entry of "decodes": {"name", "roles": [...] (default: all 7 development roles), "env": {...}, "procs": 3}. Useful env keys: N_SLOTS, DECODE_PAIRS (pair file), MAX_FRAMES, OBJ_PICK + OBJ_FILE, SLOTS_SEE_EACH_OTHER, SEQ_COMMIT (argmax | 0.10), D_DEV_LIMIT.
The config's own env applies too, except what only concerns training. A "bench_env" field of the config is added for the benchmark decode."""
import argparse, atexit, glob, json, os, re, shutil, signal, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); K = os.path.abspath(os.environ.get("SVG2_ROOT", "svg2_data")); V = f"{K}/s1venv/bin/python"
if __name__ == "__main__" and os.path.exists(V) and sys.executable != V: os.execv(V, [V, "-u"] + sys.argv)
sys.path.insert(0, HERE); from train_run import D, TI, checked, clean_env, die_with_parent, finish_env, kt_file, load_cfg, model_env, resolve, say, sha, T0
DEV = ["devc", "dev", "devf", "vidor", "vidor_s", "vidvrd", "pvsgtr"]; RAM = os.environ.get("ABL_RAM", "/dev/shm/svg2_decode"); CARD = os.environ.get("ABL_CARD") or "a6000"; FAST = f"{HERE}/fast_decode.py"
FAST_ON = ("2080ti",)                                                  # cards where fast_decode.py has been checked against the one-at-a-time code; add "a6000" after _speed/decode/a6000.py has run
TRAIN_ONLY = {"MARK_SHUFFLE", "N_SLOTS", "NO_SOFT", "TRAIN_PAIRS", "D_LR", "D_LR_MARK", "D_ACCUM", "D_LIMIT", "TRAIN_REPEAT", "CKPT_STEPS", "NO_EXTRA", "NO_NEG_CORR", "EXTRA_SLOTS", "EXTRA_NEG", "EXTRA_R1", "INIT_SEED", "PSEUDO_SOFT", "PSEUDO_TAU", "CTL_MAXTOK", "STOP_AFTER_CONSUMED", "MILESTONES", "LOSS_TRACE", "NODE_ONLY_SRC"}

def plan(cfg, which):
    """-> roles, env of this decode, number of processes, pack, expected number of videos (None: whatever the pack holds)"""
    base = {k: v for k, v in cfg["env"].items() if k not in TRAIN_ONLY}
    if which == "bench": return ["test"], dict(base, **{k: str(v) for k, v in (cfg.get("bench_env") or {}).items()}), 3, D["bench_pack"], D.get("bench_n", 997)
    d = next((x for x in cfg.get("decodes") or [] if x["name"] == which), {"name": "dev"} if which == "dev" else None); assert d, f'no decode named {which} in the config'
    roles = d.get("roles") or DEV; roles = roles.split(",") if isinstance(roles, str) else list(roles); assert set(roles) <= set(DEV), f"roles {roles}: only development roles here (the benchmarks are --which bench)"
    return roles, dict(base, **{k: str(v) for k, v in (d.get("env") or {}).items()}), int(d.get("procs", 3)), D["dev_pack"], None
def weight_file(d, arm):
    w = [p for p in sorted(glob.glob(f"{d}/D_*_lora.pt")) if not re.search(r"_v\d+\.pt$", p)]; w = [p for p in w if os.path.basename(p) == f"D_{arm}_lora.pt"] or w; assert len(w) == 1, f"weights in {d}: {w}"; return w[0]
def read_rows(p):
    """rows of one process; a line cut off by a kill is dropped"""
    r = []
    for l in open(p) if os.path.exists(p) else []:
        try: r.append(json.loads(l))
        except ValueError: pass
    return r

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True); ap.add_argument("--which", required=True); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    cfg = load_cfg(a.config); arm = cfg["arm"]; kt = kt_file(cfg)
    if CARD == "2080ti" and not cfg.get("kt_code") and not cfg.get("backbone") and os.path.exists(f"{TI}/kt_D.py"): kt = f"{TI}/kt_D.py"      # 11 GB, fp16: the copy that also trains there
    compile(open(kt).read(), kt, "exec"); out = os.path.abspath(a.out); roles, denv, nproc, pack, expect = plan(cfg, a.which); bench = a.which == "bench"
    pf = resolve(denv["DECODE_PAIRS"]) if denv.get("DECODE_PAIRS") else checked(D["bench_pairs"] if bench else D["dev_pairs"])
    e = dict(model_env(cfg), LORA="none", MARKS="none", D_MODE="D3", D_ALLROLES="1", D3_ROLES=",".join(roles), D3_CLOCK="none", N_SLOTS="90", MARK_SHUFFLE="0", D_LOGP="1", WORKERS="6", REP_PENALTY="1.0", PAIRS45=pf)      # REP_PENALTY: every arm writes plain greedy answers; only the graph reads it, p_rel is then the model's own probability
    if not bench: e["GT_OUT"] = "1"                                    # the benchmark rows keep exactly the format of the final run
    if arm == "SEQ": e["SEQ_COMMIT"] = "argmax"                        # picked on the calibration videos in RESEARCH_LOG 234
    if arm == "CTL": e.update(MAX_NEW_GRAPH="4096", RECORD_LP="1")
    e = finish_env(e, denv, kt); nproc = int(e.pop("DEC_PROCS", nproc)); e.pop("DECODE_PAIRS", None)
    assert CARD in ("a6000", "2080ti"), CARD; e.pop("DTYPE", None); CARD == "2080ti" and e.update(DTYPE="fp16")          # 2080 Ti: 11 GB, no bf16
    ours = sha(kt) in {sha(p) for p in (f"{HERE}/kt_D.py", f"{TI}/kt_D.py") if os.path.exists(p)}
    if CARD in FAST_ON and ours and "Qwen3" not in (cfg.get("backbone") or ""): e.setdefault("FAST_DEC", "1")      # many videos at once (core/fast_decode.py). FAST_DEC in the config decides otherwise. Another backbone or a changed copy of kt_D.py (zero-shot): one at a time
    fast = e.get("FAST_DEC") == "1"; nproc = 1 if CARD == "2080ti" or fast and cfg.get("backbone") else min(nproc, 2) if fast else nproc
    if os.environ.get("ABL_SHARED"): nproc = 1 if cfg.get("backbone") else min(nproc, 2)      # somebody else is on the card too: leave them room
    R0 = json.load(open(f"{pack}/kt_roles.json")); lim = int(e.get("D_DEV_LIMIT", 10 ** 9)); want = {}
    for rl in roles:                                                   # kt_D's own selection rule: first role wins, D_DEV_LIMIT per role and source
        for s in sorted(R0):
            for v in R0[s].get(rl, [])[:lim]: want.setdefault((s, str(v)), rl)
    P = json.load(open(pf)); lost = [k for k in want if "%s/%s" % k not in P]; assert not lost or arm == "CTL", f"{len(lost)} videos without an entry in {pf}, e.g. {lost[:3]}"; assert expect is None or len(want) == expect, (len(want), expect)
    say(a.which, "| arm", arm, "| videos", len(want), {rl: sum(x == rl for x in want.values()) for rl in roles}, "| pairs asked per video, mean", round(sum(min(len(P.get("%s/%s" % k, [])), int(e["N_SLOTS"])) for k in want) / max(len(want), 1), 1), "| pair file", os.path.relpath(pf, K)); del P
    if e.get("OBJ_PICK") == "picker": assert e.get("OBJ_FILE"), "OBJ_PICK=picker needs OBJ_FILE"; say("kept objects chosen for", sum("%s/%s" % k in (X := json.load(open(e["OBJ_FILE"]))) for k in want) if want else 0, "videos")
    none = a.weights == "none"
    if not none and not glob.glob(f"{a.weights}/D_*_lora.pt"): assert a.check, f"no weights in {a.weights}"; say("NOTE: no weights yet in", a.weights)
    if a.check: say("settings", json.dumps({k: v for k, v in e.items() if k not in ("HF_HUB_OFFLINE", "PYTHONUNBUFFERED", "SKIP_PIP")})); say("CHECK PASSED"); return 0
    lora = None if none else weight_file(a.weights, arm); ws = {} if none else {os.path.basename(p): sha(p) for p in (lora, lora.replace("_lora", "_marks"))}; say("weights", "none: the untouched public model" if none else {f: h[:16] for f, h in ws.items()})
    assert not (bench and ws.get("D_SG_lora.pt", "").startswith("9af9d87daa0379b7")), "refusing to benchmark the Step 3 starting weights"
    path_like = ("PAIRS45", "OBJ_FILE", "VOCAB_FILE"); key = dict(weights=ws, kt=sha(kt), env=dict({k: v for k, v in e.items() if k not in path_like + ("WORKERS", "TAR_CACHE", "PROC_DIR", "BACKBONES_DIR")}, **{k: sha(e[k]) for k in path_like if e.get(k)}), roles=roles, card=CARD, precision=e.get("DTYPE", "bf16"), **(dict(fast=sha(FAST)) if fast else {}))      # what the rows depend on: files by content, not by folder
    parts = f"{out}/{a.which}_parts"; os.makedirs(parts, exist_ok=True)
    old = json.load(open(f"{out}/{a.which}.meta.json")) if os.path.exists(f"{out}/{a.which}.meta.json") and os.path.exists(f"{out}/{a.which}.jsonl") else {}
    if old and all(old.get(k) == v for k, v in json.loads(json.dumps(key)).items()): say("already decoded with these settings:", f"{out}/{a.which}.jsonl"); return 0
    if os.path.exists(f"{parts}/key.json") and json.load(open(f"{parts}/key.json")) != json.loads(json.dumps(key)): say("rows from other settings or weights found: starting this decode again"); shutil.rmtree(parts); os.makedirs(parts)
    json.dump(key, open(f"{parts}/key.json", "w"), indent=1)
    def have():
        g = {}
        for p in sorted(glob.glob(f"{parts}/*/dev_*.jsonl")):
            for r in read_rows(p):
                k = (r["source"], str(r["video_id"]))
                if k in want and (k not in g or "error" in g[k]): g[k] = r
        return g
    # ---- RAM copy: code, model, weights, videos
    R = f"{RAM}/{cfg['id']}_{a.which}_{os.getpid()}"; e["TAR_CACHE"] = f"{R}/tar_cache"; tidy = lambda: (shutil.rmtree(R, True), os.path.isdir(RAM) and not os.listdir(RAM) and os.rmdir(RAM)); atexit.register(tidy)
    for s_ in (signal.SIGTERM, signal.SIGINT): signal.signal(s_, lambda *_: sys.exit(143))
    if len([r for r in have().values() if "error" not in r]) < len(want):
        for d in glob.glob(f"{RAM}/{cfg['id']}_{a.which}_*"): shutil.rmtree(d, ignore_errors=True)          # left by a killed start of this same config (one job per config id)
        os.makedirs(f"{R}/w"); shutil.copy(kt, f"{R}/kt_D.py"); fast and shutil.copy(FAST, R); shutil.copytree(pack, f"{R}/pack")
        if not none: [shutil.copy(p, f"{R}/w/") for p in (lora, lora.replace("_lora", "_marks"))]
        if os.environ.get("SMOKE") != "1": shutil.copytree(e["QWEN_DIR"], f"{R}/qwen"); shutil.copytree(e["PROC_DIR"], f"{R}/proc"); e.update(QWEN_DIR=f"{R}/qwen", PROC_DIR=f"{R}/proc")
        say("copied to RAM")
    rc = []; t0 = time.time()
    for attempt, k in ((0, nproc), (1, 1)):                            # second round: one process for whatever is missing
        g = have(); todo = [q for q in want if q not in g or "error" in g[q]]
        if not todo: break
        say("round", attempt + 1, "videos to do", len(todo), "with", k, "process(es)"); procs = []
        for i in range(k):
            pk = f"{R}/pack_{attempt}_{i}"; o = f"{parts}/r{attempt}_{i}_{os.getpid()}"; os.makedirs(pk); os.makedirs(o); sub = {}
            for s in R0: os.symlink(f"{R}/pack/{s}", f"{pk}/{s}")
            for s, v in todo[i::k]: sub.setdefault(s, {}).setdefault(want[s, v], []).append(v)
            json.dump(sub, open(f"{pk}/kt_roles.json", "w"))
            c = dict(clean_env(kt), **e, PACK_DIR=pk, OUT=o, SCRATCH=f"{R}/scratch_{attempt}_{i}", D_WEIGHTS_GLOB="none" if none else f"{R}/w/{os.path.basename(lora)}"); c.pop("D_DEV_LIMIT", None); c["D2_MIN_FRAC"] = "0"; c = {x: y for x, y in c.items() if not x.startswith("FAST_") or x == "FAST_DEC"}
            if fast: c.update(FAST_PROCS=str(k), **(dict(FAST_ROWS="1", FAST_GRAPHS="0") if attempt else {}))      # what failed once: alone on the card, nothing recorded
            if fast and CARD != "2080ti": c["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"      # with expandable segments the first recorded step reserves address space for about 3 whole cards; on 48 GB that is over the 204.8 GB a job may have
            procs.append(subprocess.Popen([sys.executable, "-u", f"{R}/kt_D.py"], env=c, stdout=open(f"{o}/log.txt", "w"), stderr=subprocess.STDOUT, preexec_fn=die_with_parent)); procs[-1].log = f"{o}/log.txt"
        last = time.time()
        while any(p.poll() is None for p in procs):
            time.sleep(2)
            if time.time() - last > 60: last = time.time(); say("KG_PROGRESS", len(have()), "of", len(want))
        rc = [p.returncode for p in procs]; say("round", attempt + 1, "exit codes", rc)
        for p in procs:
            if p.returncode: print("---- end of", p.log); print(open(p.log, errors="replace").read()[-2500:], flush=True)
    g = have(); rows = [g[k] for k in want if k in g]; err = [r for r in rows if "error" in r]; metas = [json.load(open(p)) for p in glob.glob(f"{parts}/*/*.jsonl.meta")]
    say("rows", len(rows), "of", len(want), "errors", len(err), [str(r["error"])[:200] for r in err[:3]])
    if len(rows) < len(want) or err: return 1                          # the rows stay in <which>_parts; the next start goes on from there
    with open(f"{out}/{a.which}.jsonl.tmp", "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(f"{out}/{a.which}.jsonl.tmp", f"{out}/{a.which}.jsonl")
    json.dump(dict(key, id=cfg["id"], which=a.which, rows=len(rows), processes=nproc, seconds_this_start=round(time.time() - t0), video_seconds=round(sum(r.get("latency_s", 0) for r in rows), 1), cut_answers=sum(bool(x.get("cut")) for r in rows for x in r.get("rels", [])),
                   peak_gb=max([m["peak_gb"] for m in metas], default=None), peak_reserved_gb=max([m["peak_reserved_gb"] for m in metas], default=None)), open(f"{out}/{a.which}.meta.json", "w"), indent=1)
    for p in glob.glob(f"{parts}/*/dev_*.jsonl"): os.remove(p)       # now in <which>.jsonl; logs stay
    say("DONE", f"{out}/{a.which}.jsonl", "(sealed: not scored)" if bench else ""); return 0
if __name__ == "__main__": sys.exit(main())
