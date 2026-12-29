"""Kill tests A-C feature dump on Kaggle (kgo runtime): pins transformers 4.54.1, finds v1 (traser-qtm-v4c2 output), the base
Qwen weights and the kt pack dataset, runs one shard of kt_dump.py. Paths can be overridden by env (smoke)."""
import os, sys, glob, json, time, subprocess
T0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__)); IN = os.environ.get("KG_INPUT_ROOT", "/kaggle/input")
def say(*a): print("[entry %5.0fs]" % (time.time() - T0), *a, flush=True)
def first(pats, what):
    for p in pats:
        h = sorted(glob.glob(p))
        if h: return h[0]
    raise SystemExit(f"entry: {what} not found in {pats}")
deep = lambda tail: [f"{IN}/*/*/*/{tail}", f"{IN}/*/*/{tail}", f"{IN}/*/{tail}"]
if os.environ.get("SKIP_PIP") != "1":
    wh = os.path.dirname(first(deep("wheels/transformers-4.54.1*.whl"), "transformers 4.54.1 wheel"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", wh, "transformers==4.54.1", "tokenizers<0.22", "huggingface_hub<1.0", "safetensors", "pycocotools"], check=True)
env = dict(os.environ)
if "QWEN_DIR" not in env: env["QWEN_DIR"] = os.path.dirname(first(deep("qwen25vl-3b-instruct/config.json"), "Qwen weights"))
pp = [h for p_ in deep("Qwen2.5-VL-3B-Instruct/preprocessor_config.json") for h in glob.glob(p_)]   # any mount depth (Kaggle layouts differ)
if "PROC_DIR" not in env: env["PROC_DIR"] = os.path.dirname(sorted(pp)[0]) if pp else env["QWEN_DIR"]
if "LORA" not in env: env["LORA"] = first(deep("lora_QS.pt"), "v1 LoRA (traser-qtm-v4c2)")
if "MARKS" not in env: env["MARKS"] = os.path.join(os.path.dirname(env["LORA"]), "marks_QS.pt")
if "PACK_DIR" not in env:                                          # Kaggle: flat names <source>__<file>; tars arrive UNPACKED as folders
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    flats = sorted({os.path.dirname(h) for p_ in deep("kt_roles.json") for h in glob.glob(p_)}); assert flats, "kill-test pack (kt_roles.json) not found"
    jobs = []; pks = []
    for fi_, flat in enumerate(flats):
      pk = os.environ.get("KT_LOCAL", "/tmp/kt_pack") + ("" if fi_ == 0 else f"_{fi_}"); os.makedirs(pk, exist_ok=True); pks.append(pk); say("pack", fi_, flat, "->", pk)
      for f in sorted(os.listdir(flat)):
          if f == "dataset-metadata.json": continue
          src_, _, rest = f.partition("__"); p_ = os.path.join(flat, f)
          if not rest: os.symlink(p_, os.path.join(pk, f)) if not os.path.exists(os.path.join(pk, f)) else None; continue
          os.makedirs(os.path.join(pk, src_), exist_ok=True)
          if os.path.isdir(p_) and os.environ.get("NO_COPY") == "1":    # link each video folder (lists ~26k names, not 408k files; kts3-a-s1 lost 56 min)
              os.makedirs(os.path.join(pk, src_, "frames"), exist_ok=True)
              for v in os.listdir(os.path.join(p_, "frames")):
                  l_ = os.path.join(pk, src_, "frames", v)
                  if not os.path.exists(l_): os.symlink(os.path.join(p_, "frames", v), l_)
          elif os.path.isdir(p_):                                        # <src>__frames_NNN/frames/<video>/<n>.jpg -> local copy
              for v in os.listdir(os.path.join(p_, "frames")):
                  d_ = os.path.join(pk, src_, "frames", v); os.makedirs(d_, exist_ok=True)
                  jobs += [(os.path.join(p_, "frames", v, j), os.path.join(d_, j)) for j in os.listdir(os.path.join(p_, "frames", v))]
          elif not os.path.exists(os.path.join(pk, src_, rest)): os.symlink(p_, os.path.join(pk, src_, rest))
    t_ = time.time()
    with ThreadPoolExecutor(128) as ex_: list(ex_.map(lambda a: shutil.copyfile(*a), jobs))
    say("copied", len(jobs), "frames to local disk in", round(time.time() - t_), "s")
    env["PACK_DIR"] = ",".join(pks)
env.update(OUT=env.get("OUT") or env.get("KG_OUT", "/kaggle/working/out"), TAG=env.get("TAG", "kt"), ATTN=env.get("ATTN", "sdpa"), SOURCES="", PYTHONUNBUFFERED="1")
env.setdefault("WORKERS", str(max(8, min(48, os.cpu_count() or 16))))
for k in ("QWEN_DIR", "PROC_DIR", "LORA", "MARKS", "PACK_DIR", "SHARD", "WORKERS"): say(k, env.get(k))
SCRIPT = env.get("KT_SCRIPT", "kt_dump.py"); sys.stdout.flush(); os.execve(sys.executable, [sys.executable, "-u", SCRIPT if os.path.isabs(SCRIPT) else f"{HERE}/{SCRIPT}"], env)   # ablations: the trainer replaces this process, so a stop signal reaches it (was: subprocess.call + kgo's job_done.json)
