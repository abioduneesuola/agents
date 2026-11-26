"""
STEP 2e: ENVIRONMENT PROBE on the GPU. Finds out which environment image gives a working CUDA torch when the run is started through the API.
Why: the run of version 22 had torch 2.11.0+cpu (a CPU-only build), because the notebook is pinned to the image
  gcr.io/kaggle-images/python@sha256:81b1e7c4...   (an image without CUDA torch).

What it does:
  1. Safety: no run is queued/running for the notebook.
  2. Pulls the saved notebook (the ORIGINAL) and keeps an untouched copy.
  3. Makes a TEST copy: the notebook is replaced by ONE small cell that only prints python / torch / CUDA / GPU facts (it installs nothing,
     loads no model). Settings of the test copy: GPU kept as is, docker image: pinning type "latest" and no pinned image.
  4. Saves the test copy and RUNS it (like "Save & Run All"), waits (a GPU run can wait in the queue), downloads the log.
  5. Checks the printed facts: torch built with CUDA, CUDA available, at least one GPU.
  6. Pulls the settings Kaggle stored for the test run (to see which image "latest" resolved to).
  7. Puts the ORIGINAL notebook and ALL its settings back (no run, image pinning type "original") and verifies it is identical.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, signal

OUT = os.path.abspath("step2e_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("original", "edited", "restore", "restored", "after_run", "output"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
COMPARE_KEYS = ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu", "enable_internet",
                "dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "machine_shape")
POLL_SECONDS = 30
QUEUE_MAX_MINUTES = 30
RUN_MAX_MINUTES = 60
HEARTBEAT_MINUTES = 5
SESSION_TIMEOUT_SECONDS = 20 * 60
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
ACTIVE = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}

DIAG_CELL = '''import sys, subprocess
print("DIAG python:", sys.version.split()[0])
try:
    import torch
    print("DIAG torch:", torch.__version__)
    print("DIAG torch built for cuda:", torch.version.cuda)
    print("DIAG cuda available:", torch.cuda.is_available())
    print("DIAG gpu count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("DIAG gpu 0:", torch.cuda.get_device_name(0))
except Exception as e:
    print("DIAG torch error:", type(e).__name__, str(e)[:200])
try:
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
    print("DIAG nvidia-smi -L:", (r.stdout or r.stderr).strip()[:300])
except Exception as e:
    print("DIAG nvidia-smi error:", type(e).__name__, str(e)[:200])
print("DIAG done")
'''

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("step2e_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

key = os.environ.get("KAGGLE_KEY", "")
record("secret KAGGLE_KEY present", "PASS" if key else "FAIL", f"length {len(key)}" if key else "missing")
if not key:
    finish()
os.environ["KAGGLE_API_TOKEN"] = key
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER

class Stop(Exception):
    pass

INTERRUPTED = False
def _on_sigterm(signum, frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, _on_sigterm)

def pause(s=2.0):
    time.sleep(0 if INTERRUPTED else s)

RUN_REF = REF
def status_of(api):
    try:
        pause(1.0)
        r = api.kernels_status(RUN_REF)
        return str(getattr(r, "status", r)).split(".")[-1].upper(), getattr(r, "failure_message", None) or None, None
    except Exception as e:
        return None, None, f"{type(e).__name__}: {str(e)[:200]}"

def log_text(raw):
    if not raw:
        return ""
    try:
        j = json.loads(raw)
        if isinstance(j, list):
            return "".join(e.get("data", "") if isinstance(e, dict) else str(e) for e in j)
    except Exception:
        pass
    return raw

def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def pulled(api, folder):
    pause(); api.kernels_pull(REF, path=folder, metadata=True)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    return meta, json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))

pushed_edited = False
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        raise Stop()

    st, msg, e = status_of(api)
    record("no run already active (latest saved version)", "FAIL" if st in ACTIVE else "PASS", {"status": st, "note": e})
    if st in ACTIVE:
        raise Stop()

    meta, nb = pulled(api, f"{OUT}/original")
    record("original pulled", "PASS", {k: meta.get(k) for k in ("id", "enable_gpu", "machine_shape", "docker_image", "dataset_sources")})
    record("GPU is on in the saved notebook", "PASS" if meta.get("enable_gpu") else "FAIL", {"enable_gpu": meta.get("enable_gpu"), "machine_shape": meta.get("machine_shape")})
    if not meta.get("enable_gpu") or not meta.get("docker_image"):
        record("original has a pinned docker image", "FAIL" if not meta.get("docker_image") else "PASS", meta.get("docker_image"))
        raise Stop()

    # restore copy: the original notebook + original settings, image pinning type "original"
    for f in os.listdir(f"{OUT}/original"):
        shutil.copy(f"{OUT}/original/{f}", f"{OUT}/restore/{f}")
    meta_restore = dict(meta)
    meta_restore["docker_image_pinning_type"] = "original"
    json.dump(meta_restore, open(f"{OUT}/restore/kernel-metadata.json", "w"))

    # test copy
    meta_edit = {k: v for k, v in meta.items() if k != "docker_image"}
    meta_edit["docker_image_pinning_type"] = "latest"
    for f in os.listdir(f"{OUT}/original"):
        shutil.copy(f"{OUT}/original/{f}", f"{OUT}/edited/{f}")
    nb_edit = {k: v for k, v in nb.items() if k != "cells"}
    nb_edit["cells"] = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": DIAG_CELL}]
    json.dump(nb_edit, open(f"{OUT}/edited/{meta['code_file']}", "w", encoding="utf-8"))
    json.dump(meta_edit, open(f"{OUT}/edited/kernel-metadata.json", "w"))
    record("test copy settings", "INFO", {"docker_image": [meta.get("docker_image"), None], "docker_image_pinning_type": [None, "latest"],
                                          "GPU": "unchanged", "notebook": "replaced by one diagnostic cell (restored afterwards)"})

    t_start = time.time()
    pause()
    pushed_edited = True
    resp = api.kernels_push(f"{OUT}/edited", timeout=str(SESSION_TIMEOUT_SECONDS), no_run=False)
    info = {"version_number": getattr(resp, "version_number", None), "error": getattr(resp, "error", None),
            "invalid_dataset_sources": list(getattr(resp, "invalid_dataset_sources", []) or [])}
    record("push + run started", "PASS" if not info["error"] and not info["invalid_dataset_sources"] else "FAIL", info)
    if info["error"] or info["invalid_dataset_sources"]:
        raise Stop()
    RUN_REF = f"{REF}/{info['version_number']}"
    record("following the run by its own version", "INFO", RUN_REF)

    last, final, final_msg, seen, queue_gave_up = None, None, None, [], False
    deadline = t_start + RUN_MAX_MINUTES * 60
    next_beat = t_start + HEARTBEAT_MINUTES * 60
    while time.time() < deadline:
        st, msg, e = status_of(api)
        now = time.time()
        if st is None:
            if now - t_start > 5 * 60:
                record("status check", "FAIL", e)
                break
        elif st != last:
            print(f"    [{(now - t_start) / 60:5.1f} min] status: {st}" + (f" ({msg})" if msg else ""), flush=True)
            last = st
            seen.append((round((now - t_start) / 60, 1), st))
        if st in TERMINAL:
            final, final_msg = st, msg
            break
        if st == "QUEUED" and now - t_start > QUEUE_MAX_MINUTES * 60:
            queue_gave_up = True
            break
        if now >= next_beat:
            print(f"    [{(now - t_start) / 60:5.1f} min] still {st}", flush=True)
            next_beat = now + HEARTBEAT_MINUTES * 60
        time.sleep(POLL_SECONDS)
    minutes = round((time.time() - t_start) / 60, 1)
    record("status timeline (minutes, status)", "INFO", seen)
    if queue_gave_up:
        record("Kaggle gave us a GPU", "FAIL", f"still QUEUED after {QUEUE_MAX_MINUTES} min (cancel it on the Kaggle website: View Active Events -> stop)")
    record("run finished", "PASS" if final else "FAIL", f"{final} after {minutes} min" if final else f"no final status (last: {last})")
    record("run status is COMPLETE", "PASS" if final == "COMPLETE" else "FAIL", {"status": final, "failure_message": final_msg})

    # which image did Kaggle store for the test run?
    try:
        meta_after, _ = pulled(api, f"{OUT}/after_run")
        record("settings Kaggle stored for the test run (image 'latest' resolved to)", "INFO",
               {k: meta_after.get(k) for k in ("docker_image", "enable_gpu", "machine_shape")})
    except Exception as ex:
        record("settings Kaggle stored for the test run", "INFO", f"could not read: {type(ex).__name__}: {str(ex)[:200]}")

    text = ""
    try:
        pause(); api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
        logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
        text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
        open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
        record("log downloaded", "PASS" if text else "FAIL", f"{len(text)} characters (saved as log.txt in the evidence download)")
    except Exception as ex:
        record("log downloaded", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    if text:
        diag = [l.strip() for l in text.splitlines() if l.strip().startswith("DIAG ")]
        print("----- DIAG lines of the log -----\n" + "\n".join(diag) + "\n---------------------------------")
        record("diagnostic cell ran to the end", "PASS" if any(l == "DIAG done" for l in diag) else "FAIL", "found 'DIAG done'" if any(l == "DIAG done" for l in diag) else "not found")
        def val(prefix):
            for l in diag:
                if l.startswith(prefix):
                    return l[len(prefix):].strip()
            return None
        tv, cv, av, gc = val("DIAG torch:"), val("DIAG torch built for cuda:"), val("DIAG cuda available:"), val("DIAG gpu count:")
        record("torch version", "INFO", tv or "not printed")
        record("torch is a CUDA build", "PASS" if cv not in (None, "None") and tv and "+cpu" not in tv else "FAIL", f"torch {tv}, built for cuda {cv}")
        record("CUDA is available", "PASS" if av == "True" else "FAIL", av or "not printed")
        record("at least one GPU", "PASS" if gc and gc.isdigit() and int(gc) >= 1 else "FAIL", f"gpu count {gc}")
        record("python version", "INFO", val("DIAG python:") or "not printed")
except Stop:
    pass
except SystemExit:
    raise
except BaseException as ex:
    INTERRUPTED = isinstance(ex, KeyboardInterrupt)
    record("interrupted" if INTERRUPTED else "unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    try:
        if pushed_edited:
            pause(); api.kernels_push(f"{OUT}/restore", no_run=True)
            time.sleep(0 if INTERRUPTED else 10)
            meta2, nb2 = pulled(api, f"{OUT}/restored")
            a = [src(c) for c in nb["cells"] if c.get("cell_type") == "code"]
            b = [src(c) for c in nb2["cells"] if c.get("cell_type") == "code"]
            diffs = [k for k in COMPARE_KEYS if meta.get(k) != meta2.get(k)]
            ok = a == b and not diffs
            record("original notebook and settings restored and identical", "PASS" if ok else "FAIL",
                   "identical cells and settings (including the pinned image)" if ok else {"cells_equal": a == b, "settings_that_differ": {k: [meta.get(k), meta2.get(k)] for k in diffs}})
    except BaseException as ex:
        record("original notebook and settings restored and identical", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    finish()
