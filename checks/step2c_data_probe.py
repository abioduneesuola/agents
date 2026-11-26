"""
STEP 2c: DATA PROBE through the API. A short run on a CPU (no GPU, so it does not wait in the GPU queue) that tests, on Kaggle itself,
everything the real shard run needs BEFORE the model is loaded:
  - the datasets attached as inputs are mounted and found by the script,
  - the script runs with NO Kaggle key (the situation of an API-started run),
  - manifests, clip counts and the previous shard's saved state are read and checked,
  - there is enough disk space in /tmp/work for the downloads.
It loads no model, trains nothing and pushes nothing.

What it does:
  1. Safety: no run is queued/running for the notebook, and every dataset that must be attached really exists.
  2. Pulls the saved notebook (the ORIGINAL) and keeps an untouched copy.
  3. Makes these edits, verifies that nothing else changed, and prints them:
       script cell:  SHARD_NUMBER = <target>   and   STOP_AFTER_DATA = True
       settings:     GPU off (CPU run), datasets attached = exactly the inputs the target shard needs
  4. Saves the edited notebook and RUNS it, waits (a CPU run should start within minutes), downloads the log.
  5. Checks the log line by line.
  6. Puts the ORIGINAL notebook and its settings back (no run) and verifies it is identical.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, difflib, signal

TARGET_SHARD = 2
EXPECTED = {2: {"train_clips": 11883, "steps": 743, "offset": 750, "val_clips": 1410}}     # seen in the interactive run of shard 2
OUT = os.path.abspath("step2c_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("original", "edited", "restored", "output"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
BASE_DATASET = f"{KAGGLE_USER}/canary-nigerian-base"
MANIFEST_DATASET = f"{KAGGLE_USER}/yo-manifest-step05"
VAL_DATASET = f"{KAGGLE_USER}/yo-val"
INIT_ADAPTER = f"{KAGGLE_USER}/canary-yo-epoch-25"
COMPARE_KEYS = ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu", "enable_internet",
                "dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "machine_shape")
POLL_SECONDS = 20
QUEUE_MAX_MINUTES = 15
RUN_MAX_MINUTES = 40
HEARTBEAT_MINUTES = 3
SESSION_TIMEOUT_SECONDS = 40 * 60
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
ACTIVE = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("step2c_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

class Stop(Exception):
    pass

INTERRUPTED = False
def _on_sigterm(signum, frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, _on_sigterm)

def pause(s=2.0):
    time.sleep(0 if INTERRUPTED else s)

key = os.environ.get("KAGGLE_KEY", "")
record("secret KAGGLE_KEY present", "PASS" if key else "FAIL", f"length {len(key)}" if key else "missing")
if not key:
    finish()
os.environ["KAGGLE_API_TOKEN"] = key
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER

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

def script_cells(nb):
    return [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and re.search(r"^SHARD_NUMBER = \d+", src(c), re.M)]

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

    # inputs the target shard needs
    prev = INIT_ADAPTER if TARGET_SHARD == 1 else f"{KAGGLE_USER}/canary-yo-shard-{TARGET_SHARD - 1:02d}"
    inputs = [BASE_DATASET, MANIFEST_DATASET, VAL_DATASET, f"{KAGGLE_USER}/yo-audio-shard-{TARGET_SHARD:02d}", prev]
    record("datasets to attach for this shard", "INFO", inputs)
    missing = []
    for ref in inputs:
        try:
            pause(1.5); r = api.dataset_list_files(ref)
            ok = r is not None and not getattr(r, "error_message", None) and bool(r.files)
        except Exception as ex:
            ok = False
            record(f"dataset {ref}", "FAIL", f"{type(ex).__name__}: {str(ex)[:200]}")
        if ok:
            record(f"dataset {ref} exists", "PASS", "listed")
        else:
            missing.append(ref)
    if missing:
        record("all inputs exist", "FAIL", missing)
        raise Stop()

    # original + edits
    meta, nb = pulled(api, f"{OUT}/original")
    record("original pulled", "PASS", {k: meta.get(k) for k in ("id", "enable_gpu", "machine_shape", "dataset_sources")})
    idx = script_cells(nb)
    record("exactly one cell holds the training script", "PASS" if len(idx) == 1 else "FAIL", f"cells {[i + 1 for i in idx]}")
    if len(idx) != 1:
        raise Stop()
    i = idx[0]
    original_src = src(nb["cells"][i])
    new_src = original_src
    for pat, repl, label in ((r"^SHARD_NUMBER = \d+[ \t]*(?:#.*)?$", f"SHARD_NUMBER = {TARGET_SHARD}", "SHARD_NUMBER"),
                             (r"^STOP_AFTER_DATA = False[ \t]*(?:#.*)?$", "STOP_AFTER_DATA = True", "STOP_AFTER_DATA")):
        found = re.findall(pat, new_src, re.M)
        record(f"edit target found exactly once: {label}", "PASS" if len(found) == 1 else "FAIL", f"{len(found)} match(es)")
        if len(found) != 1:
            raise Stop()
        new_src = re.sub(pat, repl, new_src, count=1, flags=re.M)
    diff = [l for l in difflib.unified_diff(original_src.splitlines(), new_src.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    record("changed script lines (ALL that differ)", "PASS" if 2 <= len(diff) <= 4 else "FAIL", diff)
    if not 2 <= len(diff) <= 4:
        raise Stop()

    meta_edit = dict(meta)
    meta_edit["enable_gpu"] = False
    meta_edit["machine_shape"] = None
    meta_edit["dataset_sources"] = inputs
    record("changed settings", "INFO", {"enable_gpu": [meta.get("enable_gpu"), False], "machine_shape": [meta.get("machine_shape"), None],
                                       "dataset_sources": {"before": meta.get("dataset_sources"), "after": inputs}})
    nb_edit = json.loads(json.dumps(nb))
    nb_edit["cells"][i]["source"] = new_src
    for f in os.listdir(f"{OUT}/original"):
        shutil.copy(f"{OUT}/original/{f}", f"{OUT}/edited/{f}")
    json.dump(nb_edit, open(f"{OUT}/edited/{meta['code_file']}", "w", encoding="utf-8"))
    json.dump(meta_edit, open(f"{OUT}/edited/kernel-metadata.json", "w"))

    # push + run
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

    # wait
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
        record("Kaggle started the CPU run", "FAIL", f"still QUEUED after {QUEUE_MAX_MINUTES} min (cancel it on the Kaggle website: View Active Events)")
    record("run finished", "PASS" if final else "FAIL", f"{final} after {minutes} min" if final else f"no final status (last: {last})")
    record("run status is COMPLETE", "PASS" if final == "COMPLETE" else "FAIL", {"status": final, "failure_message": final_msg})

    # log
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
        print("----- last 30 lines of the log -----\n" + "\n".join(text.splitlines()[-30:]) + "\n------------------------------------")
        N = TARGET_SHARD
        exp = EXPECTED.get(N)
        m = re.search(r"NO KAGGLE KEY", text)
        record("the run had NO Kaggle key (as expected)", "PASS" if m else "FAIL", "found the no-key message" if m else "not found: the key WAS available, which changes the plan")
        m = re.search(r"attached inputs: (\[.*\])", text)
        record("what Kaggle mounted under /kaggle/input (for information; the real test is 'script found input' below)", "INFO", m.group(1)[:500] if m else "no 'attached inputs' line")
        record("script header", "PASS" if re.search(rf"=== Shard {N}/65\s+===", text) else "FAIL", "found" if re.search(rf"=== Shard {N}/65\s+===", text) else "not found")
        for ref in (MANIFEST_DATASET, f"{KAGGLE_USER}/yo-audio-shard-{N:02d}", VAL_DATASET, prev):
            slug = ref.split("/")[-1]
            mm = re.search(rf"{re.escape(slug)}: using the attached Kaggle input (\S+)", text)
            record(f"script found input: {slug}", "PASS" if mm else "FAIL", mm.group(1) if mm else "not found")
        mm = re.search(r"Train clips: (\d+) \| validation clips: (\d+) \| steps this run: (\d+) \| global step offset: (\d+)/(\d+)", text)
        if mm:
            got = {"train_clips": int(mm.group(1)), "val_clips": int(mm.group(2)), "steps": int(mm.group(3)), "offset": int(mm.group(4)), "total_steps": int(mm.group(5))}
            record("clip counts line", "INFO", got)
            if exp:
                for k, v in exp.items():
                    record(f"expected {k}", "PASS" if got[k] == v else "FAIL", f"got {got[k]}, expected {v}")
        else:
            record("clip counts line", "FAIL", "not found")
        record("resumed from the previous shard", "PASS" if re.search(r"resuming from: previous shard", text) else "FAIL", "found" if re.search(r"resuming from: previous shard", text) else "not found")
        for mm in re.finditer(r"disk (\S+): (\d+) GB free of (\d+) GB", text):
            free = int(mm.group(2))
            if mm.group(1) == "/tmp/work":
                record("disk /tmp/work (downloads go here)", "PASS" if free >= 30 else "FAIL", f"{free} GB free of {mm.group(3)} GB (need at least 30 GB free)")
            else:
                record(f"disk {mm.group(1)} (only the saved results go here)", "INFO", f"{free} GB free of {mm.group(3)} GB")
        record("data checks finished", "PASS" if re.search(r"DATA CHECKS DONE", text) else "FAIL", "found" if re.search(r"DATA CHECKS DONE", text) else "not found")
        tb = "Traceback (most recent call last)" in text
        record("no Traceback in the log", "FAIL" if tb else "PASS", "found" if tb else "none")
        if tb:
            print("----- last Traceback -----\n" + text[text.rfind("Traceback (most recent call last)"):][-2500:] + "\n--------------------------")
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
            pause(); api.kernels_push(f"{OUT}/original", no_run=True)
            time.sleep(0 if INTERRUPTED else 10)
            meta2, nb2 = pulled(api, f"{OUT}/restored")
            a = [src(c) for c in nb["cells"] if c.get("cell_type") == "code"]
            b = [src(c) for c in nb2["cells"] if c.get("cell_type") == "code"]
            diffs = [k for k in COMPARE_KEYS if meta.get(k) != meta2.get(k)]
            ok = a == b and not diffs
            record("original notebook and settings restored and identical", "PASS" if ok else "FAIL",
                   "identical cells and settings" if ok else {"cells_equal": a == b, "settings_that_differ": {k: [meta.get(k), meta2.get(k)] for k in diffs}})
    except BaseException as ex:
        record("original notebook and settings restored and identical", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    finish()
