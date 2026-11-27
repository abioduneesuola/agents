"""
STEP 2g: VALIDATION FIX TEST (the next step after the debug run 2f).
What 2f showed (run of version 30): even with only 8 validation clips, `trainer.validate(model)` waits forever for the FIRST batch of the validation
data loader (the main thread sits in torch's DataLoader `_data_queue.get`). Training, which uses the same kind of loader, works.

This run tests one change: the validation loader gets num_workers = 0 (no worker processes: the data is read in the main process).
  - if validation now works: that is the fix;
  - if it still hangs: the stack dump (printed every 4 minutes) now shows the exact line that is stuck, because everything runs in the main thread.

Like 2f, the training script gets these edits (all printed, nothing else changes):
        SMOKE_TEST = True
        SMOKE_STEPS, SMOKE_VAL_CLIPS = 4, 8
        before `trainer.validate(model)`: the validation loader is rebuilt with num_workers = 0, and a watcher thread prints the main thread's stack
        every 4 minutes while validation runs.
The notebook is put back (original script, datasets, pinned image) as soon as the run is RUNNING; the script checks that saving did NOT cancel the run.
The Kaggle session is limited to 45 minutes. Nothing is pushed anywhere. Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, difflib, signal

TARGET_SHARD = 2
EXPECTED = {2: {"train_clips": 11883, "steps": 4, "offset": 750, "val_clips": 8}}     # train clips and offset as seen in the interactive run of shard 2; this debug run uses 4 steps and 8 validation clips
EXPECTED_STATE = {2: {"last_shard": 2, "global_step": 754}}                               # 750 + 4 steps
OUT = os.path.abspath("step2g_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("original", "edited", "restore", "restored", "output"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
BASE_DATASET = f"{KAGGLE_USER}/canary-nigerian-base"
MANIFEST_DATASET = f"{KAGGLE_USER}/yo-manifest-step05"
VAL_DATASET = f"{KAGGLE_USER}/yo-val"
INIT_ADAPTER = f"{KAGGLE_USER}/canary-yo-epoch-25"
COMPARE_KEYS = ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu", "enable_internet",
                "dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "machine_shape")
POLL_SECONDS = 30
QUEUE_MAX_MINUTES = 30          # if Kaggle still has not given us a GPU after this long, stop waiting (a queued run can only be cancelled on the Kaggle website)
RUN_MAX_MINUTES = 80            # queue + run; the workflow allows 150
HEARTBEAT_MINUTES = 5
SESSION_TIMEOUT_SECONDS = 45 * 60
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
    json.dump(report, open("step2g_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

WATCHER = (
    "    import threading as _th, traceback as _tb, sys as _sys, time as _t\n"
    "    _stop = _th.Event()\n"
    "    def _watch():\n"
    "        while not _stop.wait(240):\n"
    "            fr = _sys._current_frames().get(_th.main_thread().ident)\n"
    "            print('DEBUG STACK (main thread, every 4 min while validating):\\n' + ''.join(_tb.format_stack(fr)[-14:]) + 'DEBUG threads: ' + str([t.name for t in _th.enumerate()]), flush=True)\n"
    "    _th.Thread(target=_watch, daemon=True).start()\n"
    "    with open_dict(model.cfg):\n"
    "        model.cfg.validation_ds.num_workers = 0\n"
    "    model.setup_validation_data(model.cfg.validation_ds)\n"
    "    print('DEBUG validation loader rebuilt with num_workers =', model.cfg.validation_ds.num_workers, flush=True)\n"
    "    print('DEBUG validate starting', flush=True)\n"
    "    trainer.validate(model)\n"
    "    _stop.set()\n"
    "    print('DEBUG validate finished', flush=True)"
)

pushed_edited = False
restored_early = False
restore_count = 0
def verify_original(tag):
    """Pulls the saved notebook and checks that cells and ALL settings equal the ORIGINAL. Returns True/False."""
    global restore_count
    restore_count += 1
    folder = f"{OUT}/restored_{restore_count}"
    os.makedirs(folder, exist_ok=True)
    meta2, nb2 = pulled(api, folder)
    a = [src(c) for c in nb["cells"] if c.get("cell_type") == "code"]
    b = [src(c) for c in nb2["cells"] if c.get("cell_type") == "code"]
    diffs = [k for k in COMPARE_KEYS if meta.get(k) != meta2.get(k)]
    ok = a == b and not diffs
    record(f"original notebook and settings restored and identical ({tag})", "PASS" if ok else "FAIL",
           "identical cells and settings (including the pinned image)" if ok else {"cells_equal": a == b, "settings_that_differ": {k: [meta.get(k), meta2.get(k)] for k in diffs}})
    return ok

def restore_original(tag):
    pause(); api.kernels_push(f"{OUT}/restore", no_run=True)
    time.sleep(0 if INTERRUPTED else 10)
    return verify_original(tag)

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
                             (r"^SMOKE_TEST = False[ \t]*(?:#.*)?$", "SMOKE_TEST = True", "SMOKE_TEST"),
                             (r"^SMOKE_STEPS, SMOKE_VAL_CLIPS = 20, 120[ \t]*(?:#.*)?$", "SMOKE_STEPS, SMOKE_VAL_CLIPS = 4, 8", "SMOKE_STEPS, SMOKE_VAL_CLIPS"),
                             (r"^    trainer\.validate\(model\)[ \t]*$", None, "trainer.validate(model)")):
        found = re.findall(pat, new_src, re.M)
        record(f"edit target found exactly once: {label}", "PASS" if len(found) == 1 else "FAIL", f"{len(found)} match(es)")
        if len(found) != 1:
            raise Stop()
        new_src = re.sub(pat, (lambda m: WATCHER) if repl is None else repl, new_src, count=1, flags=re.M)
    diff = [l for l in difflib.unified_diff(original_src.splitlines(), new_src.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    removed = [l for l in diff if l.startswith("-")]
    added = [l for l in diff if l.startswith("+")]
    want_added = 2 + (len(WATCHER.split("\n")) - 1)       # SMOKE_TEST line + SMOKE_STEPS line + the watcher block (the validate line itself stays)
    ok_diff = (len(removed) == 2 and len(added) == want_added
               and removed[0] == "-SMOKE_TEST = False" and removed[1].startswith("-SMOKE_STEPS, SMOKE_VAL_CLIPS = 20, 120"))
    record("changed script lines (ALL that differ: 2 lines replaced, the watcher block added around trainer.validate)", "PASS" if ok_diff else "FAIL",
           {"removed": removed, "added_count": len(added), "expected_added_count": want_added, "added": added})
    if not ok_diff:
        raise Stop()

    record("GPU is on in the saved notebook", "PASS" if meta.get("enable_gpu") else "FAIL", {"enable_gpu": meta.get("enable_gpu"), "machine_shape": meta.get("machine_shape")})
    if not meta.get("enable_gpu"):
        raise Stop()
    if not meta.get("docker_image"):
        record("original has a pinned docker image", "FAIL", "none found: the restore at the end would not be exact")
        raise Stop()
    # restore copy: the original notebook + ALL original settings, image pinning type "original"
    for f in os.listdir(f"{OUT}/original"):
        shutil.copy(f"{OUT}/original/{f}", f"{OUT}/restore/{f}")
    meta_restore = dict(meta)
    meta_restore["docker_image_pinning_type"] = "original"
    json.dump(meta_restore, open(f"{OUT}/restore/kernel-metadata.json", "w"))
    meta_edit = {k: v for k, v in meta.items() if k != "docker_image"}
    meta_edit["dataset_sources"] = inputs
    meta_edit["docker_image_pinning_type"] = "latest"
    record("changed settings", "INFO", {"dataset_sources": {"before": meta.get("dataset_sources"), "after": inputs},
                                       "docker_image": [meta.get("docker_image"), None], "docker_image_pinning_type": [None, "latest"], "GPU": "unchanged"})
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
        if st == "RUNNING" and not restored_early:
            restored_early = True
            record("run is RUNNING: putting the original notebook back now", "INFO", f"{(now - t_start) / 60:.1f} min after the start")
            restore_original("while the run is RUNNING")
            st2, msg2, e2 = status_of(api)
            ok2 = st2 in ("RUNNING", "COMPLETE")
            record("the running version was NOT cancelled by saving the original", "PASS" if ok2 else "FAIL", {"status after the restore": st2, "failure_message": msg2, "note": e2})
            if not ok2:
                final, final_msg = st2, msg2
                break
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
            record(f"disk {mm.group(1)}", "INFO", f"{mm.group(2)} GB free of {mm.group(3)} GB")
        wanted = [
            ("smoke-test header", rf"=== Shard {N}/65 \(SMOKE TEST\) ==="),
            ("base weights loaded", r"Patched base weights loaded"),
            ("encoder + head restored", r"Restored encoder layers 28-31 and the output head from the previous shard"),
            ("decoder adapter restored", r"Restored the decoder LoRA adapter from"),
            ("validation loader rebuilt with num_workers = 0", r"DEBUG validation loader rebuilt with num_workers = 0"),
            ("validate started", r"DEBUG validate starting"),
            ("validate finished", r"DEBUG validate finished"),
            ("validation ran", r"\[validation\] \{"),
            ("save/restore round-trip passed", r"\[smoke test\] save/restore round-trip of encoder layers 28-31 and head: PASS"),
            ("smoke test finished", r"SMOKE TEST DONE\. Nothing was pushed\."),
        ]
        for label, pat in wanted:
            m = re.search(pat, text)
            record(f"log has: {label}", "PASS" if m else "FAIL", m.group(0)[:200] if m else "not found")
        val = re.findall(r"\[validation\] (\{.*\})", text)
        if val:
            record("validation numbers (fix test: 4 steps, so WER will be poor)", "INFO", val[-1])
        dbg = [n for n, l in enumerate(text.splitlines(), 1) if l.startswith("DEBUG ")]
        record("DEBUG lines in the log (line numbers)", "INFO", dbg[:40] if dbg else "none")
        if dbg:
            lines_all = text.splitlines()
            print("----- DEBUG output (first stack dump and the validate start/finish lines) -----")
            shown = 0
            for n in dbg:
                if lines_all[n - 1].startswith("DEBUG STACK") and shown >= 1:
                    continue
                end = n + 32 if lines_all[n - 1].startswith("DEBUG STACK") else n
                shown += 1 if lines_all[n - 1].startswith("DEBUG STACK") else 0
                print("\n".join(l[:200] for l in lines_all[n - 1:end]))
            print("-----------------------------------------------------------------------------")
        stamps = re.findall(r"\[NeMo [IWE] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", text)
        record("first / last NeMo timestamp", "INFO", {"first": stamps[0] if stamps else None, "last": stamps[-1] if stamps else None})
        tb = "Traceback (most recent call last)" in text
        record("no Traceback in the log", "FAIL" if tb else "PASS", "found" if tb else "none")
        if tb:
            print("----- last Traceback -----\n" + text[text.rfind("Traceback (most recent call last)"):][-2500:] + "\n--------------------------")
    # saved results: state.json from the run output
    if final == "COMPLETE":
        try:
            shutil.rmtree(f"{OUT}/results", ignore_errors=True); os.makedirs(f"{OUT}/results")
            pause(); api.kernels_output(RUN_REF, path=f"{OUT}/results", file_pattern=r"state\.json$", force=True, quiet=True)
            found = [os.path.join(dp, f) for dp, _, fs in os.walk(f"{OUT}/results") for f in fs if f == "state.json"]
            record("state.json saved as run output", "PASS" if found else "FAIL", found[0].replace(OUT, "") if found else "not found in the run output")
            if found:
                st_json = json.load(open(found[0]))
                want = EXPECTED_STATE.get(TARGET_SHARD, {})
                for k, v in want.items():
                    record(f"state.json {k}", "PASS" if st_json.get(k) == v else "FAIL", f"got {st_json.get(k)}, expected {v}")
                hist = st_json.get("history", [])
                record("state.json history (last entry)", "INFO", hist[-1] if hist else "empty")
        except Exception as ex:
            record("state.json saved as run output", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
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
            if not restored_early:
                restore_original("end")
            else:
                verify_original("end: still the original")
    except BaseException as ex:
        record("original notebook and settings restored and identical", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    finish()
