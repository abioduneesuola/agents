"""
STEP 2b: SMOKE TEST through the API. Starts one short run of the notebook on Kaggle (20 training steps, 120 validation clips).
It trains nothing for real and pushes NO dataset (SMOKE_TEST = True makes the script skip that).

What it does:
  1. Safety checks: the Kaggle key works, and no run of the notebook is already running or queued.
  2. Pulls the saved notebook (the ORIGINAL) and keeps an untouched copy.
  3. Makes exactly two edits to the training cell, verifies that nothing else changed, and prints the changed lines:
        SMOKE_TEST = False  ->  SMOKE_TEST = True
        WORKSPACE = ...     ->  WORKSPACE = "/tmp/work"   (so the downloaded audio is not saved as notebook output:
                                                            Kaggle caps saved output at about 20 GB / a few hundred files)
  4. Saves the edited notebook and RUNS it (Kaggle starts a new session, exactly like "Save & Run All").
  5. Waits for it to finish (status printed whenever it changes), then downloads the log.
  6. Checks the log for every stage we need: the key was available, the base model loaded, the previous shard's encoder, head and
     decoder adapter were restored, validation ran, the save/restore round-trip passed, and there is no Traceback.
  7. Puts the ORIGINAL notebook back (no run) and verifies it is identical to what it was.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, difflib, signal

OUT = os.path.abspath("step2b_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("original", "edited", "restored", "output"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
POLL_SECONDS = 45
MAX_WAIT_MINUTES = 100          # the workflow must allow longer than this (timeout-minutes: 150)
QUEUE_MAX_MINUTES = 20          # if Kaggle still has not given us a GPU after this long, stop waiting (the test run can only be cancelled on the Kaggle website)
HEARTBEAT_MINUTES = 5
NO_STATUS_GRACE_MINUTES = 5     # right after a push, Kaggle may answer "not found" for a short while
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
    json.dump(report, open("step2b_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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
signal.signal(signal.SIGTERM, _on_sigterm)      # a cancelled GitHub run sends SIGINT / SIGTERM: we still want to put the original notebook back

def pause(s=2.0):
    time.sleep(0 if INTERRUPTED else s)

def status_of(api):
    """Returns (STATUS_NAME or None, failure_message or None, error text or None)."""
    try:
        pause(1.0)
        r = api.kernels_status(REF)
        return str(getattr(r, "status", r)).split(".")[-1].upper(), getattr(r, "failure_message", None) or None, None
    except Exception as e:
        return None, None, f"{type(e).__name__}: {str(e)[:200]}"

def log_text(raw):
    """Kaggle may return the log as plain text or as a JSON list of {data: ...} events. Returns plain text."""
    if not raw:
        return ""
    try:
        j = json.loads(raw)
        if isinstance(j, list):
            return "".join(e.get("data", "") if isinstance(e, dict) else str(e) for e in j)
    except Exception:
        pass
    return raw

def cell_index_with_script(nb):
    hits = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and re.search(r"^SHARD_NUMBER = \d+", "".join(c["source"]) if isinstance(c["source"], list) else c["source"], re.M)]
    return hits

def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def pulled(api, folder):
    pause(); api.kernels_pull(REF, path=folder, metadata=True)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    nb = json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))
    return meta, nb

restored_ok = None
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
    record("no run already active", "FAIL" if st in ACTIVE else "PASS", {"status": st, "failure_message": msg, "note": e})
    if st in ACTIVE:
        raise Stop()

    # ── original + edits ─────────────────────────────────────────
    meta, nb = pulled(api, f"{OUT}/original")
    record("original pulled", "PASS", {k: meta.get(k) for k in ("id", "enable_gpu", "enable_internet", "machine_shape", "dataset_sources")})
    idx = cell_index_with_script(nb)
    record("exactly one cell holds the training script", "PASS" if len(idx) == 1 else "FAIL", f"cells {[i + 1 for i in idx]}")
    if len(idx) != 1:
        raise Stop()
    i = idx[0]
    original_src = src(nb["cells"][i])

    edits = [
        (r"^SMOKE_TEST = False[ \t]*(#.*)?$", "SMOKE_TEST = True", "SMOKE_TEST"),
        (r"^WORKSPACE = .*$", 'WORKSPACE = "/tmp/work"; os.makedirs(WORKSPACE, exist_ok=True)', "WORKSPACE"),
    ]
    new_src = original_src
    for pat, repl, label in edits:
        found = re.findall(pat, new_src, re.M)
        record(f"edit target found exactly once: {label}", "PASS" if len(found) == 1 else "FAIL", f"{len(found)} match(es)")
        if len(found) != 1:
            raise Stop()
        new_src = re.sub(pat, repl, new_src, count=1, flags=re.M)
    diff = [l for l in difflib.unified_diff(original_src.splitlines(), new_src.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    record("changed lines (this is ALL that differs)", "PASS" if len(diff) == 4 else "FAIL", diff)
    if len(diff) != 4:
        raise Stop()
    # the WORKSPACE line must not need 'os' before it is imported
    pos_import = new_src.find("import os")
    pos_ws = new_src.find('WORKSPACE = "/tmp/work"')
    record("'import os' comes before the WORKSPACE line", "PASS" if 0 <= pos_import < pos_ws else "FAIL", f"import at {pos_import}, WORKSPACE at {pos_ws}")
    if not (0 <= pos_import < pos_ws):
        raise Stop()

    nb_edit = json.loads(json.dumps(nb))
    nb_edit["cells"][i]["source"] = new_src
    for f in os.listdir(f"{OUT}/original"):
        shutil.copy(f"{OUT}/original/{f}", f"{OUT}/edited/{f}")
    json.dump(nb_edit, open(f"{OUT}/edited/{meta['code_file']}", "w", encoding="utf-8"))

    # ── push + run ───────────────────────────────────────────────
    t_start = time.time()
    pause()
    pushed_edited = True      # from here on the saved notebook may differ from the original: the finally-block puts it back
    resp = api.kernels_push(f"{OUT}/edited", no_run=False)
    info = {"url": getattr(resp, "url", None), "version_number": getattr(resp, "version_number", None), "error": getattr(resp, "error", None),
            "invalid_dataset_sources": list(getattr(resp, "invalid_dataset_sources", []) or [])}
    record("push + run started", "PASS" if not info["error"] and not info["invalid_dataset_sources"] else "FAIL", info)
    if info["error"] or info["invalid_dataset_sources"]:
        raise Stop()

    # ── wait ─────────────────────────────────────────────────────
    last, final, final_msg, seen = None, None, None, []
    deadline = t_start + MAX_WAIT_MINUTES * 60
    next_beat = t_start + HEARTBEAT_MINUTES * 60
    queue_gave_up = False
    while time.time() < deadline:
        st, msg, e = status_of(api)
        now = time.time()
        if st is None:
            if now - t_start > NO_STATUS_GRACE_MINUTES * 60:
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
        record("Kaggle gave us a GPU", "FAIL", f"still QUEUED after {QUEUE_MAX_MINUTES} min. The queued test run can only be cancelled on the Kaggle website (View Active Events -> stop).")
    record("run finished", "PASS" if final else "FAIL", f"{final} after {minutes} min" if final else f"no final status (last: {last})")
    record("run status is COMPLETE", "PASS" if final == "COMPLETE" else "FAIL", {"status": final, "failure_message": final_msg})

    # ── log ──────────────────────────────────────────────────────
    text = ""
    try:
        pause(); api.kernels_output(REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
        logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
        raw = open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read() if logs else ""
        text = log_text(raw)
        open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
        record("log downloaded", "PASS" if text else "FAIL", f"{len(text)} characters (saved as log.txt in the evidence download)")
    except Exception as ex:
        record("log downloaded", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    if text:
        print("----- last 25 lines of the log -----")
        print("\n".join(text.splitlines()[-25:]))
        print("------------------------------------")
        reached = bool(re.search(r"=== Shard 2/65 \(SMOKE TEST\) ===", text))   # printed only AFTER the script has obtained the key
        if "KAGGLE_KEY is not set" in text:
            record("KAGGLE_KEY available inside the Kaggle run", "FAIL",
                   "the script says KAGGLE_KEY is not set: the secret is not attached to API-started runs")
        elif reached:
            record("KAGGLE_KEY available inside the Kaggle run", "PASS", "the script got past its key lookup (its header was printed)")
        else:
            record("KAGGLE_KEY available inside the Kaggle run", "INFO", "NOT TESTED: the run stopped before the training script started")
        wanted = [
            ("smoke-test header", r"=== Shard 2/65 \(SMOKE TEST\) ==="),
            ("clip counts printed", r"Train clips: \d+ \| validation clips: 120 \| steps this run: 20 "),
            ("previous shard resumed", r"resuming from: previous shard"),
            ("base weights loaded", r"Patched base weights loaded"),
            ("encoder + head restored", r"Restored encoder layers 28-31 and the output head from the previous shard"),
            ("decoder adapter restored", r"Restored the decoder LoRA adapter from"),
            ("validation ran", r"\[validation\] \{"),
            ("save/restore round-trip passed", r"\[smoke test\] save/restore round-trip of encoder layers 28-31 and head: PASS"),
            ("smoke test finished", r"SMOKE TEST DONE\. Nothing was pushed\."),
        ]
        for label, pat in wanted:
            m = re.search(pat, text)
            record(f"log has: {label}", "PASS" if m else "FAIL", m.group(0)[:200] if m else "not found")
        val = re.findall(r"\[validation\] (\{.*\})", text)
        if val:
            record("validation numbers (smoke test: 20 steps, so WER will be poor)", "INFO", val[-1])
        record("no Traceback in the log", "FAIL" if "Traceback (most recent call last)" in text else "PASS",
               "found" if "Traceback (most recent call last)" in text else "none")
        if "Traceback (most recent call last)" in text:
            tb = text[text.rfind("Traceback (most recent call last)"):]
            print("----- last Traceback -----\n" + tb[-2500:] + "\n--------------------------")
except Stop:
    pass
except BaseException as ex:
    INTERRUPTED = isinstance(ex, KeyboardInterrupt)
    record("interrupted" if INTERRUPTED else "unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    # ── put the ORIGINAL back ────────────────────────────────────
    try:
        if pushed_edited:
            pause(); api.kernels_push(f"{OUT}/original", no_run=True)
            time.sleep(0 if INTERRUPTED else 10)
            meta2, nb2 = pulled(api, f"{OUT}/restored")
            a = [src(c) for c in nb["cells"] if c.get("cell_type") == "code"]
            b = [src(c) for c in nb2["cells"] if c.get("cell_type") == "code"]
            restored_ok = (a == b and meta2.get("enable_gpu") == meta.get("enable_gpu") and meta2.get("dataset_sources") == meta.get("dataset_sources"))
            record("original notebook restored and identical", "PASS" if restored_ok else "FAIL",
                   "identical cells, GPU and datasets" if restored_ok else "the saved notebook differs from the original: re-save it from the Kaggle editor")
    except BaseException as ex:
        record("original notebook restored and identical", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    finish()
