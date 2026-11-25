"""
STEP 2b (collect): READ-ONLY. Looks at one run of abioduneesuola/robust (by version number, default 11) and, if it has finished, checks its log
against everything the smoke test must show. Starts nothing, saves nothing, changes nothing.

Use it when a smoke-test run was left waiting in Kaggle's queue: run this later to see what happened.
  - run still QUEUED / RUNNING  -> says so, no failure (nothing is wrong, it is just not finished)
  - run COMPLETE / ERROR        -> downloads the log and checks every stage
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil

OUT = os.path.abspath("step2b_collect_out")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/output")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
# Which saved version's run to look at. Kaggle's "latest" answer follows the newest SAVED version (even a quick save that never runs),
# so a run is always looked up by its own version number. Default 11 = the smoke-test run that was left in the queue.
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 11
RUN_REF = f"{REF}/{VERSION}"
ACTIVE = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("step2b_collect_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        finish()

    r = api.kernels_status(RUN_REF)
    st = str(getattr(r, "status", r)).split(".")[-1].upper()
    msg = getattr(r, "failure_message", None) or None
    record(f"status of the run of version {VERSION}", "INFO", {"status": st, "failure_message": msg})
    if st in ACTIVE:
        record("run not finished yet", "INFO", f"status is {st}: nothing to collect yet. Run this check again later.")
        finish()
    record("run finished", "PASS" if st in TERMINAL else "FAIL", st)
    record("run status is COMPLETE", "PASS" if st == "COMPLETE" else "FAIL", {"status": st, "failure_message": msg})

    time.sleep(2)
    api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
    logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
    text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
    open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
    record("log downloaded", "PASS" if text else "FAIL", f"{len(text)} characters (saved as log.txt in the evidence download)")
    if text:
        print("----- last 25 lines of the log -----\n" + "\n".join(text.splitlines()[-25:]) + "\n------------------------------------")
        reached = bool(re.search(r"=== Shard \d+/65 \(SMOKE TEST\) ===", text))
        record("this log is from a smoke-test run", "PASS" if reached else "FAIL",
               "smoke-test header found" if reached else "no '=== Shard N/65 (SMOKE TEST) ===' header: either the run stopped before the script started, or it is not the smoke test")
        if "KAGGLE_KEY is not set" in text:
            record("KAGGLE_KEY available inside the Kaggle run", "FAIL", "the script says KAGGLE_KEY is not set")
        elif reached:
            record("KAGGLE_KEY available inside the Kaggle run", "PASS", "the script got past its key lookup")
        else:
            record("KAGGLE_KEY available inside the Kaggle run", "INFO", "NOT TESTED: the training script did not start")
        wanted = [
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
        tb = "Traceback (most recent call last)" in text
        record("no Traceback in the log", "FAIL" if tb else "PASS", "found" if tb else "none")
        if tb:
            print("----- last Traceback -----\n" + text[text.rfind("Traceback (most recent call last)"):][-2500:] + "\n--------------------------")
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finish()
