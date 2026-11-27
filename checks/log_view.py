"""
LOG VIEW: READ-ONLY. Downloads the log of one run of abioduneesuola/robust (by version number, default 30) and prints it from line FIRST_LINE on,
with the repetitive parts left out: progress bars, empty lines, the indented config dump, and the per-sample "WER reference/predicted" lines
(those are only COUNTED). Also prints the first and last NeMo timestamp, so we can see how long each part took.
Starts nothing, saves nothing to Kaggle, changes nothing. The whole log is saved as log.txt in the evidence download.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil

OUT = os.path.abspath("log_view_out")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/output")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 30
FIRST_LINE = 118
MAX_PRINT = 220
RUN_REF = f"{REF}/{VERSION}"

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("log_view_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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
    try:
        r = api.kernels_status(RUN_REF)
        st = str(getattr(r, "status", r)).split(".")[-1].upper()
        record(f"status of the run of version {VERSION}", "INFO", {"status": st, "failure_message": getattr(r, "failure_message", None) or None})
        if st in ("QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"):
            record("run not finished yet", "INFO", "the log below may be partial; run this check again later for the full log")
    except Exception as e:
        record(f"status of the run of version {VERSION}", "INFO", f"no answer: {type(e).__name__}: {str(e)[:200]}")
    time.sleep(2)
    api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
    logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
    text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
    open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
    lines = text.splitlines()
    record("log downloaded", "PASS" if text else "FAIL", f"{len(lines)} lines")
    stamps = [(n, m.group(1)) for n, l in enumerate(lines, 1) for m in [re.search(r"\[NeMo [IWE] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", l)] if m]
    record("first / last NeMo timestamp", "INFO", {"first": stamps[0] if stamps else None, "last": stamps[-1] if stamps else None, "count": len(stamps)})
    wer = [n for n, l in enumerate(lines, 1) if "WER reference" in l]
    record("number of 'WER reference' lines (and their line numbers, first/last)", "INFO", {"count": len(wer), "first": wer[:1], "last": wer[-1:]})
    print(f"----- log from line {FIRST_LINE} (progress bars, empty lines, config dump and WER sample lines left out) -----")
    for n, l in enumerate(lines, 1):
        if n < FIRST_LINE or not l.strip() or "━" in l:
            continue
        if re.match(r"^\s{2,}[\w./\-\[\]\"']+:", l) or re.match(r"^\s{2,}- ", l) or "WER reference" in l or "WER predicted" in l:
            continue
        if re.fullmatch(r"\[NeMo [IWE] [\d\- :]+ wer:\d+\]\s*", l):
            continue
        print(f"{n}: {l[:MAX_PRINT]}")
    print("------------------------------------")
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    finish()
