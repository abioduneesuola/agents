"""
LOG LINES: READ-ONLY. Downloads the log of one finished run of abioduneesuola/robust (by version number, default 22) and prints the lines
FIRST_LINE..LAST_LINE of it (progress-bar lines and empty lines left out, each line cut at 220 characters).
Starts nothing, saves nothing to Kaggle, changes nothing. The whole log is saved as log.txt in the evidence download.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil

OUT = os.path.abspath("log_lines_out")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/output")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 22
FIRST_LINE, LAST_LINE = 1, 135
RUN_REF = f"{REF}/{VERSION}"

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("log_lines_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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
    time.sleep(2)
    api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
    logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
    text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
    open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
    lines = text.splitlines()
    record("log downloaded", "PASS" if text else "FAIL", f"{len(lines)} lines")
    print(f"----- log lines {FIRST_LINE}-{LAST_LINE} (progress bars and empty lines left out) -----")
    for n, l in enumerate(lines, 1):
        if FIRST_LINE <= n <= LAST_LINE and l.strip() and "━" not in l:
            print(f"{n}: {l[:220]}")
    print("------------------------------------")
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    finish()
