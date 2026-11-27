"""
LOG VERSIONS: READ-ONLY. Prints (1) the first lines of the three install cells of the saved notebook abioduneesuola/robust, and
(2) from the log of one run (by version number, default 30) the package versions that pip installed, only for the packages that matter
for training (nemo, lhotse, torch*, lightning, peft, numpy, soundfile, sentencepiece, transformers, hydra, omegaconf, bitsandbytes).
Starts nothing, saves nothing to Kaggle, changes nothing. The whole log is saved as log.txt in the evidence download.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil

OUT = os.path.abspath("log_versions_out")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/output"); os.makedirs(f"{OUT}/pulled")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 30
RUN_REF = f"{REF}/{VERSION}"
WANT = re.compile(r"^(nemo\S*|lhotse|torch\S*|pytorch\S*|lightning|pytorch-lightning|peft|numpy|soundfile|sentencepiece|transformers|hydra\S*|omegaconf|bitsandbytes|triton|cuda\S*|nvidia-\S*|lilcom|audioread|librosa)-\d", re.I)

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:3000]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("log_versions_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        finish()

    # 1. install cells of the saved notebook
    api.kernels_pull(REF, path=f"{OUT}/pulled", metadata=True)
    meta = json.load(open(f"{OUT}/pulled/kernel-metadata.json"))
    nb = json.load(open(f"{OUT}/pulled/{meta['code_file']}", encoding="utf-8"))
    codes = [src(c) for c in nb["cells"] if c.get("cell_type") == "code"]
    record("number of code cells", "INFO", len(codes))
    for n, c in enumerate(codes[:3], 1):
        record(f"install cell {n} (first 600 characters)", "INFO", c[:600])

    # 2. versions from the log
    time.sleep(2)
    api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
    logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
    text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
    open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
    record("log downloaded", "PASS" if text else "FAIL", f"{len(text)} characters")
    n_inst = 0
    for m in re.finditer(r"Successfully installed ([^\n]*)", text):
        n_inst += 1
        pk = [p for p in m.group(1).split() if WANT.match(p)]
        record(f"'Successfully installed' block {n_inst}: relevant packages", "INFO", pk if pk else "(none of the relevant packages)")
    if n_inst == 0:
        record("'Successfully installed' lines", "INFO", "none found in the log")
    # versions that were already there ("Requirement already satisfied" lines name the installed version at the end)
    seen = {}
    for m in re.finditer(r"Requirement already satisfied: ([A-Za-z0-9_.\-]+)[^\n]*\(([0-9][^)\s]*)\)\s*$", text, re.M):
        name = m.group(1).lower()
        if WANT.match(name + "-1") and name not in seen:
            seen[name] = m.group(2)
    record("relevant packages that were already installed (name: version)", "INFO", seen if seen else "none listed")
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    finish()
