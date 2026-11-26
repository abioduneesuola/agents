"""
LOG INSPECT: READ-ONLY. Downloads the log of one finished run of abioduneesuola/robust (by version number, default 22) and prints ONLY the lines
that show what torch / CUDA / GPU the run had, which packages the install cells changed, and where the error happened.
Starts nothing, saves nothing to Kaggle, changes nothing. The whole log is saved as log.txt in the evidence download.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil

OUT = os.path.abspath("log_inspect_out")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/output")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 22
RUN_REF = f"{REF}/{VERSION}"
MAX_LINES = 120

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("log_inspect_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

PKG = re.compile(r"(torch\S*|nvidia\S*|nemo\S*|triton\S*|pytorch\S*|lightning\S*|peft\S*|bitsandbytes\S*)", re.I)
def interesting(line):
    l = line.strip()
    if not l or "dist-packages" in l or re.match(r"^\d+\s", l) or l.startswith("-->") or "━" in l:
        return None
    if l.startswith("Successfully installed"):
        pk = PKG.findall(l)
        return "Successfully installed (only torch/nemo-related): " + " ".join(pk) if pk else None
    if re.search(r"Attempting uninstall|Found existing installation|Uninstalling|Collecting (torch|nvidia)|requires torch|Looking in (indexes|links)|index-url|extra-index", l, re.I):
        return l[:300]
    if re.search(r"cuda|gpu|nvidia-smi|torch\.version|device", l, re.I) and not l.startswith("File "):
        return l[:300]
    if re.search(r"(Cell In|ipykernel|<ipython-input)", l):
        return "USER-CODE FRAME: " + l[:300]
    return None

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
    record(f"status of the run of version {VERSION}", "INFO", {"status": st, "failure_message": getattr(r, "failure_message", None) or None})
    time.sleep(2)
    api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
    logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
    text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
    open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
    record("log downloaded", "PASS" if text else "FAIL", f"{len(text)} characters, {len(text.splitlines())} lines")
    if text:
        lines = text.splitlines()
        shown, seen = [], set()
        for n, line in enumerate(lines, 1):
            s = interesting(line)
            if s and s not in seen:
                seen.add(s)
                shown.append(f"  line {n}: {s}")
        print(f"----- {len(shown)} relevant lines (first {MAX_LINES} shown) -----")
        print("\n".join(shown[:MAX_LINES]))
        print("------------------------------------")
        # where the script's first output appears, and which step number of the traceback is the first one in the training script
        for label, pat in (("model load started (any 'Patched'/'Loading' line)", r"Patched base weights|Loading|restore_from|from_pretrained"),
                           ("AssertionError line", r"AssertionError")):
            hits = [n for n, l in enumerate(lines, 1) if re.search(pat, l)]
            record(label, "INFO", f"lines {hits[:10]}" if hits else "not found")
        # the lines just before the first traceback begins: shows which statement of the script was running
        tb = [n for n, l in enumerate(lines, 1) if "Traceback (most recent call last)" in l or l.startswith("---------------------------------------------------------------------------")]
        if tb:
            a = tb[0]
            print(f"----- 25 lines from the start of the first error (line {a}) -----")
            print("\n".join(l[:200] for l in lines[a - 1:a + 24]))
            print("------------------------------------")
        else:
            record("first error found", "INFO", "no traceback header found")
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    finish()
