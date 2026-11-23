"""
STATUS + RESTORE.  Use this after a smoke test was interrupted, to see exactly what state the notebook is in and put it right.

  1. Shows the status of the latest run of abioduneesuola/robust (and the end of its log, if there is one).
  2. Pulls the saved notebook and looks at the training cell: is it the ORIGINAL, or the smoke-test EDITED version?
  3. If it is the edited version: undoes exactly the two smoke-test edits (SMOKE_TEST and WORKSPACE), checks that the result is
     identical to your original script, saves it (no run), pulls it again and checks once more.
  4. If it already is the original: changes nothing.
It never starts a run. Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, hashlib

OUT = os.path.abspath("status_and_restore_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("saved", "fixed", "after"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
EXPECTED_SCRIPT_SHA256 = "7fa6483406e237a7f7fcb5671548c8a1bc36c908273312ef96cf5ef4866902a2"   # same value as check_notebook.py
ORIG_WS = 'WORKSPACE = "/workspace" if os.path.isdir("/workspace") else ("/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd())'
EDIT_WS = 'WORKSPACE = "/tmp/work"; os.makedirs(WORKSPACE, exist_ok=True)'

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("status_and_restore_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def norm_hash(cell_source):
    t = re.sub(r"\A#\s*Cell\s*\d+\s*\n", "", cell_source)                    # drop the "#Cell N" label line
    t = re.sub(r"^SHARD_NUMBER\s*=\s*\d+", "SHARD_NUMBER = N", t, flags=re.M)
    t = "\n".join(l.rstrip() for l in t.strip().splitlines())
    return hashlib.sha256(t.encode()).hexdigest()

def script_cell_index(nb):
    return [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and re.search(r"^SHARD_NUMBER = \d+", src(c), re.M)]

def pulled(api, folder):
    time.sleep(2); api.kernels_pull(REF, path=folder, metadata=True)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    return meta, json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        finish()

    # 1. status + log
    try:
        r = api.kernels_status(REF)
        record("latest run status", "INFO", {"status": str(getattr(r, "status", r)), "failure_message": getattr(r, "failure_message", None)})
    except Exception as e:
        record("latest run status", "INFO", f"no answer: {type(e).__name__}: {str(e)[:200]}")
    try:
        log = api.kernels_logs(REF) or ""
        record("latest run log", "INFO", f"{len(log)} characters")
        if log:
            print("----- last 15 lines of the latest log -----\n" + "\n".join(log.splitlines()[-15:]) + "\n-------------------------------------------")
    except Exception as e:
        record("latest run log", "INFO", f"no answer: {type(e).__name__}: {str(e)[:200]}")

    # 2. what is saved?
    meta, nb = pulled(api, f"{OUT}/saved")
    idx = script_cell_index(nb)
    record("exactly one cell holds the training script", "PASS" if len(idx) == 1 else "FAIL", f"cells {[i + 1 for i in idx]}")
    if len(idx) != 1:
        finish()
    i = idx[0]
    s = src(nb["cells"][i])
    smoke = re.findall(r"^SMOKE_TEST = (True|False)[ \t]*(?:#.*)?$", s, re.M)
    ws_edit = s.count(EDIT_WS)
    ws_orig = s.count(ORIG_WS)
    record("saved notebook: settings", "INFO", {"SMOKE_TEST": smoke, "WORKSPACE edited": ws_edit, "WORKSPACE original": ws_orig,
                                                "enable_gpu": meta.get("enable_gpu"), "machine_shape": meta.get("machine_shape"),
                                                "datasets": meta.get("dataset_sources")})
    edited = (smoke == ["True"]) and ws_edit == 1 and ws_orig == 0
    original = (smoke == ["False"]) and ws_edit == 0 and ws_orig == 1

    if original:
        h = norm_hash(s)
        record("saved notebook is the ORIGINAL script", "PASS" if h == EXPECTED_SCRIPT_SHA256 else "FAIL", f"sha256 {h}")
        record("nothing to restore", "INFO", "no change made")
    elif edited:
        record("saved notebook is the smoke-test EDITED version", "INFO", "undoing the two edits")
        fixed = re.sub(r"^SMOKE_TEST = True[ \t]*(?:#.*)?$", "SMOKE_TEST = False", s, count=1, flags=re.M)
        fixed = fixed.replace(EDIT_WS, ORIG_WS, 1)
        h = norm_hash(fixed)
        ok = h == EXPECTED_SCRIPT_SHA256
        record("undone version is identical to your original script", "PASS" if ok else "FAIL", f"sha256 {h}")
        if not ok:
            finish()
        nb_fix = json.loads(json.dumps(nb))
        nb_fix["cells"][i]["source"] = fixed
        for f in os.listdir(f"{OUT}/saved"):
            shutil.copy(f"{OUT}/saved/{f}", f"{OUT}/fixed/{f}")
        json.dump(nb_fix, open(f"{OUT}/fixed/{meta['code_file']}", "w", encoding="utf-8"))
        time.sleep(2)
        resp = api.kernels_push(f"{OUT}/fixed", no_run=True)
        info = {"version_number": getattr(resp, "version_number", None), "error": getattr(resp, "error", None)}
        record("saved the restored notebook (no run)", "PASS" if not info["error"] else "FAIL", info)
        time.sleep(10)
        meta2, nb2 = pulled(api, f"{OUT}/after")
        idx2 = script_cell_index(nb2)
        s2 = src(nb2["cells"][idx2[0]]) if len(idx2) == 1 else ""
        record("after restore: script identical to the original", "PASS" if norm_hash(s2) == EXPECTED_SCRIPT_SHA256 else "FAIL", f"sha256 {norm_hash(s2)}")
        record("after restore: GPU and datasets unchanged", "PASS" if meta2.get("enable_gpu") == meta.get("enable_gpu") and meta2.get("dataset_sources") == meta.get("dataset_sources") else "FAIL",
               {"enable_gpu": meta2.get("enable_gpu"), "datasets": meta2.get("dataset_sources")})
    else:
        record("saved notebook matches neither the original nor the smoke-test edited version", "FAIL", "left untouched: needs a look by hand")
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finish()
