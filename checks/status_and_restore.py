"""
STATUS + RESTORE. Use this after a smoke test was interrupted, to see exactly what state the notebook (and the Kaggle run) is in, and put it right.

  1. Shows the status of one run of abioduneesuola/robust, looked up by its version number (default 28), and the end of its log if Kaggle has one.
  2. Pulls the saved notebook and compares it with your ORIGINAL:
       - the training script (SMOKE_TEST must be False, and the script must match the verified original, sha256 below),
       - the attached datasets, the environment image, the GPU setting.
  3. If something differs: undoes exactly the smoke-test changes (SMOKE_TEST = False, the original 5 datasets, the original pinned image),
     checks that the script is then identical to the verified original, saves it (no run), pulls it again and checks everything once more.
  4. If it already is the original: changes nothing.
It never starts a run (a queued or running Kaggle run can only be stopped on the Kaggle website: View Active Events).
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, hashlib

OUT = os.path.abspath("status_and_restore_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("saved", "fixed", "after", "output"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 28
RUN_REF = f"{REF}/{VERSION}"
EXPECTED_SCRIPT_SHA256 = "1b225eb2094d75a21dc9232217927a4064e1cbc116ecd49fc12daf888df2db8f"   # same value as check_notebook.py (script v2, 453 lines)
ORIGINAL_DATASETS = ["abioduneesuola/canary-yo-epoch-25", "abioduneesuola/yo-audio-shard-01", "abioduneesuola/yo-manifest-clean",
                     "abioduneesuola/yo-manifest-step04", "abioduneesuola/yo-manifest-step07"]
ORIGINAL_IMAGE = "gcr.io/kaggle-images/python@sha256:81b1e7c4b4f0f2a7e0a33943c95754b1b7af6b30d65221633a284b6b601cd84a"
ORIGINAL_SHAPE = "NvidiaTeslaT4"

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

def pulled(api, folder):
    time.sleep(2); api.kernels_pull(REF, path=folder, metadata=True)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    return meta, json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))

def differences(meta, s):
    """What differs from the ORIGINAL? Returns a dict (empty = it is the original)."""
    d = {}
    smoke = re.findall(r"^SMOKE_TEST = (True|False)[ \t]*(?:#.*)?$", s, re.M)
    if smoke != ["False"]:
        d["SMOKE_TEST"] = smoke
    if meta.get("dataset_sources") != ORIGINAL_DATASETS:
        d["datasets"] = meta.get("dataset_sources")
    if meta.get("docker_image") != ORIGINAL_IMAGE:
        d["docker_image"] = meta.get("docker_image")
    if meta.get("enable_gpu") is not True or meta.get("machine_shape") != ORIGINAL_SHAPE:
        d["gpu"] = {"enable_gpu": meta.get("enable_gpu"), "machine_shape": meta.get("machine_shape")}
    return d

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        finish()

    # 1. the run
    try:
        r = api.kernels_status(RUN_REF)
        record(f"status of the run of version {VERSION}", "INFO", {"status": str(getattr(r, "status", r)).split(".")[-1], "failure_message": getattr(r, "failure_message", None) or None})
    except Exception as e:
        record(f"status of the run of version {VERSION}", "INFO", f"no answer: {type(e).__name__}: {str(e)[:200]}")
    try:
        time.sleep(2)
        api.kernels_output(RUN_REF, path=f"{OUT}/output", file_pattern=r"^__no_files_wanted__$", force=True, quiet=True)
        logs = [f for f in os.listdir(f"{OUT}/output") if f.endswith(".log")]
        text = log_text(open(f"{OUT}/output/{logs[0]}", encoding="utf-8").read()) if logs else ""
        open(f"{OUT}/log.txt", "w", encoding="utf-8").write(text)
        record("log of that run", "INFO", f"{len(text)} characters, {len(text.splitlines())} lines (saved as log.txt in the evidence download)")
        if text:
            keep = [l[:220] for l in text.splitlines() if l.strip() and "━" not in l]
            print("----- last 25 lines of the log (progress bars left out) -----\n" + "\n".join(keep[-25:]) + "\n------------------------------------")
    except Exception as e:
        record("log of that run", "INFO", f"no log available: {type(e).__name__}: {str(e)[:200]}")

    # 2. what is saved?
    meta, nb = pulled(api, f"{OUT}/saved")
    idx = script_cell_index(nb)
    record("exactly one cell holds the training script", "PASS" if len(idx) == 1 else "FAIL", f"cells {[i + 1 for i in idx]}")
    if len(idx) != 1:
        finish()
    i = idx[0]
    s = src(nb["cells"][i])
    diff = differences(meta, s)
    if not diff:
        h = norm_hash(s)
        record("saved notebook is the ORIGINAL (script, datasets, image, GPU)", "PASS" if h == EXPECTED_SCRIPT_SHA256 else "FAIL", f"script sha256 {h}")
        record("nothing to restore", "INFO", "no change made")
    else:
        record("saved notebook differs from the ORIGINAL", "INFO", diff)
        fixed = re.sub(r"^SMOKE_TEST = True[ \t]*(?:#.*)?$", "SMOKE_TEST = False", s, count=1, flags=re.M)
        h = norm_hash(fixed)
        ok = h == EXPECTED_SCRIPT_SHA256
        record("script after undoing SMOKE_TEST is identical to the verified original", "PASS" if ok else "FAIL", f"sha256 {h}")
        if not ok:
            record("restore", "FAIL", "the script differs from the original in more than SMOKE_TEST: left untouched, needs a look by hand")
            finish()
        nb_fix = json.loads(json.dumps(nb))
        nb_fix["cells"][i]["source"] = fixed
        for f in os.listdir(f"{OUT}/saved"):
            shutil.copy(f"{OUT}/saved/{f}", f"{OUT}/fixed/{f}")
        json.dump(nb_fix, open(f"{OUT}/fixed/{meta['code_file']}", "w", encoding="utf-8"))
        meta_fix = dict(meta)
        meta_fix.update({"dataset_sources": ORIGINAL_DATASETS, "docker_image": ORIGINAL_IMAGE, "docker_image_pinning_type": "original",
                         "enable_gpu": True, "machine_shape": ORIGINAL_SHAPE})
        json.dump(meta_fix, open(f"{OUT}/fixed/kernel-metadata.json", "w"))
        time.sleep(2)
        resp = api.kernels_push(f"{OUT}/fixed", no_run=True)
        info = {"version_number": getattr(resp, "version_number", None), "error": getattr(resp, "error", None)}
        record("saved the restored notebook (no run)", "PASS" if not info["error"] else "FAIL", info)
        time.sleep(10)
        meta2, nb2 = pulled(api, f"{OUT}/after")
        idx2 = script_cell_index(nb2)
        s2 = src(nb2["cells"][idx2[0]]) if len(idx2) == 1 else ""
        diff2 = differences(meta2, s2)
        record("after restore: script, datasets, image and GPU are the ORIGINAL", "PASS" if not diff2 and norm_hash(s2) == EXPECTED_SCRIPT_SHA256 else "FAIL",
               {"differences": diff2, "script sha256": norm_hash(s2)})
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finish()
