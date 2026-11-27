"""
INSTALL SCRIPT: puts the training script from the repo (notebook/train_shard.py) into cell 4 of the saved notebook abioduneesuola/robust,
through the Kaggle API (a save, NO run). The repo file is the single source of truth for the training script.

What it does:
  1. Safety: the repo file exists and is exactly script v3 (sha256 + line count + SMOKE_TEST / OVERWRITE / STOP_AFTER_DATA are False);
     no run of the notebook is queued/running.
  2. Pulls the saved notebook and keeps an untouched copy. Finds the ONE cell that holds the training script.
  3. Builds the new cell: the same "#Cell N" label line (if the old cell had one), the repo script, and the SHARD_NUMBER value that the notebook has now.
     Prints exactly which lines change.
  4. If the cell already is v3: changes nothing. Otherwise saves the notebook (no run) with all its settings kept
     (datasets, GPU, pinned image: the pinning type is set to "original" so that the image does not change).
  5. Pulls the notebook again and verifies: the other cells are identical, the script cell is v3 (sha256), all settings are identical.
     If anything is wrong, it puts the untouched copy back.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil, hashlib, difflib

REPO_SCRIPT = "notebook/train_shard.py"
V3_SHA256 = "eccfe876f6d05fbf1c93dcbc6380537c0e580948205c4bbe837bb6b228957136"
V3_LINES = 455
OUT = os.path.abspath("install_script_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("original", "new", "after", "undo"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
COMPARE_KEYS = ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu", "enable_internet",
                "dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "machine_shape")
ACTIVE = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("install_script_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

def norm_hash(source):
    t = re.sub(r"\A#\s*Cell\s*\d+\s*\n", "", source)                         # drop the "#Cell N" label line
    t = re.sub(r"^SHARD_NUMBER\s*=\s*\d+", "SHARD_NUMBER = N", t, flags=re.M)
    t = "\n".join(l.rstrip() for l in t.strip().splitlines())
    return hashlib.sha256(t.encode()).hexdigest(), len(t.splitlines())

def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

class Stop(Exception):
    pass

key = os.environ.get("KAGGLE_KEY", "")
record("secret KAGGLE_KEY present", "PASS" if key else "FAIL", f"length {len(key)}" if key else "missing")
if not key:
    finish()
os.environ["KAGGLE_API_TOKEN"] = key
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER

def pulled(api, folder):
    time.sleep(2); api.kernels_pull(REF, path=folder, metadata=True)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    return meta, json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))

pushed = False
try:
    # 1. the repo file
    if not os.path.exists(REPO_SCRIPT):
        record("repo file exists", "FAIL", f"{REPO_SCRIPT} not found in the repository")
        raise Stop()
    new_script = open(REPO_SCRIPT, encoding="utf-8").read()
    h, n = norm_hash(new_script)
    record("repo file is exactly script v3 (sha256)", "PASS" if h == V3_SHA256 else "FAIL", f"sha256 {h}")
    record("repo file line count", "PASS" if n == V3_LINES else "FAIL", f"{n} lines (expected {V3_LINES})")
    flags = {}
    for var in ("SMOKE_TEST", "OVERWRITE", "STOP_AFTER_DATA"):
        flags[var] = re.findall(rf"^{var} = (True|False)[ \t]*(?:#.*)?$", new_script, re.M)
    record("repo file: SMOKE_TEST / OVERWRITE / STOP_AFTER_DATA are exactly one line each and False", "PASS" if all(v == ["False"] for v in flags.values()) else "FAIL", flags)
    if h != V3_SHA256 or n != V3_LINES or not all(v == ["False"] for v in flags.values()):
        raise Stop()
    if len(re.findall(r"^SHARD_NUMBER = \d+[ \t]*(?:#.*)?$", new_script, re.M)) != 1:
        record("repo file has exactly one SHARD_NUMBER line", "FAIL", "not exactly one")
        raise Stop()

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        raise Stop()
    try:
        r = api.kernels_status(REF)
        st = str(getattr(r, "status", r)).split(".")[-1].upper()
    except Exception as e:
        st = None
    record("no run already active (latest saved version)", "FAIL" if st in ACTIVE else "PASS", {"status": st})
    if st in ACTIVE:
        raise Stop()

    # 2. the saved notebook
    meta, nb = pulled(api, f"{OUT}/original")
    record("saved notebook pulled", "PASS", {k: meta.get(k) for k in ("id", "enable_gpu", "machine_shape", "docker_image", "dataset_sources")})
    idx = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and re.search(r"^SHARD_NUMBER = \d+", src(c), re.M)]
    record("exactly one cell holds the training script", "PASS" if len(idx) == 1 else "FAIL", f"cells {[i + 1 for i in idx]}")
    if len(idx) != 1:
        raise Stop()
    i = idx[0]
    old = src(nb["cells"][i])
    oh, on = norm_hash(old)
    record("cell now (sha256, lines)", "INFO", {"sha256": oh, "lines": on})
    if not meta.get("docker_image"):
        record("saved notebook has a pinned docker image", "FAIL", "none: the save would change it")
        raise Stop()

    # 3. the new cell
    label = re.match(r"\A(#\s*Cell\s*\d+)\s*\n", old)
    shard = re.findall(r"^SHARD_NUMBER = (\d+)", old, re.M)
    record("label line and SHARD_NUMBER of the cell now", "INFO", {"label": label.group(1) if label else None, "SHARD_NUMBER": shard})
    cell_new = re.sub(r"^SHARD_NUMBER = \d+", f"SHARD_NUMBER = {shard[0]}", new_script, count=1, flags=re.M)
    if label:
        cell_new = label.group(1) + "\n" + cell_new
    nh, nn = norm_hash(cell_new)
    record("new cell is v3 (sha256)", "PASS" if nh == V3_SHA256 else "FAIL", f"sha256 {nh}, {nn} lines")
    if nh != V3_SHA256:
        raise Stop()
    diff = [l for l in difflib.unified_diff(old.splitlines(), cell_new.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    record("lines that change in the cell", "INFO", {"count": len(diff), "lines": [l[:200] for l in diff[:40]]})
    if oh == V3_SHA256:
        record("the cell already is v3", "INFO", "nothing to save")
        raise Stop()

    # 4. save (no run)
    nb_new = json.loads(json.dumps(nb))
    nb_new["cells"][i]["source"] = cell_new
    for f in os.listdir(f"{OUT}/original"):
        shutil.copy(f"{OUT}/original/{f}", f"{OUT}/new/{f}")
    json.dump(nb_new, open(f"{OUT}/new/{meta['code_file']}", "w", encoding="utf-8"))
    meta_new = dict(meta)
    meta_new["docker_image_pinning_type"] = "original"
    json.dump(meta_new, open(f"{OUT}/new/kernel-metadata.json", "w"))
    time.sleep(2)
    pushed = True
    resp = api.kernels_push(f"{OUT}/new", no_run=True)
    info = {"version_number": getattr(resp, "version_number", None), "error": getattr(resp, "error", None),
            "invalid_dataset_sources": list(getattr(resp, "invalid_dataset_sources", []) or [])}
    record("saved (no run)", "PASS" if not info["error"] and not info["invalid_dataset_sources"] else "FAIL", info)
    time.sleep(10)

    # 5. verify
    meta2, nb2 = pulled(api, f"{OUT}/after")
    idx2 = [k for k, c in enumerate(nb2["cells"]) if c.get("cell_type") == "code" and re.search(r"^SHARD_NUMBER = \d+", src(c), re.M)]
    ok_one = len(idx2) == 1
    record("after saving: exactly one script cell", "PASS" if ok_one else "FAIL", f"cells {[k + 1 for k in idx2]}")
    s2 = src(nb2["cells"][idx2[0]]) if ok_one else ""
    h2, n2 = norm_hash(s2)
    record("after saving: the script cell is v3 (sha256, lines)", "PASS" if h2 == V3_SHA256 and n2 == V3_LINES else "FAIL", {"sha256": h2, "lines": n2})
    code_before = [src(c) for k, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    code_after = [src(c) for c in nb2["cells"] if c.get("cell_type") == "code"]
    # compare by position among code cells (the script cell is the same position before and after)
    pos = [k for k, c in enumerate([c for c in nb["cells"] if c.get("cell_type") == "code"]) if src(c) == old]
    others_same = len(code_before) == len(code_after) and all(a == b for k, (a, b) in enumerate(zip(code_before, code_after)) if k not in pos)
    record("after saving: all OTHER code cells are identical", "PASS" if others_same else "FAIL", f"{len(code_after)} code cells")
    s_flags = {v: re.findall(rf"^{v} = (True|False)[ \t]*(?:#.*)?$", s2, re.M) for v in ("SMOKE_TEST", "OVERWRITE", "STOP_AFTER_DATA")}
    sh2 = re.findall(r"^SHARD_NUMBER = (\d+)", s2, re.M)
    record("after saving: flags and SHARD_NUMBER", "PASS" if all(v == ["False"] for v in s_flags.values()) and sh2 == shard else "FAIL", {**s_flags, "SHARD_NUMBER": sh2})
    diffs = [k for k in COMPARE_KEYS if meta.get(k) != meta2.get(k)]
    record("after saving: all settings identical (datasets, GPU, pinned image, ...)", "PASS" if not diffs else "FAIL",
           "identical" if not diffs else {k: [meta.get(k), meta2.get(k)] for k in diffs})
    if not (ok_one and h2 == V3_SHA256 and n2 == V3_LINES and others_same and not diffs):
        raise RuntimeError("verification failed")
except Stop:
    pass
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error / verification failed", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
    if pushed:
        try:
            print("putting the untouched copy back ...", flush=True)
            meta_undo = dict(meta); meta_undo["docker_image_pinning_type"] = "original"
            for f in os.listdir(f"{OUT}/original"):
                shutil.copy(f"{OUT}/original/{f}", f"{OUT}/undo/{f}")
            json.dump(meta_undo, open(f"{OUT}/undo/kernel-metadata.json", "w"))
            api.kernels_push(f"{OUT}/undo", no_run=True)
            record("untouched copy put back", "INFO", "saved (no run); check it with checks/check_notebook.py")
        except BaseException as ex2:
            record("untouched copy put back", "FAIL", f"{type(ex2).__name__}: {str(ex2)[:300]}")
finally:
    finish()
