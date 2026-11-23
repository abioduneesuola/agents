"""
STEP 2a: can we SAVE the notebook through the API without changing it?  (nothing is run, no training starts)

What it does:
  1. Pulls abioduneesuola/robust (the saved copy) and records its cells and settings.
  2. Pushes the SAME files back with "no run" (this is the same as Quick Save in the web page). This makes one new, identical version.
  3. Pulls it again and checks that nothing changed: same cells, same GPU / internet / datasets / machine settings.
  4. Checks that the version number went up by exactly one.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, shutil

OUT = os.path.abspath("step2a_out")
shutil.rmtree(OUT, ignore_errors=True)
for d in ("before", "push", "after"):
    os.makedirs(f"{OUT}/{d}")
KAGGLE_USER = "abioduneesuola"
SLUG = "robust"
REF = f"{KAGGLE_USER}/{SLUG}"
COMPARE_KEYS = ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu", "enable_internet",
                "dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "machine_shape")

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}")
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("step2a_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

def pause(s=2.0):
    time.sleep(s)

def version_number(api):
    for page in (1, 2, 3):
        pause()
        for k in api.kernels_list(user=KAGGLE_USER, search=SLUG, page=page) or []:
            if k is not None and k.ref == REF:
                return k.current_version_number
    return None

def cells_of(folder, meta):
    nb = json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))
    return ["".join(c.get("source", [])) if isinstance(c.get("source", ""), list) else c.get("source", "")
            for c in nb.get("cells", []) if c.get("cell_type") == "code"]

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")

    v_before = version_number(api)
    record("version number before", "PASS" if v_before else "FAIL", v_before)

    pause(); api.kernels_pull(REF, path=f"{OUT}/before", metadata=True)
    meta_before = json.load(open(f"{OUT}/before/kernel-metadata.json"))
    cells_before = cells_of(f"{OUT}/before", meta_before)
    record("pulled (before)", "PASS", {k: meta_before.get(k) for k in COMPARE_KEYS})
    record("metadata keys the pull returned", "INFO", sorted(meta_before))

    # push exactly what we pulled
    for f in os.listdir(f"{OUT}/before"):
        shutil.copy(f"{OUT}/before/{f}", f"{OUT}/push/{f}")
    pause()
    resp = api.kernels_push(f"{OUT}/push", no_run=True)
    info = {"ref": getattr(resp, "ref", None), "url": getattr(resp, "url", None), "version_number": getattr(resp, "version_number", None),
            "error": getattr(resp, "error", None), "invalid_dataset_sources": list(getattr(resp, "invalid_dataset_sources", []) or [])}
    record("push (no run)", "PASS" if not info["error"] and not info["invalid_dataset_sources"] else "FAIL", info)
    record("push response version = before + 1", "PASS" if v_before and info["version_number"] == v_before + 1 else "FAIL",
           f"before {v_before}, response {info['version_number']}")

    time.sleep(10)
    v_after = version_number(api)
    record("version number after", "PASS" if v_before and v_after == v_before + 1 else "FAIL", f"{v_after} (expected {v_before + 1 if v_before else '?'})")

    pause(); api.kernels_pull(REF, path=f"{OUT}/after", metadata=True)
    meta_after = json.load(open(f"{OUT}/after/kernel-metadata.json"))
    cells_after = cells_of(f"{OUT}/after", meta_after)
    for k in COMPARE_KEYS:
        same = meta_before.get(k) == meta_after.get(k)
        record(f"setting unchanged: {k}", "PASS" if same else "FAIL", meta_after.get(k) if same else {"before": meta_before.get(k), "after": meta_after.get(k)})
    record("number of code cells unchanged", "PASS" if len(cells_before) == len(cells_after) else "FAIL", f"{len(cells_before)} -> {len(cells_after)}")
    record("every cell identical", "PASS" if cells_before == cells_after else "FAIL",
           "identical" if cells_before == cells_after else [i + 1 for i, (a, b) in enumerate(zip(cells_before, cells_after)) if a != b])
except BaseException as e:
    record("unexpected error", "FAIL", f"{type(e).__name__}: {str(e)[:400]}")
finish()
