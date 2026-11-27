"""
STEP 3a: OUTPUT PROBE (read only). Nothing is created, changed or published anywhere.
Looks at the saved results of the smoke run (version 36 of abioduneesuola/robust) and at the existing dataset canary-yo-shard-01:
  1. Downloads ALL files of the run output into /tmp/work and lists every file with its size.
  2. Checks that the files the next shard needs are there (state.json, encoder_top.pt, head.pt, adapter_config.json, adapter weights).
  3. Checks state.json (last_shard 2, global_step 770).
  4. Lists the files of the existing dataset canary-yo-shard-01 and compares its layout with the new output.
  5. Prints the total size (Kaggle dataset limits matter for the publish step).
"""
import os, sys, json, shutil, time

RUN_VERSION = 36
SHARD = 2
KAGGLE_USER = "abioduneesuola"
RUN_REF = f"{KAGGLE_USER}/robust/{RUN_VERSION}"
OLD_DATASET = f"{KAGGLE_USER}/canary-yo-shard-01"
WORK = "/tmp/work/step3a_out36"
NEEDED = ["state.json", "encoder_top.pt", "head.pt", "adapter_config.json"]

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("step3a_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}"
        n /= 1024

key = os.environ.get("KAGGLE_KEY", "")
record("secret KAGGLE_KEY present", "PASS" if key else "FAIL", f"length {len(key)}" if key else "missing")
if not key:
    finish()
os.environ["KAGGLE_API_TOKEN"] = key
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    record("kaggle auth", "PASS", f"username {KAGGLE_USER}")
except Exception as ex:
    record("kaggle auth", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
    finish()

def tree(root):
    out = []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            out.append((os.path.relpath(p, root), os.path.getsize(p)))
    return sorted(out)

# 1. download the whole run output
new_files = []
try:
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    t0 = time.time()
    api.kernels_output(RUN_REF, path=WORK, force=True, quiet=True)
    new_files = tree(WORK)
    record("run output downloaded", "PASS" if new_files else "FAIL", f"{len(new_files)} files in {time.time()-t0:.0f} s")
except Exception as ex:
    record("run output downloaded", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")

for rel, size in new_files:
    print(f"    {human(size):>10}  {rel}")
total = sum(s for _, s in new_files)
record("total size of the run output", "INFO", human(total))

# 2. needed files
base = f"canary-yo-shard-{SHARD:02d}"
for name in NEEDED:
    hits = [rel for rel, _ in new_files if os.path.basename(rel) == name]
    record(f"needed file: {name}", "PASS" if len(hits) == 1 else "FAIL", hits if hits else "not found")
adapter_w = [rel for rel, _ in new_files if os.path.basename(rel).startswith("adapter_model")]
record("needed file: adapter weights (adapter_model.*)", "PASS" if adapter_w else "FAIL", adapter_w if adapter_w else "not found")
under = [rel for rel, _ in new_files if not rel.startswith(f"{base}/")]
record(f"every file is under {base}/", "PASS" if not under else "INFO", under[:10] if under else "yes")

# 3. state.json
st = [rel for rel, _ in new_files if os.path.basename(rel) == "state.json"]
if st:
    try:
        s = json.load(open(os.path.join(WORK, st[0]), encoding="utf-8"))
        record("state.json last_shard", "PASS" if s.get("last_shard") == SHARD else "FAIL", f"got {s.get('last_shard')}, expected {SHARD}")
        record("state.json global_step", "PASS" if s.get("global_step") == 770 else "FAIL", f"got {s.get('global_step')}, expected 770")
        record("state.json keys", "INFO", sorted(s.keys()))
    except Exception as ex:
        record("state.json readable", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")

# 4. the existing dataset canary-yo-shard-01
old = []
try:
    token = None
    while True:
        r = api.dataset_list_files(OLD_DATASET, page_token=token, page_size=200)
        old += [(f.name, f.total_bytes) for f in r.files]
        token = getattr(r, "next_page_token", None)
        if not token:
            break
    record("existing dataset listed", "PASS" if old else "FAIL", f"{OLD_DATASET}: {len(old)} files")
    for n, sz in sorted(old):
        print(f"    {human(sz or 0):>10}  {n}")
except Exception as ex:
    record("existing dataset listed", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")

# 5. layout comparison (file names without the top folder)
def strip(n):
    parts = n.replace("\\", "/").split("/")
    return "/".join(parts[1:]) if parts[0].startswith("canary-yo-shard-") else n
a = sorted(strip(n) for n, _ in old)
b = sorted(strip(r) for r, _ in new_files)
record("layout: only in the old dataset", "INFO", [x for x in a if x not in b])
record("layout: only in the new output", "INFO", [x for x in b if x not in a])
record("old dataset size", "INFO", human(sum((s or 0) for _, s in old)))

finish()
