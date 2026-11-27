"""
STEP 3b: PUBLISH TEST on a throw-away PRIVATE dataset (abioduneesuola/canary-yo-publish-test). No real shard dataset is touched.
Uses the saved results of the smoke run (version 36 of abioduneesuola/robust) as sample files, and the same way of publishing the notebook used before
(folder upload, subfolders zipped, licence "other", private):
  1. Refuses to start if the test dataset already exists (so it can never version a dataset it did not create).
  2. Downloads the run output, builds the upload folder = the contents of canary-yo-shard-02/ (no robust.log).
  3. Creates the test dataset, waits until Kaggle says "ready" for the expected version number, then compares EVERY remote file name and size with the local file.
  4. Publishes a second version (state.json changed on purpose) and checks: version number 2, state.json changed, every other file unchanged.
  5. Deletes the test dataset and checks that it is gone. (If the delete is refused, the script says so: you then delete it on the Kaggle website.)
"""
import os, sys, json, shutil, time, signal

RUN_VERSION = 36
SHARD = 2
KAGGLE_USER = "abioduneesuola"
RUN_REF = f"{KAGGLE_USER}/robust/{RUN_VERSION}"
TEST_SLUG = "canary-yo-publish-test"
TEST_REF = f"{KAGGLE_USER}/{TEST_SLUG}"
WORK = "/tmp/work/step3b"
OUTPUT_DIR = f"{WORK}/run_output"
STAGE = f"{WORK}/upload"
READY_MAX_SECONDS = 20 * 60
POLL_SECONDS = 10

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("step3b_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

class Stop(Exception):
    pass
def _on_sigterm(signum, frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, _on_sigterm)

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

def local_files(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root).replace("\\", "/")
            if rel != "dataset-metadata.json":
                out[rel] = os.path.getsize(p)
    return out

def remote_files(ref):
    out, token = {}, None
    while True:
        r = api.dataset_list_files(ref, page_token=token, page_size=200)
        for f in r.files:
            out[f.name] = f.total_bytes
        token = getattr(r, "next_page_token", None)
        if not token:
            return out

def dataset_exists(ref):
    try:
        api.dataset_status(ref)
        return True
    except Exception:
        return False

def wait_ready(ref, version):
    """waits until Kaggle reports status ready AND the current version number is the expected one (the status alone can still describe the old version)"""
    t0, last = time.time(), None
    while time.time() - t0 < READY_MAX_SECONDS:
        try:
            last = json.loads(api.dataset_status(ref, format="json"))
        except Exception as ex:
            last = f"{type(ex).__name__}: {str(ex)[:120]}"
        if isinstance(last, dict) and str(last.get("status")).lower() == "ready" and last.get("current_version_number") == version:
            return True, f"ready, version {version}, after {time.time()-t0:.0f} s"
        time.sleep(POLL_SECONDS)
    return False, f"version {version} not ready after {READY_MAX_SECONDS//60} min; last answer: {last}"

def compare(tag, expect, remote):
    only_local = sorted(set(expect) - set(remote))
    only_remote = sorted(set(remote) - set(expect))
    diff = {n: [expect[n], remote[n]] for n in expect if n in remote and expect[n] != remote[n]}
    ok = not only_local and not only_remote and not diff
    record(tag, "PASS" if ok else "FAIL",
           f"{len(expect)} files, all names and sizes equal" if ok else
           {"missing on Kaggle": only_local, "unexpected on Kaggle": only_remote, "size differs [local, remote]": diff})
    return ok

def meta_file(version_note=None):
    json.dump({"title": "canary yo publish test", "id": TEST_REF, "licenses": [{"name": "other"}]},
              open(f"{STAGE}/dataset-metadata.json", "w"))

created = False
try:
    # 1. the test dataset must not exist yet
    if dataset_exists(TEST_REF):
        record("test dataset does not exist yet", "FAIL", f"{TEST_REF} already exists: delete it on the Kaggle website, then run again")
        raise Stop()
    record("test dataset does not exist yet", "PASS", TEST_REF)

    # 2. download the run output, build the upload folder
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(OUTPUT_DIR)
    api.kernels_output(RUN_REF, path=OUTPUT_DIR, force=True, quiet=True)
    src = f"{OUTPUT_DIR}/canary-yo-shard-{SHARD:02d}"
    if not os.path.isdir(src):
        record("run output folder found", "FAIL", f"{src} missing; found: {os.listdir(OUTPUT_DIR)}")
        raise Stop()
    shutil.copytree(src, STAGE)
    expect1 = local_files(STAGE)
    record("upload folder built", "PASS", f"{len(expect1)} files, {sum(expect1.values())/1e6:.1f} MB (robust.log not included: {'robust.log' not in expect1})")
    meta_file()

    # 3. create (private) and verify
    t0 = time.time()
    resp = api.dataset_create_new(STAGE, public=False, quiet=True, convert_to_csv=False, dir_mode="zip")
    err = getattr(resp, "error", None)
    record("dataset created", "FAIL" if err else "PASS", f"error: {err}" if err else f"in {time.time()-t0:.0f} s; response status: {getattr(resp, 'status', None)}")
    if err:
        raise Stop()
    created = True
    ok, msg = wait_ready(TEST_REF, 1)
    record("dataset status is ready (version 1)", "PASS" if ok else "FAIL", msg)
    if not ok:
        raise Stop()
    compare("version 1: remote files equal the local files", expect1, remote_files(TEST_REF))
    try:
        v = json.loads(api.dataset_status(TEST_REF, format="json"))
        record("version number after create", "PASS" if v.get("current_version_number") == 1 else "FAIL", v)
    except Exception as ex:
        record("version number after create", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")

    # 4. second version, state.json changed on purpose
    sp = f"{STAGE}/state.json"
    s = json.load(open(sp, encoding="utf-8"))
    s["publish_test"] = "version 2"
    json.dump(s, open(sp, "w", encoding="utf-8"))
    expect2 = local_files(STAGE)
    t0 = time.time()
    resp = api.dataset_create_version(STAGE, "step 3b: second version (state.json changed on purpose)", quiet=True,
                                      convert_to_csv=False, delete_old_versions=False, dir_mode="zip")
    err = getattr(resp, "error", None)
    record("second version published", "FAIL" if err else "PASS", f"error: {err}" if err else f"in {time.time()-t0:.0f} s")
    if err:
        raise Stop()
    ok, msg = wait_ready(TEST_REF, 2)
    record("dataset status is ready (version 2)", "PASS" if ok else "FAIL", msg)
    if not ok:
        raise Stop()
    compare("version 2: remote files equal the local files", expect2, remote_files(TEST_REF))
    changed = [n for n in expect2 if expect2[n] != expect1.get(n)]
    record("only state.json differs between version 1 and 2", "PASS" if changed == ["state.json"] else "FAIL", changed)
    try:
        v = json.loads(api.dataset_status(TEST_REF, format="json"))
        record("version number after the second publish", "PASS" if v.get("current_version_number") == 2 else "FAIL", v)
    except Exception as ex:
        record("version number after the second publish", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]}")
except Stop:
    pass
except KeyboardInterrupt:
    record("script interrupted", "FAIL", "cancelled; the cleanup below still runs")
except Exception as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:500]}")
finally:
    # 5. clean up
    if created:
        try:
            api.dataset_delete(KAGGLE_USER, TEST_SLUG, no_confirm=True)
            time.sleep(5)
            gone = not dataset_exists(TEST_REF)
            record("test dataset deleted", "PASS" if gone else "FAIL", "gone" if gone else f"delete call returned but {TEST_REF} still answers: delete it on the Kaggle website")
        except Exception as ex:
            record("test dataset deleted", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]} -> delete {TEST_REF} on the Kaggle website")
    finish()
