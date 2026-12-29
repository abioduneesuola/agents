"""
SHARD CONTROLLER (the supervisor's hands). One script, three modes, chosen by the environment variable CTL_MODE:
  preflight : READ ONLY. Checks everything a shard run needs and does a dry run of the notebook edit. Nothing is pushed or started.
  start     : preflight, then pushes the edited notebook (GPU, key-less), waits until the run is RUNNING, puts your original notebook back
              (saving while RUNNING does not cancel the run: verified), and writes the run into state/supervisor.json.
  tick      : looks at the run in state/supervisor.json and moves it forward: still queued/running -> nothing; finished -> downloads the output,
              checks it, publishes the dataset canary-yo-p2-shard-NN (pass 2; pass 1 was canary-yo-shard-NN), checks the published files file by file, writes state/history.json.
Other variables: SHARD (1-65), SMOKE (true/false). SMOKE=true trains 20 steps and publishes to a throw-away dataset that is deleted again.
State files (committed back to the repo by the workflow): state/supervisor.json, state/history.json, state/original/ (your notebook as it was before the start).
"""
import os, sys, re, json, time, shutil, difflib, signal, datetime

KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"
N_SHARDS = 65
BASE_DATASET = f"{KAGGLE_USER}/canary-nigerian-base"
MANIFEST_DATASET = f"{KAGGLE_USER}/yo-manifest-step09"          # pass 2: step 5 text with stray accent marks removed
VAL_DATASET = f"{KAGGLE_USER}/yo-val"
TOKENIZER_DATASET = f"{KAGGLE_USER}/canary-yo-tokenizer-v2"      # pass 2: tokenizer with 17 more pieces (the notebook gets no key, so it must be attached)
PASS1_FINAL = f"{KAGGLE_USER}/canary-yo-shard-65"               # pass 2, shard 1 starts from this
SLUG_PREFIX = "canary-yo-p2-shard"                               # pass 2 outputs: canary-yo-p2-shard-01 ... -65
TEST_TARGET_SLUG = "canary-yo-pipeline-test"
COMPARE_KEYS = ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu", "enable_internet",
                "dataset_sources", "kernel_sources", "competition_sources", "model_sources", "docker_image", "machine_shape")
SESSION_TIMEOUT_SECONDS = 11 * 3600          # a real shard run is long; Kaggle's own limit applies
POLL_SECONDS = 30
START_WAIT_MAX_MINUTES = int(os.environ.get("CTL_START_WAIT_MIN", "40"))   # start waits this long for the GPU; after that the tick takes over
READY_MAX_SECONDS = 20 * 60
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
ACTIVE = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}
STATE_DIR = os.environ.get("CTL_STATE_DIR", "state")
STATE_FILE = f"{STATE_DIR}/supervisor.json"
HISTORY_FILE = f"{STATE_DIR}/history.json"
ORIGINAL_DIR = f"{STATE_DIR}/original"
WORK = os.environ.get("CTL_WORK", "/tmp/work/ctl")

MODE = os.environ.get("CTL_MODE", "").strip().lower()
SHARD_ENV = os.environ.get("SHARD", "").strip()
SMOKE = os.environ.get("SMOKE", "true").strip().lower() in ("1", "true", "yes")

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open(f"ctl_{MODE or 'none'}_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

class Stop(Exception):
    pass
def _on_sigterm(signum, frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, _on_sigterm)

def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def load_json(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except FileNotFoundError:
        return default
def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}"
        n /= 1024

# ── Kaggle helpers ─────────────────────────────────────────────
def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def script_cells(nb):
    return [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and re.search(r"^SHARD_NUMBER = \d+", src(c), re.M)]

def pulled(api, folder):
    os.makedirs(folder, exist_ok=True)
    api.kernels_pull(REF, path=folder, metadata=True)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    return meta, json.load(open(f"{folder}/{meta['code_file']}", encoding="utf-8"))

def status_of(api, ref):
    try:
        r = api.kernels_status(ref)
        return str(getattr(r, "status", r)).split(".")[-1].upper(), getattr(r, "failure_message", None) or None, None
    except Exception as e:
        return None, None, f"{type(e).__name__}: {str(e)[:200]}"

def dataset_exists(api, ref):
    try:
        api.dataset_status(ref)
        return True
    except Exception:
        return False

def dataset_has_files(api, ref):
    try:
        r = api.dataset_list_files(ref)
        return r is not None and not getattr(r, "error_message", None) and bool(r.files)
    except Exception:
        return False

def remote_files(api, ref):
    out, token = {}, None
    while True:
        r = api.dataset_list_files(ref, page_token=token, page_size=200)
        for f in r.files:
            out[f.name] = f.total_bytes
        token = getattr(r, "next_page_token", None)
        if not token:
            return out

def local_files(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root).replace("\\", "/")
            if rel != "dataset-metadata.json":
                out[rel] = os.path.getsize(p)
    return out

def wait_ready(api, ref, version):
    """ready AND the expected version number (the status alone can still describe the old version)"""
    t0, last = time.time(), None
    while time.time() - t0 < READY_MAX_SECONDS:
        try:
            last = json.loads(api.dataset_status(ref, format="json"))
        except Exception as ex:
            last = f"{type(ex).__name__}: {str(ex)[:120]}"
        if isinstance(last, dict) and str(last.get("status")).lower() == "ready" and last.get("current_version_number") == version:
            return True, f"ready, version {version}, after {time.time()-t0:.0f} s"
        time.sleep(10)
    return False, f"version {version} not ready after {READY_MAX_SECONDS//60} min; last answer: {last}"

def fetch_state_json(api, ref, tag):
    """downloads state.json of a dataset, returns the parsed dict (raises with a clear message)"""
    d = f"{WORK}/statejson_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    api.dataset_download_file(ref, "state.json", path=d, force=True, quiet=True)
    hits = [os.path.join(dp, f) for dp, _, fs in os.walk(d) for f in fs if f == "state.json"]
    if not hits:
        raise RuntimeError(f"state.json of {ref} not downloaded (found: {os.listdir(d)})")
    return json.load(open(hits[0], encoding="utf-8"))

def inputs_for(shard):
    prev = PASS1_FINAL if shard == 1 else f"{KAGGLE_USER}/{SLUG_PREFIX}-{shard - 1:02d}"
    return [BASE_DATASET, TOKENIZER_DATASET, MANIFEST_DATASET, VAL_DATASET, f"{KAGGLE_USER}/yo-audio-shard-{shard:02d}", prev], prev

def target_slug(shard, smoke):
    return TEST_TARGET_SLUG if smoke else f"{SLUG_PREFIX}-{shard:02d}"

# ── notebook restore ──────────────────────────────────────────
def verify_original(api, tag):
    """pulls the saved notebook and checks cells + ALL settings equal the stored original (state/original)"""
    meta0 = json.load(open(f"{ORIGINAL_DIR}/kernel-metadata.json"))
    nb0 = json.load(open(f"{ORIGINAL_DIR}/{meta0['code_file']}", encoding="utf-8"))
    folder = f"{WORK}/verify_{int(time.time())}"
    meta2, nb2 = pulled(api, folder)
    a = [src(c) for c in nb0["cells"] if c.get("cell_type") == "code"]
    b = [src(c) for c in nb2["cells"] if c.get("cell_type") == "code"]
    diffs = [k for k in COMPARE_KEYS if meta0.get(k) != meta2.get(k)]
    ok = a == b and not diffs
    record(f"original notebook and settings restored and identical ({tag})", "PASS" if ok else "FAIL",
           "identical cells and settings (including the pinned image)" if ok else {"cells_equal": a == b, "settings_that_differ": {k: [meta0.get(k), meta2.get(k)] for k in diffs}})
    return ok

def restore_original(api, tag):
    folder = f"{WORK}/restore"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(ORIGINAL_DIR, folder)
    meta = json.load(open(f"{folder}/kernel-metadata.json"))
    meta["docker_image_pinning_type"] = "original"
    json.dump(meta, open(f"{folder}/kernel-metadata.json", "w"))
    api.kernels_push(folder, no_run=True)
    time.sleep(10)
    return verify_original(api, tag)

def ensure_restored(api, st):
    if st.get("restored"):
        return True
    ok = restore_original(api, "after the run started")
    if ok:
        status, fail, err = status_of(api, st["run_ref"])
        still = status in ("RUNNING", "COMPLETE", "QUEUED")
        record("the run was NOT cancelled by saving the original", "PASS" if still else "FAIL", {"status after the restore": status, "failure_message": fail, "error": err})
        st["restored"] = True
    return ok

# ── prepare: all checks + the edited notebook (nothing pushed) ─
def prepare(api, shard, smoke):
    if not (1 <= shard <= N_SHARDS):
        record("shard number is 1-65", "FAIL", shard)
        raise Stop()
    record("shard number is 1-65", "PASS", f"shard {shard}, smoke test: {smoke}")

    # no run active, no unfinished run in our own state
    st = load_json(STATE_FILE, {"phase": "none"})
    busy = st.get("phase") in ("queued", "running", "complete")
    record("no unfinished run in state/supervisor.json", "FAIL" if busy else "PASS", {"phase": st.get("phase"), "run": st.get("run_ref")})
    if busy:
        raise Stop()
    status, _, err = status_of(api, REF)
    record("no run active on Kaggle (latest saved version)", "FAIL" if status in ACTIVE or err else "PASS", {"status": status, "error": err})
    if status in ACTIVE or err:
        raise Stop()

    # target must not exist yet
    slug = target_slug(shard, smoke)
    target = f"{KAGGLE_USER}/{slug}"
    exists = dataset_exists(api, target)
    record(f"target dataset {slug} does not exist yet", "FAIL" if exists else "PASS",
           f"{target} already exists" + ("; delete the test dataset on the Kaggle website" if smoke else ": this shard was already trained") if exists else "free")
    if exists:
        raise Stop()

    # inputs
    inputs, prev = inputs_for(shard)
    record("datasets to attach", "INFO", inputs)
    missing = [r for r in inputs if not dataset_has_files(api, r)]
    for r in inputs:
        record(f"input exists: {r}", "FAIL" if r in missing else "PASS", "listed" if r not in missing else "not found or empty")
    if missing:
        raise Stop()
    prev_state = {}
    expect_prev = 65 if shard == 1 else shard - 1                    # pass 2: shard 1 starts from the final pass-1 shard (65)
    prev_state = fetch_state_json(api, prev, "prev")
    ok = prev_state.get("last_shard") == expect_prev and (prev_state.get("pass") == 2) == (shard > 1)
    record(f"previous state.json says last_shard {expect_prev}" + (" (pass 2)" if shard > 1 else " (pass 1)"), "PASS" if ok else "FAIL",
           {"last_shard": prev_state.get("last_shard"), "pass": prev_state.get("pass"), "global_step": prev_state.get("global_step")})
    if not ok:
        raise Stop()

    # original notebook + edits
    folder = f"{WORK}/original"
    shutil.rmtree(folder, ignore_errors=True)
    meta, nb = pulled(api, folder)
    record("original pulled", "PASS", {k: meta.get(k) for k in ("id", "enable_gpu", "machine_shape", "docker_image_pinning_type")})
    if not meta.get("enable_gpu"):
        record("GPU is on in the saved notebook", "FAIL", {"enable_gpu": meta.get("enable_gpu")})
        raise Stop()
    if not meta.get("docker_image"):
        record("original has a pinned docker image", "FAIL", "none found: the restore would not be exact")
        raise Stop()
    idx = script_cells(nb)
    record("exactly one cell holds the training script", "PASS" if len(idx) == 1 else "FAIL", f"cells {[i + 1 for i in idx]}")
    if len(idx) != 1:
        raise Stop()
    i = idx[0]
    original_src = src(nb["cells"][i])
    for var in ("SMOKE_TEST", "OVERWRITE", "STOP_AFTER_DATA"):
        found = re.findall(rf"^{var} = (True|False)[ \t]*(?:#.*)?$", original_src, re.M)
        ok = found == ["False"]
        record(f"saved script has {var} = False", "PASS" if ok else "FAIL", found)
        if not ok:
            raise Stop()
    new_src = original_src
    found = re.findall(r"^SHARD_NUMBER = (\d+)[ \t]*(?:#.*)?$", new_src, re.M)
    record("SHARD_NUMBER found exactly once", "PASS" if len(found) == 1 else "FAIL", found)
    if len(found) != 1:
        raise Stop()
    cur = int(found[0])
    exp_removed, exp_added = [], []
    if cur != shard:
        new_src = re.sub(r"^SHARD_NUMBER = \d+[ \t]*(?:#.*)?$", f"SHARD_NUMBER = {shard}", new_src, count=1, flags=re.M)
        exp_removed.append(f"-SHARD_NUMBER = {cur}"); exp_added.append(f"+SHARD_NUMBER = {shard}")
    if smoke:
        new_src = re.sub(r"^SMOKE_TEST = False[ \t]*(?:#.*)?$", "SMOKE_TEST = True", new_src, count=1, flags=re.M)
        exp_removed.append("-SMOKE_TEST = False"); exp_added.append("+SMOKE_TEST = True")
    diff = [l for l in difflib.unified_diff(original_src.splitlines(), new_src.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    ok = sorted(l for l in diff if l[0] == "-") == sorted(exp_removed) and sorted(l for l in diff if l[0] == "+") == sorted(exp_added)
    record("changed script lines (ALL that differ)", "PASS" if ok else "FAIL", diff if diff else "none (the saved script already has this shard number)")
    if not ok:
        raise Stop()

    edited = f"{WORK}/edited"
    shutil.rmtree(edited, ignore_errors=True)
    shutil.copytree(folder, edited)
    nb_edit = json.loads(json.dumps(nb))
    nb_edit["cells"][i]["source"] = new_src
    json.dump(nb_edit, open(f"{edited}/{meta['code_file']}", "w", encoding="utf-8"))
    meta_edit = {k: v for k, v in meta.items() if k != "docker_image"}
    meta_edit["dataset_sources"] = inputs
    meta_edit["docker_image_pinning_type"] = "latest"
    json.dump(meta_edit, open(f"{edited}/kernel-metadata.json", "w"))
    record("edited notebook prepared", "PASS", {"dataset_sources": inputs, "docker_image": "none (latest)", "GPU": "unchanged"})
    return {"edited": edited, "original": folder, "target": target, "inputs": inputs, "prev_state": prev_state}

# ── advance a run ─────────────────────────────────────────────
def advance(api, st):
    """looks at the run once and moves the state forward. Returns True when nothing more can happen right now."""
    status, fail, err = status_of(api, st["run_ref"])
    if err:
        record("run status", "INFO", f"could not read the status ({err}); the next tick tries again")
        return True
    record("run status", "INFO", {"run": st["run_ref"], "status": status})
    if status in ("QUEUED", "NEW_SCRIPT"):
        st["phase"] = "queued"
        return False
    if status == "RUNNING":
        if not ensure_restored(api, st):
            st["phase"] = "failed"; st["note"] = "restore of the original notebook failed"
            raise Stop()
        st["phase"] = "running"
        return False
    if status == "COMPLETE":
        if not ensure_restored(api, st):
            st["phase"] = "failed"; st["note"] = "restore of the original notebook failed"
            raise Stop()
        st["phase"] = "complete"
        handle_complete(api, st)
        return True
    if status in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
        ensure_restored(api, st)
        st["phase"] = "failed"; st["note"] = f"run ended with status {status}: {fail}"
        record("run finished successfully", "FAIL", st["note"])
        save_failure_log(api, st)
        return True
    record("run status", "INFO", f"unknown status {status}; nothing done")
    return True

def save_failure_log(api, st):
    try:
        d = f"{WORK}/failed_output"
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        api.kernels_output(st["run_ref"], path=d, force=True, quiet=True)
        logs = [os.path.join(dp, f) for dp, _, fs in os.walk(d) for f in fs if f.endswith(".log")]
        if logs:
            txt = open(logs[0], encoding="utf-8", errors="replace").read()
            os.makedirs(f"{STATE_DIR}/reports_p2", exist_ok=True)
            open(f"{STATE_DIR}/reports_p2/shard_{st['shard']:02d}_failed_tail.txt", "w", encoding="utf-8").write(txt[-6000:])
            record("failure log tail saved", "INFO", f"{STATE_DIR}/reports_p2/shard_{st['shard']:02d}_failed_tail.txt")
    except Exception as ex:
        record("failure log tail saved", "INFO", f"not possible: {type(ex).__name__}: {str(ex)[:200]}")

def handle_complete(api, st):
    shard, smoke = st["shard"], st["smoke"]
    base = f"{SLUG_PREFIX}-{shard:02d}"
    out = f"{WORK}/run_output"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    api.kernels_output(st["run_ref"], path=out, force=True, quiet=True)
    stage_src = f"{out}/{base}"
    if not os.path.isdir(stage_src):
        record("run output folder found", "FAIL", f"{stage_src} missing; found: {os.listdir(out)}")
        st["phase"] = "failed"; st["note"] = "run output folder missing"
        raise Stop()
    files = local_files(stage_src)
    record("run output downloaded", "PASS", f"{len(files)} files, {human(sum(files.values()))}")
    need = ["state.json", "encoder_top.pt", "head.pt"]
    miss = [n for n in need if n not in files] + (["lora_adapter/adapter_config.json"] if "lora_adapter/adapter_config.json" not in files else []) \
           + ([] if any(n.startswith("lora_adapter/adapter_model") for n in files) else ["lora_adapter/adapter_model.*"])
    record("needed files are in the output", "FAIL" if miss else "PASS", miss if miss else need + ["lora_adapter/adapter_config.json", "lora_adapter/adapter_model.*"])
    if miss:
        st["phase"] = "failed"; st["note"] = f"missing in output: {miss}"
        raise Stop()
    s = json.load(open(f"{stage_src}/state.json", encoding="utf-8"))
    ok = s.get("last_shard") == shard
    record("state.json last_shard is this shard", "PASS" if ok else "FAIL", {"got": s.get("last_shard"), "expected": shard})
    prev_step = st.get("prev_global_step", 0)
    ok2 = isinstance(s.get("global_step"), int) and s["global_step"] > prev_step
    record("state.json global_step grew", "PASS" if ok2 else "FAIL", {"previous": prev_step, "now": s.get("global_step")})
    if not (ok and ok2):
        st["phase"] = "failed"; st["note"] = "state.json check failed"
        raise Stop()
    hist = (s.get("history") or [{}])[-1]
    log_ok = True
    logs = [os.path.join(dp, f) for dp, _, fs in os.walk(out) for f in fs if f.endswith(".log")]
    if logs:
        txt = open(logs[0], encoding="utf-8", errors="replace").read()
        log_ok = "Traceback (most recent call last)" not in txt
        record("no Traceback in the run log", "PASS" if log_ok else "FAIL", "none" if log_ok else "found")
        os.makedirs(f"{STATE_DIR}/reports_p2", exist_ok=True)
        open(f"{STATE_DIR}/reports_p2/shard_{shard:02d}{'_smoke' if smoke else ''}_log_tail.txt", "w", encoding="utf-8").write(txt[-6000:])
    else:
        record("run log found", "INFO", "no .log file in the output")
    if not log_ok:
        st["phase"] = "failed"; st["note"] = "Traceback in the run log"
        raise Stop()

    # publish
    target = st["target_ref"]
    slug = target.split("/")[1]
    stage = f"{WORK}/upload"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(stage_src, stage)
    json.dump({"title": slug.replace("-", " "), "id": target, "licenses": [{"name": "other"}]}, open(f"{stage}/dataset-metadata.json", "w"))
    expect = local_files(stage)
    already = dataset_exists(api, target)
    if already:
        remote = remote_files(api, target)
        same = remote == expect
        record("target dataset already exists", "PASS" if same else "FAIL",
               "all files equal: an earlier tick already published it" if same else f"{target} exists with DIFFERENT files: not touching it")
        if not same:
            st["phase"] = "failed"; st["note"] = f"{target} exists with different files"
            raise Stop()
    else:
        t0 = time.time()
        resp = api.dataset_create_new(stage, public=False, quiet=True, convert_to_csv=False, dir_mode="zip")
        err = getattr(resp, "error", None)
        record("dataset created (private)", "FAIL" if err else "PASS", f"error: {err}" if err else f"{target} in {time.time()-t0:.0f} s")
        if err:
            st["phase"] = "failed"; st["note"] = f"create failed: {err}"
            raise Stop()
        ok, msg = wait_ready(api, target, 1)
        record("published dataset is ready", "PASS" if ok else "FAIL", msg)
        if not ok:
            st["phase"] = "failed"; st["note"] = "published dataset not ready"
            raise Stop()
        remote = remote_files(api, target)
        only_l = sorted(set(expect) - set(remote)); only_r = sorted(set(remote) - set(expect))
        diff = {n: [expect[n], remote[n]] for n in expect if n in remote and expect[n] != remote[n]}
        good = not only_l and not only_r and not diff
        record("published files equal the local files", "PASS" if good else "FAIL",
               f"{len(expect)} files, all names and sizes equal" if good else {"missing": only_l, "unexpected": only_r, "size differs": diff})
        if not good:
            st["phase"] = "failed"; st["note"] = "published files differ from the local files"
            raise Stop()
    st["phase"] = "published"
    st["published_utc"] = now()
    st["result"] = {k: hist.get(k) for k in ("train_clips", "steps", "val_wer", "val_loss", "val_bleu", "train_minutes")}
    st["result"]["global_step"] = s.get("global_step")
    record("RESULT", "INFO", st["result"])
    if smoke:
        try:
            api.dataset_delete(KAGGLE_USER, slug, no_confirm=True)
            time.sleep(5)
            gone = not dataset_exists(api, target)
            record("throw-away test dataset deleted", "PASS" if gone else "FAIL", "gone" if gone else f"still answers: delete {target} on the Kaggle website")
        except Exception as ex:
            record("throw-away test dataset deleted", "FAIL", f"{type(ex).__name__}: {str(ex)[:300]} -> delete {target} on the Kaggle website")
    h = load_json(HISTORY_FILE, [])
    h.append({"shard": shard, "smoke": smoke, "run_ref": st["run_ref"], "started_utc": st.get("started_utc"), "published_utc": st["published_utc"],
              "target": target, "result": st["result"]})
    save_json(HISTORY_FILE, h)

# ── main ──────────────────────────────────────────────────────
def main():
    if MODE not in ("preflight", "start", "tick"):
        record("CTL_MODE is preflight, start or tick", "FAIL", repr(MODE))
        finish()
    key = os.environ.get("KAGGLE_KEY", "")
    record("secret KAGGLE_KEY present", "PASS" if key else "FAIL", f"length {len(key)}" if key else "missing")
    if not key:
        finish()
    os.environ["KAGGLE_API_TOKEN"] = key
    os.environ["KAGGLE_USERNAME"] = KAGGLE_USER
    os.makedirs(WORK, exist_ok=True)
    st = load_json(STATE_FILE, {"phase": "none"})
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        record("kaggle auth", "PASS", f"username {KAGGLE_USER}")
        record("mode", "INFO", {"mode": MODE, "shard": SHARD_ENV or None, "smoke": SMOKE, "phase in state file": st.get("phase")})

        if MODE in ("preflight", "start"):
            if not SHARD_ENV.isdigit():
                record("SHARD is a number", "FAIL", repr(SHARD_ENV))
                raise Stop()
            shard = int(SHARD_ENV)
            p = prepare(api, shard, SMOKE)
            if MODE == "preflight":
                record("PREFLIGHT OK: nothing was pushed or started", "PASS", f"shard {shard}")
                return
            # keep the original for later restores
            shutil.rmtree(ORIGINAL_DIR, ignore_errors=True)
            shutil.copytree(p["original"], ORIGINAL_DIR)
            st = {"phase": "none", "shard": shard, "smoke": SMOKE, "target_ref": p["target"], "restored": False,
                  "prev_global_step": p["prev_state"].get("global_step", 0) if shard > 1 else 0, "started_utc": now()}
            resp = api.kernels_push(p["edited"], timeout=str(SESSION_TIMEOUT_SECONDS), no_run=False)
            info = {"version_number": getattr(resp, "version_number", None), "error": getattr(resp, "error", None),
                    "invalid_dataset_sources": list(getattr(resp, "invalid_dataset_sources", []) or [])}
            ok = bool(info["version_number"]) and not info["error"] and not info["invalid_dataset_sources"]
            record("push + run started", "PASS" if ok else "FAIL", info)
            if not ok:
                # the edited notebook may or may not be saved: put the original back
                restore_original(api, "after a failed push")
                raise Stop()
            st["run_ref"] = f"{REF}/{info['version_number']}"
            st["phase"] = "queued"
            save_json(STATE_FILE, st)
            t0 = time.time()
            while time.time() - t0 < START_WAIT_MAX_MINUTES * 60:
                time.sleep(POLL_SECONDS)
                done = advance(api, st)
                save_json(STATE_FILE, st)
                if st.get("restored") or st["phase"] in ("failed", "published"):
                    break
            if not st.get("restored") and st["phase"] not in ("failed", "published"):
                record("run is still queued", "INFO", f"after {START_WAIT_MAX_MINUTES} min; the next tick restores the notebook when the run is RUNNING")
        else:
            if st.get("phase") in ("none", "published", "failed"):
                record("nothing to do", "INFO", {"phase": st.get("phase"), "note": st.get("note")})
                return
            advance(api, st)
    except Stop:
        pass
    except KeyboardInterrupt:
        record("script interrupted", "FAIL", "cancelled; the state file keeps the last known step")
    except Exception as ex:
        record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:500]}")
    finally:
        if MODE in ("start", "tick") and st.get("run_ref"):
            st["updated_utc"] = now()
            save_json(STATE_FILE, st)
            record("state saved", "INFO", {k: st.get(k) for k in ("phase", "shard", "smoke", "run_ref", "restored", "note")})
        finish()

main()
