"""
STEP 1 CHECK (read-only), version 2. Starts nothing, changes nothing, pushes nothing.

Changes from version 1 (based on the first real run):
  - Kaggle answered "429 Too Many Requests" because v1 asked about 130+ datasets one by one.
    v2 lists ALL your datasets in a few paged calls, waits between calls, and retries politely on 429.
  - The notebook has 10 code cells, so v2 shows each cell's first lines and which cell sets SHARD_NUMBER / SMOKE_TEST / OVERWRITE.
  - A 404 on "latest run status / log" is reported as INFO with the raw error (it is checked for real in step 2).

Output: PASS / FAIL / INFO lines, step1_report.json, and the evidence in ./step1_out/.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, glob, time, zipfile, urllib.request, urllib.error

OUT = os.path.abspath("step1_out")
os.makedirs(OUT, exist_ok=True)

KAGGLE_USER = "abioduneesuola"
NOTEBOOK = f"{KAGGLE_USER}/robust"
N_SHARDS = 65
FIXED_DATASETS = {
    "base": f"{KAGGLE_USER}/canary-nigerian-base",
    "manifest": f"{KAGGLE_USER}/yo-manifest-step05",
    "val": f"{KAGGLE_USER}/yo-val",
    "init_adapter": f"{KAGGLE_USER}/canary-yo-epoch-25",
}
PAUSE = 1.5            # seconds between Kaggle calls
RETRIES_429 = 5        # waits 15, 30, 45, 60, 75 s on "Too Many Requests"

report = {"checks": []}

def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:3000]}")

def err(e):
    return f"{type(e).__name__}: {str(e)[:400]}"

def save_and_exit(code):
    report["failed"] = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    json.dump(report, open("step1_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    sys.exit(code)

def kcall(fn, *a, **k):
    """One Kaggle call: pause first, retry only on 429, raise anything else unchanged."""
    for attempt in range(RETRIES_429 + 1):
        time.sleep(PAUSE)
        try:
            return fn(*a, **k)
        except Exception as e:
            if "429" in str(e) and attempt < RETRIES_429:
                wait = 15 * (attempt + 1)
                print(f"    (Kaggle said 429 Too Many Requests; waiting {wait}s, retry {attempt + 1}/{RETRIES_429})")
                time.sleep(wait)
                continue
            raise

# ── 0. Credentials present? (values never printed) ────────────────
kaggle_key = os.environ.get("KAGGLE_KEY", "")
groq_key = os.environ.get("GROQ_API_KEY", "")
cohere_key = os.environ.get("COHERE_API_KEY", "")
for n, v in (("KAGGLE_KEY", kaggle_key), ("GROQ_API_KEY", groq_key), ("COHERE_API_KEY", cohere_key)):
    record(f"secret {n} present", "PASS" if v else "FAIL", f"length {len(v)}" if v else "missing")
if not kaggle_key:
    save_and_exit(1)
os.environ["KAGGLE_API_TOKEN"] = kaggle_key
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER

# ── 1. Kaggle auth ───────────────────────────────────────────────
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    import kaggle as _k
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER, "unknown")
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL",
           {"username": user, "auth_method": api.config_values.get(api.CONFIG_NAME_AUTH_METHOD, "unknown"),
            "kaggle_lib_version": getattr(_k, "__version__", "unknown")})
except BaseException as e:
    record("kaggle auth", "FAIL", err(e))
    save_and_exit(1)

# ── 2. Notebook: pull, metadata, cell map ────────────────────────
nb_dir = f"{OUT}/notebook"
os.makedirs(nb_dir, exist_ok=True)
try:
    kcall(api.kernels_pull, NOTEBOOK, path=nb_dir, metadata=True)
    files = sorted(os.listdir(nb_dir))
    record("notebook pull", "PASS" if files else "FAIL", files)
    meta = json.load(open(f"{nb_dir}/kernel-metadata.json"))
    record("notebook metadata", "INFO", {k: meta.get(k) for k in ("id", "title", "code_file", "kernel_type", "is_private",
                                                                  "enable_gpu", "enable_internet", "machine_shape", "dataset_sources")})
    record("notebook GPU enabled", "PASS" if str(meta.get("enable_gpu")).lower() == "true" else "FAIL", str(meta.get("enable_gpu")))
    record("notebook internet enabled", "PASS" if str(meta.get("enable_internet")).lower() == "true" else "FAIL", str(meta.get("enable_internet")))
    nb = json.load(open(f"{nb_dir}/{meta['code_file']}", encoding="utf-8"))
    cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    cell_map = []
    for i, c in enumerate(cells, 1):
        src = "".join(c.get("source", []))
        open(f"{OUT}/cell_{i:02d}.py", "w", encoding="utf-8").write(src)
        first = [l for l in src.splitlines() if l.strip()][:3]
        found = {}
        for var in ("SHARD_NUMBER", "SMOKE_TEST", "OVERWRITE"):
            hits = re.findall(rf"^\s*{var}\s*=\s*([^\s#]+)", src, re.M)
            if hits:
                found[var] = hits
        cell_map.append({"cell": i, "lines": len(src.splitlines()), "first_lines": first, "sets": found})
    record("notebook code cells", "INFO", f"{len(cells)} code cells; each saved as step1_out/cell_NN.py")
    for cm in cell_map:
        record(f"cell {cm['cell']:02d}", "INFO", cm)
    shard_cells = [cm["cell"] for cm in cell_map if "SHARD_NUMBER" in cm["sets"]]
    record("cells that set SHARD_NUMBER", "INFO", shard_cells)
except Exception as e:
    record("notebook pull / cell map", "FAIL", err(e))

# ── 3. Latest saved run (status + log) ───────────────────────────
for label, fn in (("notebook latest saved-run status", api.kernels_status), ("notebook latest saved-run log", api.kernels_logs)):
    try:
        r = kcall(fn, NOTEBOOK)
        if isinstance(r, str):
            open(f"{OUT}/latest_log.txt", "w", encoding="utf-8").write(r)
            record(label, "INFO", f"{len(r)} characters saved to step1_out/latest_log.txt")
        else:
            record(label, "INFO", {"status": str(getattr(r, "status", r)), "failure_message": getattr(r, "failure_message", None)})
    except Exception as e:
        record(label, "INFO", f"no answer: {err(e)}")

# ── 4. All my datasets, in a few paged calls ─────────────────────
mine, page = [], 1
try:
    while True:
        batch = kcall(api.dataset_list, mine=True, page=page) or []
        refs = [d.ref for d in batch if d is not None]
        if not refs:
            break
        mine += refs
        page += 1
        if page > 100:
            raise RuntimeError("more than 100 pages; stopping to be safe")
    record("my datasets listed", "PASS", f"{len(mine)} datasets over {page - 1} page(s)")
    open(f"{OUT}/my_datasets.txt", "w").write("\n".join(sorted(mine)))
except Exception as e:
    record("my datasets listed", "FAIL", err(e))
mine_set = set(mine)

trained = [i for i in range(1, N_SHARDS + 1) if f"{KAGGLE_USER}/canary-yo-shard-{i:02d}" in mine_set]
record("trained shard datasets (canary-yo-shard-NN)", "INFO", trained)
record("trained shards contiguous from 01", "PASS" if trained == list(range(1, len(trained) + 1)) else "FAIL", trained)
audio = [i for i in range(1, N_SHARDS + 1) if f"{KAGGLE_USER}/yo-audio-shard-{i:02d}" in mine_set]
record("audio shard datasets (yo-audio-shard-NN)", "PASS" if len(audio) == N_SHARDS else "FAIL",
       f"{len(audio)}/{N_SHARDS}; missing: {[i for i in range(1, N_SHARDS + 1) if i not in audio]}")
for label, ref in FIXED_DATASETS.items():
    record(f"dataset {label} ({ref})", "PASS" if ref in mine_set else "FAIL", "listed" if ref in mine_set else "not in my datasets")
other = sorted(r for r in mine if re.search(r"canary|yo-", r) and not re.search(r"canary-yo-shard-\d\d$|yo-audio-shard-\d\d$", r))
record("other canary / yo datasets (for reference)", "INFO", other)

# ── 5. Newest trained shard: contents + state.json ───────────────
if trained:
    newest = f"{KAGGLE_USER}/canary-yo-shard-{trained[-1]:02d}"
    try:
        r = kcall(api.dataset_list_files, newest)
        names = [f.name for f in (r.files or [])]
        has = {os.path.basename(n) for n in names}
        ok = {"state.json", "encoder_top.pt", "head.pt"} <= has and any("lora_adapter" in n for n in names)
        record(f"{newest} contents", "PASS" if ok else "FAIL", names)
    except Exception as e:
        record(f"{newest} contents", "FAIL", err(e))
    d = f"{OUT}/{newest.split('/')[-1]}"
    os.makedirs(d, exist_ok=True)
    try:
        kcall(api.dataset_download_file, newest, "state.json", path=d, force=True, quiet=True)
        for z in glob.glob(f"{d}/*.zip"):
            zipfile.ZipFile(z).extractall(d)
        st = json.load(open(glob.glob(f"{d}/**/state.json", recursive=True)[0], encoding="utf-8"))
        record(f"{newest} state.json", "INFO", st)
        record("state.json last_shard matches dataset number", "PASS" if st.get("last_shard") == trained[-1] else "FAIL",
               f"last_shard={st.get('last_shard')} dataset={trained[-1]:02d}")
    except Exception as e:
        record(f"{newest} state.json", "FAIL", err(e))

# ── 6. LLM keys ──────────────────────────────────────────────────
def get_json(url, key):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": "step1-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())
for label, key, url, pick in (("groq key", groq_key, "https://api.groq.com/openai/v1/models", lambda j: sorted(m["id"] for m in j.get("data", []))),
                              ("cohere key", cohere_key, "https://api.cohere.com/v1/models?endpoint=chat", lambda j: sorted(m["name"] for m in j.get("models", [])))):
    if not key:
        continue
    try:
        record(label, "PASS", pick(get_json(url, key)))
    except urllib.error.HTTPError as e:
        record(label, "FAIL", f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        record(label, "FAIL", err(e))

# ── Summary ──────────────────────────────────────────────────────
fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
print("\n================ SUMMARY ================")
print(f"{len(report['checks'])} checks, {len(fails)} FAIL")
for f in fails:
    print("  FAIL:", f)
save_and_exit(1 if fails else 0)
