"""
STEP 1 CHECK (read-only). Starts nothing, changes nothing, pushes nothing.

It answers, with evidence, every question we need settled before building the agents:
  1. Do the Kaggle credentials work, and which auth method did they use?
  2. Can we pull the notebook abioduneesuola/robust? Its metadata (GPU, attached datasets) and its SHARD_NUMBER / SMOKE_TEST / OVERWRITE lines.
  3. What is the notebook's latest run status, and what does its latest log say?
  4. Which canary-yo-shard-NN datasets exist, and what does the newest one's state.json say?
  5. Which yo-audio-shard-NN datasets exist (each with files.csv)?
  6. Do the fixed datasets exist (base, manifest, val, init adapter)?
  7. Do the Groq and Cohere keys work, and which models do they offer?

Output: a PASS / FAIL / INFO line for every check, plus step1_report.json and the downloaded evidence in ./step1_out/.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, glob, zipfile, traceback, urllib.request, urllib.error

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

report = {"checks": []}

def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    print(f"[{status}] {name}: {detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)[:1500]}")

def err(e):
    return f"{type(e).__name__}: {str(e)[:400]}"

# ── 0. Credentials present? (values never printed) ────────────────
kaggle_key = os.environ.get("KAGGLE_KEY", "")
groq_key = os.environ.get("GROQ_API_KEY", "")
cohere_key = os.environ.get("COHERE_API_KEY", "")
for n, v in (("KAGGLE_KEY", kaggle_key), ("GROQ_API_KEY", groq_key), ("COHERE_API_KEY", cohere_key)):
    record(f"secret {n} present", "PASS" if v else "FAIL", f"length {len(v)}" if v else "missing")
if not kaggle_key:
    json.dump(report, open("step1_report.json", "w"), indent=2)
    sys.exit("KAGGLE_KEY missing: nothing else can be checked.")

# Offer the key both ways; the Kaggle library tries the new access token first, then the legacy username+key.
os.environ["KAGGLE_API_TOKEN"] = kaggle_key
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER

# ── 1. Kaggle auth ───────────────────────────────────────────────
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    import kaggle as _k
    api = KaggleApi()
    api.authenticate()
    method = api.config_values.get(api.CONFIG_NAME_AUTH_METHOD, "unknown")
    user = api.config_values.get(api.CONFIG_NAME_USER, "unknown")
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL",
           {"username": user, "auth_method": method, "kaggle_lib_version": getattr(_k, "__version__", "unknown")})
except SystemExit:
    record("kaggle auth", "FAIL", "authenticate() exited: no valid credentials")
    json.dump(report, open("step1_report.json", "w"), indent=2)
    sys.exit(1)
except Exception as e:
    record("kaggle auth", "FAIL", err(e))
    json.dump(report, open("step1_report.json", "w"), indent=2)
    sys.exit(1)

# A real API call proves the auth (authenticate() alone may only read config)
try:
    mine = api.kernels_list(mine=True, page_size=50)
    record("kaggle API call (list my notebooks)", "PASS", [getattr(k, "ref", str(k)) for k in (mine or [])])
except Exception as e:
    record("kaggle API call (list my notebooks)", "FAIL", err(e))

# ── 2. Pull the notebook + metadata ──────────────────────────────
nb_dir = f"{OUT}/notebook"
os.makedirs(nb_dir, exist_ok=True)
try:
    api.kernels_pull(NOTEBOOK, path=nb_dir, metadata=True)
    files = sorted(os.listdir(nb_dir))
    record("notebook pull", "PASS" if files else "FAIL", files)
    meta_path = f"{nb_dir}/kernel-metadata.json"
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        record("notebook metadata", "INFO", meta)
        record("notebook GPU enabled", "PASS" if str(meta.get("enable_gpu")).lower() == "true" else "FAIL", str(meta.get("enable_gpu")))
        record("notebook internet enabled", "PASS" if str(meta.get("enable_internet")).lower() == "true" else "FAIL", str(meta.get("enable_internet")))
        record("notebook attached datasets", "INFO", meta.get("dataset_sources", []))
        code_file = meta.get("code_file")
        code_path = f"{nb_dir}/{code_file}" if code_file else None
        if code_path and os.path.exists(code_path):
            raw = open(code_path, encoding="utf-8").read()
            if code_path.endswith(".ipynb"):
                nb = json.loads(raw)
                cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
                src = "\n".join("".join(c.get("source", [])) for c in cells)
                record("notebook code cells", "INFO", f"{len(cells)} code cell(s)")
            else:
                src = raw
            open(f"{OUT}/notebook_source.py", "w", encoding="utf-8").write(src)
            for var in ("SHARD_NUMBER", "SMOKE_TEST", "OVERWRITE"):
                hits = re.findall(rf"^\s*{var}\s*=\s*([^\s#]+)", src, re.M)
                record(f"notebook {var} line", "PASS" if len(hits) == 1 else "FAIL",
                       f"value {hits[0]}" if len(hits) == 1 else f"{len(hits)} assignment lines found: {hits}")
            uses = re.findall(r"KAGGLE_KEY", src)
            record("notebook reads KAGGLE_KEY", "INFO", f"{len(uses)} mention(s)")
        else:
            record("notebook code file", "FAIL", f"code_file={code_file!r} not found in {files}")
    else:
        record("notebook metadata", "FAIL", "kernel-metadata.json not produced by pull")
except Exception as e:
    record("notebook pull", "FAIL", err(e))

# ── 3. Latest run status + log ───────────────────────────────────
try:
    s = api.kernels_status(NOTEBOOK)
    record("notebook latest run status", "INFO", {"status": str(getattr(s, "status", s)), "failure_message": getattr(s, "failure_message", None)})
except Exception as e:
    record("notebook latest run status", "FAIL", err(e))
try:
    log = api.kernels_logs(NOTEBOOK)
    open(f"{OUT}/latest_log.txt", "w", encoding="utf-8").write(log)
    record("notebook latest log", "INFO", f"{len(log)} characters saved to step1_out/latest_log.txt")
    if log:
        print("----- last 40 lines of the latest log -----")
        print("\n".join(log.splitlines()[-40:]))
        print("-------------------------------------------")
except Exception as e:
    record("notebook latest log", "FAIL", err(e))

# ── helpers for datasets ─────────────────────────────────────────
def list_files(ref):
    """Returns (exists, [file names], error_text). Every outcome is reported, nothing is guessed."""
    try:
        r = api.dataset_list_files(ref)   # default page size (20): we only need to know the dataset answers
    except Exception as e:
        return False, [], err(e)
    if r is None:
        return False, [], "empty response"
    if getattr(r, "error_message", None):
        return False, [], r.error_message
    return True, [f.name for f in (r.files or [])], None

def dataset_report(label, refs):
    found, missing = [], {}
    for ref in refs:
        ok, names, e = list_files(ref)
        if ok:
            found.append((ref, names))
        else:
            missing[ref] = e
    return found, missing

# ── 4. Trained shards + newest state.json ────────────────────────
shard_refs = [f"{KAGGLE_USER}/canary-yo-shard-{i:02d}" for i in range(1, N_SHARDS + 1)]
found, missing = dataset_report("trained", shard_refs)
nums = [int(r[0][-2:]) for r in found]
record("trained shard datasets found", "INFO", nums)
if missing:
    record("trained shard datasets missing", "INFO", {"count": len(missing), "distinct errors": sorted(set(missing.values()))})
contiguous = nums == list(range(1, len(nums) + 1))
record("trained shards contiguous from 01", "PASS" if contiguous else "FAIL", nums)
for ref, names in found:
    need = {"state.json", "encoder_top.pt", "head.pt"}
    has = set(os.path.basename(n) for n in names)
    lora = any("lora_adapter" in n for n in names)
    record(f"{ref} contents", "PASS" if need <= has and lora else "FAIL", names)
if found:
    newest = found[-1][0]
    d = f"{OUT}/{newest.split('/')[-1]}"
    os.makedirs(d, exist_ok=True)
    try:
        api.dataset_download_file(newest, "state.json", path=d, force=True, quiet=True)
        for z in glob.glob(f"{d}/*.zip"):
            zipfile.ZipFile(z).extractall(d)
        sp = glob.glob(f"{d}/**/state.json", recursive=True)
        if sp:
            st = json.load(open(sp[0], encoding="utf-8"))
            record(f"{newest} state.json", "INFO", st)
            record("state.json last_shard matches dataset number",
                   "PASS" if st.get("last_shard") == int(newest[-2:]) else "FAIL",
                   f"last_shard={st.get('last_shard')} dataset={newest[-2:]}")
        else:
            record(f"{newest} state.json", "FAIL", f"download produced {os.listdir(d)}")
    except Exception as e:
        record(f"{newest} state.json", "FAIL", err(e))

# ── 5. Audio shards ──────────────────────────────────────────────
audio_refs = [f"{KAGGLE_USER}/yo-audio-shard-{i:02d}" for i in range(1, N_SHARDS + 1)]
afound, amissing = dataset_report("audio", audio_refs)
anums = [int(r[0][-2:]) for r in afound]
record("audio shard datasets found", "PASS" if len(anums) == N_SHARDS else "FAIL", f"{len(anums)}/{N_SHARDS}: {anums}")
if amissing:
    record("audio shard datasets missing", "INFO", {"shards": sorted(int(r[-2:]) for r in amissing), "distinct errors": sorted(set(amissing.values()))})
no_csv = [r for r, names in afound if not any(os.path.basename(n) == "files.csv" for n in names)]
record("audio shards with files.csv in first listing page", "PASS" if not no_csv else "INFO",
       "all" if not no_csv else f"files.csv not in the first listing page of: {no_csv} (may be on a later page; the training script fetches it by name)")

# ── 6. Fixed datasets ────────────────────────────────────────────
for label, ref in FIXED_DATASETS.items():
    ok, names, e = list_files(ref)
    record(f"dataset {label} ({ref})", "PASS" if ok else "FAIL", names[:20] if ok else e)

# ── 7. LLM keys ──────────────────────────────────────────────────
def get_json(url, key):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": "step1-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

if groq_key:
    try:
        j = get_json("https://api.groq.com/openai/v1/models", groq_key)
        record("groq key", "PASS", sorted(m["id"] for m in j.get("data", [])))
    except urllib.error.HTTPError as e:
        record("groq key", "FAIL", f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        record("groq key", "FAIL", err(e))
if cohere_key:
    try:
        j = get_json("https://api.cohere.com/v1/models?endpoint=chat", cohere_key)
        record("cohere key", "PASS", sorted(m["name"] for m in j.get("models", [])))
    except urllib.error.HTTPError as e:
        record("cohere key", "FAIL", f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        record("cohere key", "FAIL", err(e))

# ── Summary ──────────────────────────────────────────────────────
fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
report["failed"] = fails
json.dump(report, open("step1_report.json", "w"), indent=2, ensure_ascii=False, default=str)
print("\n================ SUMMARY ================")
print(f"{len(report['checks'])} checks, {len(fails)} FAIL")
for f in fails:
    print("  FAIL:", f)
sys.exit(1 if fails else 0)
