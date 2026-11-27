"""
CHECK: is the saved notebook abioduneesuola/robust clean and ready for the agents? (read-only)

Pulls the SAVED version of the notebook from Kaggle and verifies, line by line:
  - exactly 4 code cells, in this order: bitsandbytes install, nemo install, torchao install, training script
  - nemo is installed BEFORE torchao (otherwise nemo downgrades torchao and training fails)
  - the training script cell has exactly one SHARD_NUMBER line, one SMOKE_TEST line, one OVERWRITE line
  - SMOKE_TEST = False and OVERWRITE = False
  - the script is identical (apart from the SHARD_NUMBER value) to version 3 of the training script (notebook/train_shard.py)
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, time, hashlib

OUT = os.path.abspath("check_notebook_out")
os.makedirs(OUT, exist_ok=True)
KAGGLE_USER = "abioduneesuola"
NOTEBOOK = f"{KAGGLE_USER}/robust"
# sha256 of the pasted training script after normalising: the SHARD_NUMBER value replaced by N, trailing spaces and blank end lines removed
EXPECTED_SCRIPT_SHA256 = "eccfe876f6d05fbf1c93dcbc6380537c0e580948205c4bbe837bb6b228957136"
EXPECTED_SCRIPT_LINES = 455

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:2500]}")
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("check_notebook_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    time.sleep(1.5)
    api.kernels_pull(NOTEBOOK, path=OUT, metadata=True)
    meta = json.load(open(f"{OUT}/kernel-metadata.json"))
    record("notebook pull", "PASS", {k: meta.get(k) for k in ("id", "code_file", "enable_gpu", "enable_internet", "machine_shape")})
    nb = json.load(open(f"{OUT}/{meta['code_file']}", encoding="utf-8"))
except BaseException as e:
    record("kaggle auth / notebook pull", "FAIL", f"{type(e).__name__}: {str(e)[:300]}")
    finish()

cells = ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]
# Cells may start with a label comment such as "#Cell 3". Remove exactly that one line before checking, and say so.
labels = []
for i, c in enumerate(cells):
    first, _, rest = c.partition("\n")
    if re.fullmatch(r"#\s*Cell\s*\d+\s*", first):
        labels.append(first.strip())
        cells[i] = rest
record("label comment lines removed before checking", "INFO", labels)
for i, c in enumerate(cells, 1):
    open(f"{OUT}/cell_{i:02d}.txt", "w", encoding="utf-8").write(c)
record("code cell count", "PASS" if len(cells) == 4 else "FAIL", f"{len(cells)} code cells (expected 4)")
for i, c in enumerate(cells, 1):
    first = [l for l in c.splitlines() if l.strip()][:2]
    record(f"cell {i}", "INFO", {"lines": len(c.splitlines()), "first_lines": first})

if len(cells) == 4:
    c1, c2, c3, c4 = cells
    record("cell 1 is the bitsandbytes install", "PASS" if "bitsandbytes" in c1 and c1.lstrip().startswith(("pip", "!pip", "%pip")) else "FAIL", c1.strip()[:120])
    record("cell 2 is the nemo install", "PASS" if "nemo_toolkit" in c2 and "pip install" in c2 else "FAIL", c2.strip()[:120])
    record("cell 3 is torchao==0.17.0", "PASS" if "torchao==0.17.0" in c3 else "FAIL", c3.strip()[:120])
    record("nemo is installed before torchao", "PASS" if "nemo_toolkit" in c2 and "torchao" in c3 else "FAIL", "cell 2 then cell 3")
    # In an automated run the notebook is executed as plain notebook code: a bare "pip install ..." is a SyntaxError there.
    # (In the editor it only works through IPython's "automagic".) It must be "%pip install ..." or "!pip install ...".
    bare = []
    for n, c in enumerate((c1, c2, c3), 1):
        for line in c.splitlines():
            if re.match(r"\s*pip\s", line):
                bare.append(f"cell {n}: {line.strip()[:80]}")
    record("install cells use %pip / !pip (no bare 'pip install')", "PASS" if not bare else "FAIL", bare or "ok")
    unquoted = re.search(r"bitsandbytes\s*>=", c1) and not re.search(r"""[\"']bitsandbytes\s*>=[^\"']*[\"']""", c1)
    record("cell 1 version spec is quoted", "FAIL" if unquoted else "PASS",
           "bitsandbytes>=... without quotes: the shell reads '>' as a redirect (installs the latest version and creates a file named '=0.46.1'). Use \"bitsandbytes>=0.46.1\" in quotes." if unquoted else "ok")

    vals = {}
    patterns = {"SHARD_NUMBER": r"\d+", "SMOKE_TEST": r"True|False", "OVERWRITE": r"True|False", "STOP_AFTER_DATA": r"True|False"}
    for var, pat in patterns.items():
        # a real assignment: starts at column 0, "VAR = value", optional comment. (The docstring sentence "SMOKE_TEST = True runs 20 steps" does not match.)
        hits = re.findall(rf"^{var} = ({pat})[ \t]*(?:#.*)?$", c4, re.M)
        vals[var] = hits
        record(f"cell 4 has exactly one '{var} = ...' line", "PASS" if len(hits) == 1 else "FAIL", hits)
    record("SMOKE_TEST is False", "PASS" if vals["SMOKE_TEST"] == ["False"] else "FAIL", vals["SMOKE_TEST"])
    record("OVERWRITE is False", "PASS" if vals["OVERWRITE"] == ["False"] else "FAIL", vals["OVERWRITE"])
    record("STOP_AFTER_DATA is False", "PASS" if vals["STOP_AFTER_DATA"] == ["False"] else "FAIL", vals["STOP_AFTER_DATA"])
    record("SHARD_NUMBER value in the saved notebook", "INFO", vals["SHARD_NUMBER"])

    norm = re.sub(r"^SHARD_NUMBER\s*=\s*\d+", "SHARD_NUMBER = N", c4, flags=re.M)
    norm = "\n".join(l.rstrip() for l in norm.strip().splitlines())
    h = hashlib.sha256(norm.encode()).hexdigest()
    record("cell 4 line count", "PASS" if len(norm.splitlines()) == EXPECTED_SCRIPT_LINES else "FAIL", f"{len(norm.splitlines())} lines (expected {EXPECTED_SCRIPT_LINES})")
    record("cell 4 identical to the pasted script", "PASS" if h == EXPECTED_SCRIPT_SHA256 else "FAIL", f"sha256 {h}")

finish()
