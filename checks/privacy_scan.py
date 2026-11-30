"""
PRIVACY SCAN (read only): checks the repo BEFORE it is made public. It reads the files AND the whole change history.
  1. Looks for the exact values of the secrets this job can see (KAGGLE_KEY, GROQ_API_KEY, COHERE_API_KEY) anywhere in the files or the history.
  2. Looks for things that look like keys or tokens (github_pat_..., ghp_..., gsk_..., "api_key = <long value>", "Authorization: Bearer ...").
  3. Lists the files that hold transcript sentences ("WER reference:" / "WER predicted:"), in the files and in the history.
  4. Lists the files that mention your Kaggle username, and every tracked file with its size.
IT NEVER PRINTS A MATCHED TEXT: only the kind of finding, the file name and the short commit id.
"""
import os, re, sys, json, subprocess

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:3000]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("privacy_scan_report.json", "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n================ SUMMARY ================\n{len(report['checks'])} checks, {len(fails)} FAIL")
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1 if fails else 0)

def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True, errors="replace")
    return r.returncode, r.stdout

SECRET_NAMES = ["KAGGLE_KEY", "GROQ_API_KEY", "COHERE_API_KEY", "REPORT_TOKEN"]
secrets = {n: os.environ.get(n, "") for n in SECRET_NAMES}
PATTERNS = {
    "GitHub token": re.compile(r"(github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{30,})"),
    "Groq key": re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    "Kaggle token": re.compile(r"KGAT_[A-Za-z0-9]{10,}"),
    "key/token assigned a long value": re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*[\"']?(?!\$\{)(?!os\.environ)[A-Za-z0-9_\-]{20,}"),
    "Authorization header": re.compile(r"(?i)authorization\s*[:=]\s*[\"']?(bearer|basic|token)\s+[A-Za-z0-9_\-\.]{12,}"),
    "token inside a URL": re.compile(r"https?://[^/\s:@]+:[^/\s@{$]{8,}@"),
}

# make the history complete
code, out = git("rev-parse", "--is-shallow-repository")
if out.strip() == "true":
    code, _ = git("fetch", "--unshallow", "--quiet")
    record("full history fetched", "PASS" if code == 0 else "FAIL", "ok" if code == 0 else "could not fetch the whole history")
code, out = git("rev-list", "--all", "--count")
record("commits in the history", "INFO", out.strip())
code, files = git("ls-files")
files = [f for f in files.splitlines() if f]
record("tracked files now", "INFO", len(files))

# 1. exact secret values: working tree + history (pickaxe prints commit ids and file names only)
for name, val in secrets.items():
    if len(val) < 8:
        record(f"exact value of {name}", "INFO", "not available to this job: skipped (the pattern scan below still covers it)")
        continue
    hits_now = []
    for f in files:
        try:
            if val in open(f, encoding="utf-8", errors="replace").read():
                hits_now.append(f)
        except Exception:
            pass
    code, out = git("log", "--all", "--format=COMMIT %h", "--name-only", "-S", val)
    hist = [l for l in out.splitlines() if l.strip()]
    ok = not hits_now and not hist
    record(f"exact value of {name} not in files or history", "PASS" if ok else "FAIL", "not found" if ok else {"in files": hits_now, "in history (commit/file lines)": hist[:20]})

# 2. patterns: files now + every added line in the history
found = {}
def scan_text(label, text):
    for pname, rx in PATTERNS.items():
        if rx.search(text):
            found.setdefault(pname, set()).add(label)
for f in files:
    try:
        scan_text(f"file {f}", open(f, encoding="utf-8", errors="replace").read())
    except Exception:
        pass
code, hist = git("log", "--all", "-p", "--format=COMMIT %h", "--no-color")
cur_commit, cur_file, buf = "?", "?", []
def flush():
    if buf:
        scan_text(f"history {cur_commit}:{cur_file}", "\n".join(buf)); buf.clear()
for line in hist.splitlines():
    if line.startswith("COMMIT "):
        flush(); cur_commit = line[7:]
    elif line.startswith("+++ "):
        flush(); cur_file = line[6:] if line.startswith("+++ b/") else line[4:]
    elif line.startswith("+") and not line.startswith("+++"):
        buf.append(line[1:])
flush()
record("no key-like text in files or history", "PASS" if not found else "FAIL", "none found" if not found else {k: sorted(v)[:15] for k, v in found.items()})

# 3. transcript sentences
sent_now = [f for f in files if os.path.isfile(f) and ("WER reference:" in open(f, encoding="utf-8", errors="replace").read() or "WER predicted:" in open(f, encoding="utf-8", errors="replace").read())]
record("files that hold transcript sentences now", "INFO", sent_now if sent_now else "none")
code, out = git("log", "--all", "--format=COMMIT %h", "--name-only", "-S", "WER reference:")
record("commits/files that ever held transcript sentences", "INFO", [l for l in out.splitlines() if l.strip()][:30] or "none")

# 4. username + file list
user_files = []
for f in files:
    try:
        if "abioduneesuola" in open(f, encoding="utf-8", errors="replace").read():
            user_files.append(f)
    except Exception:
        pass
record("files that mention your Kaggle username", "INFO", user_files)
record("every tracked file (size)", "INFO", [f"{f} ({os.path.getsize(f)} B)" for f in files if os.path.isfile(f)])
finish()
