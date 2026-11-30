"""
PUBLISH REPORT: builds data.json from state/ and pushes it to the public report repo, ONLY when the content changed
(the "generated_utc" time stamp alone does not count as a change). The token is read from the environment variable REPORT_TOKEN
and is never printed. Checks after the push: the file on the remote equals the file we built.
Environment: REPORT_TOKEN (required), REPORT_REPO (default abioduneesuola/agents-report), REPORT_REPO_URL (test only: replaces the GitHub address).
"""
import os, sys, json, shutil, subprocess

REPO = os.environ.get("REPORT_REPO", "abioduneesuola/agents-report")
TOKEN = os.environ.get("REPORT_TOKEN", "")
URL = os.environ.get("REPORT_REPO_URL") or f"https://x-access-token:{TOKEN}@github.com/{REPO}.git"
WORK = "/tmp/work/report_repo"
HERE = os.path.dirname(os.path.abspath(__file__))
fails = []

def say(status, name, detail=""):
    print(f"[{status}] {name}: {detail}", flush=True)
    if status == "FAIL":
        fails.append(name)

def scrub(t):
    return t.replace(TOKEN, "***") if TOKEN else t

def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.returncode, scrub((r.stdout + r.stderr).strip())

def strip(d):
    d = dict(d); d.pop("generated_utc", None); return d

def main():
    if not TOKEN and not os.environ.get("REPORT_REPO_URL"):
        say("FAIL", "secret REPORT_TOKEN present", "missing")
        return
    say("PASS", "secret REPORT_TOKEN present", f"length {len(TOKEN)}" if TOKEN else "test mode")
    code, out = run([sys.executable, os.path.join(HERE, "build_report.py"), "state", "report_out"])
    say("PASS" if code == 0 else "FAIL", "data.json built", out[-300:])
    if code != 0:
        return
    new = json.load(open("report_out/data.json", encoding="utf-8"))
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.dirname(WORK), exist_ok=True)
    code, out = run(["git", "clone", "--depth", "1", URL, WORK])
    say("PASS" if code == 0 else "FAIL", "report repo cloned", "ok" if code == 0 else out[-300:])
    if code != 0:
        return
    target = f"{WORK}/data.json"
    if os.path.exists(target):
        old = json.load(open(target, encoding="utf-8"))
        if strip(old) == strip(new):
            say("PASS", "report data unchanged", "nothing to publish")
            return
    shutil.copy("report_out/data.json", target)
    for cmd in (["git", "config", "user.name", "supervisor"], ["git", "config", "user.email", "supervisor@users.noreply.github.com"],
                ["git", "add", "data.json"], ["git", "commit", "-m", "report data"]):
        code, out = run(cmd, WORK)
        if code != 0:
            say("FAIL", " ".join(cmd[:2]), out[-300:]); return
    code, out = run(["git", "push"], WORK)
    say("PASS" if code == 0 else "FAIL", "pushed to the report repo", "ok" if code == 0 else out[-300:])
    if code != 0:
        return
    check = "/tmp/work/report_check"
    shutil.rmtree(check, ignore_errors=True)
    code, out = run(["git", "clone", "--depth", "1", URL, check])
    same = code == 0 and open(f"{check}/data.json", "rb").read() == open("report_out/data.json", "rb").read()
    say("PASS" if same else "FAIL", "remote data.json equals the built file", "identical" if same else out[-200:])

main()
sys.exit(1 if fails else 0)
