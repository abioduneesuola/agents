"""
LOOP DRIVER: trains shard after shard with no schedule needed. It uses shard_ctl.py for every step (start / tick), so every check stays the same.
  - If a run is already queued/running/finished-but-unpublished (state/supervisor.json), it waits for it and publishes it first.
  - Then, for each next shard (highest published real shard + 1, up to LOOP_LAST_SHARD): start, wait, check, publish. Then the next one.
  - It STOPS (and says why) when: a shard fails (it never retries by itself), the last shard is done, or the pause file says so.
  - EXCEPTION, Kaggle's weekly GPU quota: when Kaggle refuses to start a run because the quota is used up, the loop does NOT stop. It waits
    LOOP_QUOTA_RETRY_MIN minutes (default 60) and tries the same shard again, for as long as it takes (handing over to fresh jobs when needed).
  - PAUSE: edit state/control.json in the repo and set {"paused": true}. The loop looks at it before starting every shard (a shard already running finishes and is published first).
  - GitHub stops a job after 6 h, so near the time limit the driver starts a fresh job for itself (gh workflow run) and exits. The running Kaggle run is never touched.
After every published shard it saves the state to the repo and updates the public report.
Environment: KAGGLE_KEY, GH_TOKEN (for the chained job), LOOP_LAST_SHARD (default 65). Test-only: LOOP_CTL, LOOP_GIT=0, LOOP_PUBLISH=0, LOOP_GH, LOOP_BUDGET_MIN, LOOP_POLL_SECONDS.
"""
import os, re, sys, json, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CTL = os.environ.get("LOOP_CTL") or os.path.join(HERE, "shard_ctl.py")
STATE_DIR = os.environ.get("CTL_STATE_DIR", "state")
STATE_FILE = f"{STATE_DIR}/supervisor.json"
HISTORY_FILE = f"{STATE_DIR}/history.json"
CONTROL_FILE = f"{STATE_DIR}/control.json"
LAST_SHARD = int(os.environ.get("LOOP_LAST_SHARD", "65") or "65")
BUDGET_MIN = float(os.environ.get("LOOP_BUDGET_MIN", "330"))       # the job is stopped by GitHub at 360 min
NEW_SHARD_NEEDS_MIN = float(os.environ.get("LOOP_NEW_SHARD_NEEDS_MIN", "100"))   # do not start a shard in this job if less time than this is left
POLL_SECONDS = float(os.environ.get("LOOP_POLL_SECONDS", "120"))
QUOTA_RETRY_MIN = float(os.environ.get("LOOP_QUOTA_RETRY_MIN", "60"))
QUOTA_RX = re.compile(r"(?i)gpu quota|quota.{0,40}(reached|exceeded|used)")
USE_GIT = os.environ.get("LOOP_GIT", "1") != "0"
USE_PUBLISH = os.environ.get("LOOP_PUBLISH", "1") != "0"
GH = os.environ.get("LOOP_GH", "gh")
T0 = time.time()
fails = []

def say(status, name, detail=""):
    print(f"[{status}] {name}: {detail}", flush=True)
    if status == "FAIL":
        fails.append(name)

def load_json(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except FileNotFoundError:
        return default

def elapsed_min():
    return (time.time() - T0) / 60

def run_ctl(mode, shard=None):
    """runs shard_ctl.py, shows its output live, returns (exit code, all the text)"""
    env = dict(os.environ, CTL_MODE=mode, SHARD=str(shard or ""), SMOKE="false")
    p = subprocess.Popen([sys.executable, CTL], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    p.wait()
    return p.returncode, "".join(lines)

def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()

def save_state(tag):
    """commits state/ to the repo and updates the public report (never stops the loop if this fails: it says so)"""
    if USE_GIT:
        git("config", "user.name", "supervisor"); git("config", "user.email", "supervisor@users.noreply.github.com")
        git("add", "-A", STATE_DIR)
        if git("diff", "--cached", "--quiet")[0] != 0:
            c, out = git("commit", "-m", f"supervisor state ({tag})")
            c2, out2 = git("pull", "--rebase")
            c3, out3 = git("push")
            say("PASS" if c == 0 and c2 == 0 and c3 == 0 else "FAIL", "state saved to the repo", tag if c3 == 0 else (out + out2 + out3)[-300:])
    if USE_PUBLISH:
        rc = subprocess.run([sys.executable, os.path.join(HERE, "publish_report.py")]).returncode
        if rc != 0:
            say("FAIL", "public report updated", f"publish_report.py exit {rc}")

def paused():
    """reads state/control.json from the newest commit on GitHub (the job's own checkout is a snapshot)"""
    text = None
    if USE_GIT:
        git("fetch", "--quiet", "origin")
        c, out = git("show", f"origin/main:{CONTROL_FILE}")
        text = out if c == 0 else None
    else:
        try:
            text = open(CONTROL_FILE, encoding="utf-8").read()
        except FileNotFoundError:
            text = None
    if not text:
        return False
    try:
        return bool(json.loads(text).get("paused"))
    except Exception:
        say("FAIL", "control.json is valid JSON", "could not read it: the loop stops to be safe")
        return True

def next_shard():
    real = [h["shard"] for h in load_json(HISTORY_FILE, []) if not h.get("smoke") and isinstance(h.get("shard"), int)]
    return (max(real) + 1) if real else None

def chain(reason):
    c = subprocess.run([GH, "workflow", "run", "supervisor.yml", "-f", "mode=loop", "-f", "shard=0", "-f", "smoke=false", "-f", f"last_shard={LAST_SHARD}"],
                       capture_output=True, text=True)
    ok = c.returncode == 0
    say("PASS" if ok else "FAIL", "fresh job started to continue the loop", reason if ok else f"{(c.stdout + c.stderr)[-300:]} -> start the loop again by hand: mode loop")
    return ok

def wait_for_run():
    """returns 'published', 'failed' (or 'none'), or 'time' (job time almost used up)"""
    while True:
        st = load_json(STATE_FILE, {"phase": "none"})
        if st.get("phase") in ("published", "failed", "none"):
            return st.get("phase")
        if elapsed_min() > BUDGET_MIN:
            return "time"
        time.sleep(POLL_SECONDS)
        run_ctl("tick")

def main():
    say("INFO", "loop started", {"last shard": LAST_SHARD, "job time budget (min)": BUDGET_MIN})
    while True:
        if paused():
            say("INFO", "PAUSED by state/control.json", "set \"paused\" to false (or delete the file) and start the loop again")
            return
        st = load_json(STATE_FILE, {"phase": "none"})
        phase = st.get("phase", "none")
        if phase == "failed":
            say("FAIL", "the last run failed: the loop stops and does not retry", {"shard": st.get("shard"), "note": st.get("note")})
            return
        if phase in ("queued", "running", "complete"):
            say("INFO", "waiting for the run in state/supervisor.json", {"shard": st.get("shard"), "run": st.get("run_ref"), "phase": phase})
            run_ctl("tick")                      # one look right away
            res = wait_for_run()
            save_state(f"shard {st.get('shard')} {res}")
            if res == "time":
                chain("job time almost used up, the run keeps going on Kaggle")
                return
            if res == "failed":
                say("FAIL", "the run failed: the loop stops and does not retry", {"shard": st.get("shard"), "note": load_json(STATE_FILE, {}).get("note")})
                return
            continue
        # phase none / published: start the next real shard
        nxt = next_shard()
        if nxt is None:
            say("FAIL", "no finished real shard in state/history.json", "cannot tell which shard is next: start the first shard by hand (mode start)")
            return
        if nxt > LAST_SHARD:
            say("PASS", "ALL DONE", f"shard {LAST_SHARD} is published")
            return
        if BUDGET_MIN - elapsed_min() < NEW_SHARD_NEEDS_MIN:
            chain(f"not enough job time left to start shard {nxt}")
            return
        say("INFO", "starting the next shard", nxt)
        rc, text = run_ctl("start", nxt)
        st2 = load_json(STATE_FILE, {"phase": "none"})
        started = st2.get("phase") in ("queued", "running", "complete", "published") and st2.get("shard") == nxt
        if rc != 0 and not started and QUOTA_RX.search(text) and "push + run started" in text:
            # Kaggle refused the run because the weekly GPU quota is used up (the original notebook was put back by shard_ctl)
            if elapsed_min() + QUOTA_RETRY_MIN > BUDGET_MIN:
                chain(f"waiting for Kaggle's weekly GPU quota to reset (shard {nxt} is next)")
                return
            say("INFO", "Kaggle's weekly GPU quota is used up", f"waiting {QUOTA_RETRY_MIN:g} min, then trying shard {nxt} again")
            waited = 0.0
            while waited < QUOTA_RETRY_MIN:
                chunk = min(5.0, QUOTA_RETRY_MIN - waited)
                time.sleep(chunk * 60)
                waited += chunk
                if paused():
                    say("INFO", "PAUSED by state/control.json", "while waiting for the GPU quota")
                    return
            continue
        if rc != 0 or not started:
            say("FAIL", f"shard {nxt} did not start: the loop stops", {"exit": rc, "phase": st2.get("phase"), "note": st2.get("note")})
            save_state(f"shard {nxt} start failed")
            return
        save_state(f"shard {nxt} started")

main()
sys.exit(1 if fails else 0)
