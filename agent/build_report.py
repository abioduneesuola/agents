"""
BUILD REPORT: makes report_out/data.json, the only thing the supervisor publishes to the public report repo.
It is built ONLY from state/supervisor.json and state/history.json. No keys, no audio, no file paths, no dataset names are copied.
Usage: python agent/build_report.py [state_dir] [out_dir]
"""
import os, sys, json, shutil, datetime

STATE = sys.argv[1] if len(sys.argv) > 1 else "state"
OUT = sys.argv[2] if len(sys.argv) > 2 else "report_out"
TOTAL_SHARDS, TOTAL_STEPS = 65, 48204
CURRENT_KEYS = ("phase", "shard", "smoke", "started_utc", "published_utc", "note")
RESULT_KEYS = ("train_clips", "steps", "val_wer", "val_loss", "val_bleu", "train_minutes", "global_step")

def load(name, default):
    try:
        return json.load(open(os.path.join(STATE, name), encoding="utf-8"))
    except FileNotFoundError:
        return default

sup = load("supervisor.json", {"phase": "none"})
hist = load("history.json", [])
data = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "total_shards": TOTAL_SHARDS, "total_steps": TOTAL_STEPS,
    "current": {k: sup.get(k) for k in CURRENT_KEYS},
    "history": [{"shard": h.get("shard"), "smoke": bool(h.get("smoke")), "started_utc": h.get("started_utc"), "published_utc": h.get("published_utc"),
                 "result": {k: (h.get("result") or {}).get(k) for k in RESULT_KEYS}} for h in hist],
}
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
json.dump(data, open(os.path.join(OUT, "data.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"report built in {OUT}: {len(data['history'])} history entries, phase {data['current']['phase']}")
