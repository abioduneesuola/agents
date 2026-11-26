"""
SHOW SETTINGS: READ-ONLY. Prints (1) every setting of the saved notebook abioduneesuola/robust exactly as Kaggle returns it,
and (2) the names of all settings the installed Kaggle API library can send when saving a notebook (so we know what is possible),
and the library versions. Starts nothing, saves nothing, changes nothing.
Secrets are read from the environment and never printed.
"""
import os, sys, re, json, shutil

OUT = os.path.abspath("show_settings_out")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/pulled")
KAGGLE_USER = "abioduneesuola"
REF = f"{KAGGLE_USER}/robust"

report = {"checks": []}
def record(name, status, detail):
    report["checks"].append({"check": name, "status": status, "detail": detail})
    shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
    print(f"[{status}] {name}: {shown[:3500]}", flush=True)
def finish():
    fails = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    report["failed"] = fails
    json.dump(report, open("show_settings_report.json", "w"), indent=2, ensure_ascii=False, default=str)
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
    from importlib.metadata import version
    for pkg in ("kaggle", "kagglesdk"):
        try:
            record(f"library version: {pkg}", "INFO", version(pkg))
        except Exception as ex:
            record(f"library version: {pkg}", "INFO", f"not found ({type(ex).__name__})")

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    record("kaggle auth", "PASS" if user == KAGGLE_USER else "FAIL", f"username {user}")
    if user != KAGGLE_USER:
        finish()

    api.kernels_pull(REF, path=f"{OUT}/pulled", metadata=True)
    meta = json.load(open(f"{OUT}/pulled/kernel-metadata.json"))
    record("saved notebook: ALL settings returned by Kaggle", "INFO", meta)

    # what can the library send when saving a notebook?
    found = False
    for modname in ("kagglesdk.kernels.types.kernels_api_service",):
        try:
            mod = __import__(modname, fromlist=["x"])
            cls = getattr(mod, "ApiSaveKernelRequest", None)
            if cls is None:
                record(f"settings the library can send ({modname})", "INFO", "class ApiSaveKernelRequest not found")
                continue
            names = sorted(n for n in dir(cls) if not n.startswith("_") and isinstance(getattr(cls, n), property))
            record("settings the library can send when saving a notebook (ApiSaveKernelRequest)", "INFO", names)
            found = True
        except Exception as ex:
            record(f"settings the library can send ({modname})", "INFO", f"{type(ex).__name__}: {str(ex)[:200]}")
    if not found:
        record("settings list", "INFO", "could not read the list of settings from the library")
except SystemExit:
    raise
except BaseException as ex:
    record("unexpected error", "FAIL", f"{type(ex).__name__}: {str(ex)[:400]}")
finally:
    finish()
