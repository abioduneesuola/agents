"""
Canary Yoruba — SHARD TRAINING (one shard per run, 65 shards = one full pass over 915 hrs)
==========================================================================================
ONLY CHANGE THIS EACH RUN:  SHARD_NUMBER   (1 for the first run, 2 for the next, ... 65)

What one run does
  1. Downloads yo-audio-shard-NN (audio), yo-val (fixed validation audio), yo-manifest-step05 (text) and, for NN > 1,
     the previous run's output canary-yo-shard-(NN-1). Every download is checked; any problem stops the run with a clear message.
  2. Rebuilds the model exactly as the old script did, then restores EVERYTHING that was trained before:
       decoder LoRA adapter + encoder layers 28-31 + output head (log_softmax).
     (The old script saved only the decoder adapter, so encoder/head training was lost every epoch.)
  3. Trains exactly one pass over this shard's clips. One learning-rate schedule runs across ALL 65 shards.
  4. Validates on the fixed 1,410-clip set (same set every shard, so WER is comparable).
  5. Saves + pushes canary-yo-shard-NN: lora_adapter/, encoder_top.pt, head.pt, state.json (WER history carries over).

SMOKE_TEST = True runs 20 steps on 120 validation clips, checks that save/restore round-trips, and pushes nothing.
Run the smoke test once before the real shard 1.

Version 2 (for runs started by the agent, which get NO Kaggle secrets):
  - The Kaggle key is optional. With a key: unchanged behaviour (downloads if needed, pushes the shard dataset at the end).
    Without a key: only datasets attached as inputs are read, nothing is pushed, and the results are left in /kaggle/working/canary-yo-shard-NN
    as the run's output, for the agent to publish.
  - Downloaded data and the extracted model weights go to /tmp/work on Kaggle (not saved as output); only the small results folder is output.
  - STOP_AFTER_DATA = True stops after the data checks (no model, no GPU needed).
"""

import os, sys, re, json, math, glob, shutil, subprocess, zipfile, time
import pandas as pd

# ═══════════════════════════════════════════════════════════════
SHARD_NUMBER = 2
# ═══════════════════════════════════════════════════════════════
SMOKE_TEST = False
OVERWRITE = False          # True only if you really want to re-run a shard that is already on Kaggle
STOP_AFTER_DATA = False    # True: stop after the data checks (no model loaded, no GPU needed, nothing trained or pushed)

KAGGLE_USER = "abioduneesuola"
INIT_ADAPTER = "abioduneesuola/canary-yo-epoch-25"   # shard 1 starts from this decoder adapter. Set to None for a fresh adapter.
BASE_DATASET = "abioduneesuola/canary-nigerian-base"
MANIFEST_DATASET = "abioduneesuola/yo-manifest-step05"
VAL_DATASET = "abioduneesuola/yo-val"

BATCH_SIZE, GRAD_ACCUM = 4, 4
LORA_R, LORA_ALPHA = 32, 64
LR_MAX, LR_MIN = 1e-4, 1e-6
WARMUP_STEPS = 200          # warm-up at the very start of training (shard 1 only)
SHARD_WARMUP = 20           # short re-warm-up at the start of every run (the optimizer state is not carried over)
TOTAL_TRAIN_CLIPS = 771264  # all 65 shards (from the reconcile step)
N_SHARDS = 65
OLD_VOCAB_SIZE, NEW_VOCAB_SIZE = 16384, 16408
SMOKE_STEPS, SMOKE_VAL_CLIPS = 20, 120
INPUT_ROOT = "/kaggle/input"     # datasets attached to a Kaggle notebook appear here (used first when present)
FILE_WORKERS = 24                # parallel single-file downloads (last-resort route)

EFF_BATCH = BATCH_SIZE * GRAD_ACCUM
TOTAL_STEPS = round(TOTAL_TRAIN_CLIPS / EFF_BATCH)
WORKSPACE = "/workspace" if os.path.isdir("/workspace") else ("/tmp/work" if os.path.isdir("/kaggle/working") else os.getcwd())
os.makedirs(WORKSPACE, exist_ok=True)
OUT_ROOT = "/kaggle/working" if (WORKSPACE == "/tmp/work") else WORKSPACE     # on Kaggle, only this folder is saved as the run's output
DATA = f"{WORKSPACE}/data"
OUT_DIR = f"{OUT_ROOT}/canary-yo-shard-{SHARD_NUMBER:02d}"
SLUG = f"canary-yo-shard-{SHARD_NUMBER:02d}"
REF = f"{KAGGLE_USER}/{SLUG}"

# ── Learning-rate schedule across ALL shards ──────────────────
def lr_at(global_step, local_step=None):
    if global_step < WARMUP_STEPS:
        lr = LR_MAX * (global_step + 1) / WARMUP_STEPS
    else:
        prog = min(1.0, (global_step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS))
        lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * prog))
    if local_step is not None:
        lr *= min(1.0, (local_step + 1) / SHARD_WARMUP)
    return lr

# ── Kaggle helpers (every failure is loud) ────────────────────
def get_key():
    key = os.environ.get("KAGGLE_KEY")
    if not key:
        try:
            from kaggle_secrets import UserSecretsClient
            key = UserSecretsClient().get_secret("KAGGLE_KEY")
        except Exception:
            pass
    return key or None

KEY = get_key()
if KEY:
    os.environ["KAGGLE_API_TOKEN"] = KEY
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    json.dump({"username": KAGGLE_USER, "key": KEY}, open(os.path.expanduser("~/.kaggle/kaggle.json"), "w"))
    os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
    print("Kaggle key found: downloads and pushing to Kaggle are available.")
else:
    print("NO KAGGLE KEY: only datasets attached as inputs can be read, and nothing is pushed to Kaggle. "
          "Results stay in the run's output for the agent to publish.")

def run(args):
    r = subprocess.run(args, capture_output=True, text=True, env={**os.environ})
    text = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not l.startswith("Warning: Looks like you're using an outdated"))
    return r.returncode, text.strip()

def unzip_nested(dest):
    for z in glob.glob(f"{dest}/**/*.zip", recursive=True):
        with zipfile.ZipFile(z) as f:
            f.extractall(os.path.dirname(z))
        os.remove(z)

def _per_file(ref, dest, names):
    """Single-file downloads (this endpoint works with the new API tokens). Parallel, retried, progress printed."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    def one(name):
        out = os.path.join(dest, os.path.dirname(name))
        os.makedirs(out, exist_ok=True)
        target = os.path.join(out, os.path.basename(name))
        if os.path.exists(target) and os.path.getsize(target) > 0:
            return None
        msg = ""
        for attempt in range(3):
            code, msg = run(["kaggle", "datasets", "download", ref, "-f", name, "--path", out, "--unzip"])
            if code == 0 and os.path.exists(target):
                return None
            time.sleep(2 * (attempt + 1))
        return f"{name}: {msg[-120:]}"
    errs, done = [], 0
    with ThreadPoolExecutor(FILE_WORKERS) as ex:
        for fut in as_completed([ex.submit(one, n) for n in names]):
            done += 1
            if fut.result():
                errs.append(fut.result())
            if len(names) > 200 and done % 1000 == 0:
                print(f"    {done}/{len(names)} files")
    if errs:
        raise RuntimeError(f"{len(errs)} of {len(names)} files failed, e.g. {errs[:2]}")

def _kagglehub(ref, dest):
    try:
        import kagglehub
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True)
        import kagglehub
    os.environ.setdefault("KAGGLE_USERNAME", KAGGLE_USER)
    os.environ.setdefault("KAGGLE_KEY", KEY)
    src = kagglehub.dataset_download(ref)
    shutil.copytree(src, dest, dirs_exist_ok=True)

def fetch(ref, files=None, files_from_csv=False):
    """Returns a local folder holding the dataset. Routes, in order:
         0. the dataset is attached as a Kaggle input (no download)
         1. one call per named file  (files=[...])            <- used when the file names are known
         2. whole-dataset CLI download
         3. kagglehub
         4. one call per audio file, names taken from files.csv (files_from_csv=True)
       The route that worked is printed. A completed download is cached."""
    slug = ref.split("/")[-1]
    for d in glob.glob(f"{INPUT_ROOT}/**/{slug}", recursive=True):
        if os.path.isdir(d):
            print(f"  {slug}: using the attached Kaggle input {d}")
            return d
    dest = f"{DATA}/{slug}"
    if os.path.exists(f"{dest}/.complete"):
        return dest
    if not KEY:
        raise RuntimeError(f"{ref} is not attached to this notebook as an input, and there is no Kaggle key to download it.")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    errors = []
    routes = []
    if files:
        routes.append(("single files", lambda: _per_file(ref, dest, files)))
    else:
        routes.append(("whole-dataset CLI", lambda: _cli_bulk(ref, dest)))
        routes.append(("kagglehub", lambda: _kagglehub(ref, dest)))
        if files_from_csv:
            def by_csv():
                _per_file(ref, dest, ["files.csv"])
                keys = pd.read_csv(find_one(dest, "files.csv"), dtype={"key": str})["key"]
                _per_file(ref, dest, [f"audio/{k}.flac" for k in keys])
            routes.append(("one call per audio file (slow)", by_csv))
    for name, fn in routes:
        t0 = time.time()
        try:
            fn()
            unzip_nested(dest)
            open(f"{dest}/.complete", "w").write(name)
            print(f"  {slug}: downloaded via {name} in {time.time()-t0:.0f}s")
            return dest
        except Exception as e:
            errors.append(f"{name}: {str(e)[-200:]}")
            print(f"  {slug}: route '{name}' failed ({str(e)[-120:]}); trying the next one")
    raise RuntimeError(f"Could not download {ref}. Every route failed:\n  " + "\n  ".join(errors))

def _cli_bulk(ref, dest):
    code, out = run(["kaggle", "datasets", "download", ref, "--path", dest, "--unzip"])
    if code != 0:
        raise RuntimeError(out[-200:])

def find_one(dest, base):
    hits = glob.glob(f"{dest}/**/{base}", recursive=True)
    if not hits:
        raise RuntimeError(f"{base} not found under {dest} after download")
    return hits[0]

def dataset_exists(ref):
    return run(["kaggle", "datasets", "files", ref])[0] == 0

# ── Data preparation ──────────────────────────────────────────
def read_manifest():
    d = fetch(MANIFEST_DATASET, files=["manifest_step05.parquet"])
    m = pd.read_parquet(find_one(d, "manifest_step05.parquet"), columns=["key", "answer", "shard", "split", "duration"])
    return m

def build_manifest(audio_dataset, man, split, shard_tar=None, limit=None):
    """Returns (nemo_manifest_path, n_clips). Verifies: files == files.csv == manifest rows, texts present."""
    local_dir = fetch(audio_dataset, files_from_csv=True)
    files = pd.read_csv(find_one(local_dir, "files.csv"), dtype={"key": str})
    idx = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{local_dir}/**/*.flac", recursive=True)}
    exp = man[(man["split"] == split) & ((man["shard"] == shard_tar) if shard_tar else True)]
    if len(idx) != len(files) or set(idx) != set(files["key"]):
        raise RuntimeError(f"{audio_dataset}: {len(idx)} audio files on disk vs {len(files)} rows in files.csv. Re-download it.")
    if set(exp["key"]) != set(files["key"]):
        raise RuntimeError(f"{audio_dataset}: files.csv does not match the manifest ({len(exp)} manifest clips vs {len(files)}).")
    text = exp.set_index("key")["answer"]
    if text.isna().any() or (text.str.strip() == "").any():
        raise RuntimeError(f"{audio_dataset}: empty transcripts found")
    files = files.head(limit) if limit else files
    path = f"{OUT_DIR}/{split}_manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        for _, r in files.iterrows():
            f.write(json.dumps({"audio_filepath": idx[r["key"]], "answer": str(text[r["key"]]).strip(), "duration": float(r["duration"]),
                                "source_lang": "yo", "target_lang": "yo", "pnc": "yes"}, ensure_ascii=False) + "\n")
    return path, len(files)

# ── Previous-run state ────────────────────────────────────────
def load_previous_state():
    prev_ref = f"{KAGGLE_USER}/canary-yo-shard-{SHARD_NUMBER-1:02d}"
    prev_dir = fetch(prev_ref, files=["state.json", "encoder_top.pt", "head.pt",
                                      "lora_adapter/adapter_config.json", "lora_adapter/adapter_model.safetensors"])
    state = json.load(open(find_one(prev_dir, "state.json"), encoding="utf-8"))
    if state["last_shard"] != SHARD_NUMBER - 1:
        raise RuntimeError(f"{prev_ref} says it finished shard {state['last_shard']}, expected {SHARD_NUMBER-1}")
    for f in ("encoder_top.pt", "head.pt", "adapter_model.safetensors", "adapter_config.json"):
        find_one(prev_dir, f)
    adapter_dir = os.path.dirname(find_one(prev_dir, "adapter_config.json"))
    return state, os.path.dirname(find_one(prev_dir, "encoder_top.pt")), adapter_dir

def load_init_adapter():
    if not INIT_ADAPTER:
        return None
    d = fetch(INIT_ADAPTER, files=["lora_adapter/adapter_config.json", "lora_adapter/adapter_model.safetensors"])
    ad = f"{DATA}/init_adapter/lora_adapter"
    os.makedirs(ad, exist_ok=True)
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy(find_one(d, f), f"{ad}/{f}")
    return ad

# ═══════════════════════════════════════════════════════════════
#  Model + training (NeMo parts are copied from the old working script; new parts: restore/save of encoder top + head,
#  global LR schedule, explicit validation)
# ═══════════════════════════════════════════════════════════════
def train_and_save(ctx):
    import tarfile, torch
    import sentencepiece as spm
    from omegaconf import open_dict
    from nemo.collections.asr.models import EncDecMultiTaskModel
    from peft import LoraConfig, get_peft_model, PeftModel
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import Callback

    base = fetch(BASE_DATASET, files=["canary_nigerian_v1.nemo", "canary_nigerian_tokenizer.model"])

    print("\nLoading vanilla Canary-1B-v2...")
    model = EncDecMultiTaskModel.from_pretrained("nvidia/canary-1b-v2").to("cuda")
    device = next(model.parameters()).device

    print("Resizing embeddings 16384 -> 16408...")
    old_emb = model.transf_decoder._embedding.token_embedding
    new_emb = torch.nn.Embedding(NEW_VOCAB_SIZE, old_emb.weight.shape[1]).to(device)
    new_emb.weight.data[:OLD_VOCAB_SIZE] = old_emb.weight.data
    torch.nn.init.normal_(new_emb.weight.data[OLD_VOCAB_SIZE:], mean=0.0, std=0.02)
    model.transf_decoder._embedding.token_embedding = new_emb
    old_proj = model.log_softmax.mlp.layer0
    new_proj = torch.nn.Linear(old_proj.in_features, NEW_VOCAB_SIZE, bias=True).to(device)
    new_proj.weight.data[:OLD_VOCAB_SIZE] = old_proj.weight.data
    torch.nn.init.normal_(new_proj.weight.data[OLD_VOCAB_SIZE:], mean=0.0, std=0.02)
    new_proj.bias.data[:OLD_VOCAB_SIZE] = old_proj.bias.data
    new_proj.bias.data[OLD_VOCAB_SIZE:] = 0.0
    model.log_softmax.mlp.layer0 = new_proj

    weights_path = f"{WORKSPACE}/model_weights.ckpt"
    if not os.path.exists(weights_path):
        with tarfile.open(find_one(base, "canary_nigerian_v1.nemo"), "r") as tar:
            tar.extract("./model_weights.ckpt", path=WORKSPACE)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=False), strict=True)
    print("Patched base weights loaded")

    sp = spm.SentencePieceProcessor()
    sp.Load(find_one(base, "canary_nigerian_tokenizer.model"))
    model.tokenizer.tokenizer = sp

    # Freeze encoder layers 0-27, train 28-31 (the output head stays trainable, as in the old script)
    for p in model.encoder.parameters():
        p.requires_grad = False
    for i in range(28, 32):
        for p in model.encoder.layers[i].parameters():
            p.requires_grad = True

    # Restore encoder top + head from the previous run
    if ctx["prev_dir"]:
        enc = torch.load(f"{ctx['prev_dir']}/encoder_top.pt", map_location=device)
        for i in range(28, 32):
            model.encoder.layers[i].load_state_dict(enc[i])
        model.log_softmax.load_state_dict(torch.load(f"{ctx['prev_dir']}/head.pt", map_location=device))
        print("Restored encoder layers 28-31 and the output head from the previous shard")

    # Decoder LoRA
    if ctx["adapter_dir"]:
        model.transf_decoder = PeftModel.from_pretrained(model.transf_decoder, ctx["adapter_dir"], is_trainable=True)
        print("Restored the decoder LoRA adapter from", ctx["adapter_dir"])
    else:
        names = [n for n, m in model.transf_decoder.named_modules() if isinstance(m, torch.nn.Linear)]
        model.transf_decoder = get_peft_model(model.transf_decoder, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=names, lora_dropout=0.05, bias="none"))
        print("Fresh LoRA adapter initialized")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable/1e6:.1f}M")

    common = {"sample_rate": 16000, "batch_size": BATCH_SIZE, "num_workers": 4, "pin_memory": True, "use_lhotse": True,
              "max_duration": 60.0, "min_duration": 0.5, "pretokenize": False, "text_field": "answer", "lang_field": "target_lang"}
    with open_dict(model.cfg):
        model.cfg.train_ds = {**common, "manifest_filepath": ctx["train_manifest"], "use_bucketing": True, "num_buckets": 10, "shuffle": True}
        # num_workers = 0: with worker processes the validation pass that follows training waited forever for its first batch on Kaggle (run of version 30, verified fix: run of version 32)
        model.cfg.validation_ds = {**common, "manifest_filepath": ctx["val_manifest"], "use_bucketing": False, "shuffle": False, "num_workers": 0}
        model.cfg.optim = {"name": "adamw", "lr": LR_MAX, "betas": [0.9, 0.98], "weight_decay": 0.01}   # no scheduler: our callback sets the LR
    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)

    class ScheduleCallback(Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            lr = lr_at(ctx["global_offset"] + trainer.global_step, trainer.global_step)
            for opt in trainer.optimizers:
                for g in opt.param_groups:
                    g["lr"] = lr

    class WERTracker(Callback):
        def __init__(self):
            self.last = {}
        def on_validation_end(self, trainer, pl_module):
            m = trainer.callback_metrics
            self.last = {k: float(m.get(k, -1)) for k in ("val_wer", "val_loss", "val_bleu")}
            print(f"[validation] {self.last}")

    tracker = WERTracker()
    trainer = Trainer(devices=1, accelerator="gpu", max_steps=ctx["steps"], accumulate_grad_batches=GRAD_ACCUM, precision="16-mixed",
                      log_every_n_steps=10, val_check_interval=10**9, num_sanity_val_steps=0, enable_checkpointing=False,
                      callbacks=[ScheduleCallback(), tracker], default_root_dir=OUT_DIR)
    print(f"\nTraining {ctx['steps']} steps (global steps {ctx['global_offset']}..{ctx['global_offset']+ctx['steps']} of {TOTAL_STEPS})")
    t0 = time.time()
    trainer.fit(model)
    train_minutes = (time.time() - t0) / 60
    trainer.validate(model)

    # Save everything that was trained
    model.transf_decoder.save_pretrained(f"{OUT_DIR}/lora_adapter")
    torch.save({i: model.encoder.layers[i].state_dict() for i in range(28, 32)}, f"{OUT_DIR}/encoder_top.pt")
    torch.save(model.log_softmax.state_dict(), f"{OUT_DIR}/head.pt")

    if SMOKE_TEST:     # round-trip: what was saved must load back identically
        # compare on the CPU: Lightning moves the model back to the CPU when trainer.fit / trainer.validate end
        enc = torch.load(f"{OUT_DIR}/encoder_top.pt", map_location="cpu")
        ok = all(torch.equal(enc[i][k], v.cpu()) for i in range(28, 32) for k, v in model.encoder.layers[i].state_dict().items())
        head = torch.load(f"{OUT_DIR}/head.pt", map_location="cpu")
        ok = ok and all(torch.equal(head[k], v.cpu()) for k, v in model.log_softmax.state_dict().items())
        print(f"[smoke test] save/restore round-trip of encoder layers 28-31 and head: {'PASS' if ok else 'FAIL'}")
        assert ok, "round-trip failed"
    del model
    torch.cuda.empty_cache()
    return {**tracker.last, "train_minutes": round(train_minutes, 1)}

# ── Push ──────────────────────────────────────────────────────
def push(out_dir, ref, slug, title, msg):
    json.dump({"title": title, "id": ref, "licenses": [{"name": "other"}]}, open(f"{out_dir}/dataset-metadata.json", "w"))
    exists = dataset_exists(ref)
    cmd = ["kaggle", "datasets", "version", "-p", out_dir, "-m", msg, "--dir-mode", "zip"] if exists else \
          ["kaggle", "datasets", "create", "-p", out_dir, "--dir-mode", "zip"]
    code, out = run(cmd)
    if code != 0:
        raise RuntimeError("push failed: " + out[-300:])
    for _ in range(90):
        if "ready" in run(["kaggle", "datasets", "status", ref])[1].lower():
            break
        time.sleep(10)
    listing = run(["kaggle", "datasets", "files", ref])[1]        # small dataset: the listing fits on one page
    problems = []
    for name in ("encoder_top.pt", "head.pt", "state.json"):
        m = re.search(rf"^{re.escape(name)}\s+(\d+)", listing, re.M)
        if not m:
            problems.append(f"{name} not listed on Kaggle")
        elif int(m.group(1)) != os.path.getsize(f"{out_dir}/{name}"):
            problems.append(f"{name}: local {os.path.getsize(f'{out_dir}/{name}'):,} vs remote {int(m.group(1)):,}")
    if "lora_adapter" not in listing:
        problems.append("lora_adapter not listed on Kaggle")
    if problems:
        raise RuntimeError("remote check failed: " + "; ".join(problems))

# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
assert 1 <= SHARD_NUMBER <= N_SHARDS
if not SMOKE_TEST and not OVERWRITE:
    if not KEY:
        print("(no Kaggle key: cannot check whether this shard already exists on Kaggle; the agent checks that before starting)")
    elif dataset_exists(REF):
        raise RuntimeError(f"{REF} already exists on Kaggle. Shard {SHARD_NUMBER} was already trained. Set OVERWRITE = True only if you mean to redo it.")
shutil.rmtree(OUT_DIR, ignore_errors=True)
os.makedirs(OUT_DIR)
for _p in sorted({WORKSPACE, OUT_ROOT}):
    _u = shutil.disk_usage(_p)
    print(f"disk {_p}: {_u.free / 1e9:.0f} GB free of {_u.total / 1e9:.0f} GB")
print("attached inputs:", sorted(os.listdir(INPUT_ROOT)) if os.path.isdir(INPUT_ROOT) else "none")

print(f"=== Shard {SHARD_NUMBER}/{N_SHARDS} {'(SMOKE TEST)' if SMOKE_TEST else ''} ===")
man = read_manifest()
tar = f"shard-{SHARD_NUMBER-1:05d}.tar"
train_manifest, n_train = build_manifest(f"{KAGGLE_USER}/yo-audio-shard-{SHARD_NUMBER:02d}", man, "train", tar)
val_manifest, n_val = build_manifest(VAL_DATASET, man, "val", None, limit=SMOKE_VAL_CLIPS if SMOKE_TEST else None)
steps = SMOKE_STEPS if SMOKE_TEST else max(1, round(n_train / EFF_BATCH))

if SHARD_NUMBER == 1:
    state, prev_dir, adapter_dir = {"last_shard": 0, "global_step": 0, "history": []}, None, load_init_adapter()
else:
    state, prev_dir, adapter_dir = load_previous_state()
offset = state["global_step"]
print(f"Train clips: {n_train} | validation clips: {n_val} | steps this run: {steps} | global step offset: {offset}/{TOTAL_STEPS}")
print(f"LR at start {lr_at(offset, 0):.2e} -> end {lr_at(offset + steps):.2e} | resuming from: "
      f"{'previous shard' if prev_dir else ('INIT_ADAPTER ' + str(INIT_ADAPTER) if adapter_dir else 'fresh adapter')}")

if STOP_AFTER_DATA:
    print("\nDATA CHECKS DONE (STOP_AFTER_DATA = True). Model not loaded, nothing trained, nothing pushed.")
else:
    ctx = {"train_manifest": train_manifest, "val_manifest": val_manifest, "steps": steps, "global_offset": offset,
           "prev_dir": prev_dir, "adapter_dir": adapter_dir}
    metrics = _TEST_TRAIN_FN(ctx) if "_TEST_TRAIN_FN" in globals() else train_and_save(ctx)

    state["history"].append({"shard": SHARD_NUMBER, "train_clips": n_train, "steps": steps, "lr_end": lr_at(offset + steps), **metrics})
    state.update({"last_shard": SHARD_NUMBER, "global_step": offset + steps, "total_steps": TOTAL_STEPS})
    json.dump(state, open(f"{OUT_DIR}/state.json", "w"), indent=2)
    print("\nWER history so far:", [(h["shard"], round(h.get("val_wer", -1), 4)) for h in state["history"]])

    if SMOKE_TEST:
        print("\nSMOKE TEST DONE. Nothing was pushed. If the numbers above look sane, set SMOKE_TEST = False and run shard 1.")
    elif not KEY:
        print(f"\nRESULTS SAVED AS RUN OUTPUT in {OUT_DIR}. NOT pushed to Kaggle (no Kaggle key): the agent publishes them as {REF}.")
    else:
        push(OUT_DIR, REF, SLUG, f"Canary Yoruba shard {SHARD_NUMBER:02d}", f"after shard {SHARD_NUMBER}")
        print(f"\nPushed {REF}. Next run: set SHARD_NUMBER = {SHARD_NUMBER + 1}" if SHARD_NUMBER < N_SHARDS else "\nALL 65 SHARDS DONE: one full pass complete.")
