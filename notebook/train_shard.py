"""
Canary Yoruba — PASS 2 (one shard per run, 65 runs = a second full pass over the 915 hrs)
=========================================================================================
ONLY CHANGE THIS EACH RUN:  SHARD_NUMBER   (1 for the first run, 2 for the next, ... 65)

What changed from pass 1
  - Run 1 starts from the FINAL pass-1 model (canary-yo-shard-65): decoder adapter + encoder layers 28-31 + output head.
  - Runs 2..65 resume from the previous pass-2 run (canary-yo-p2-shard-NN-1).
  - Outputs are pushed as canary-yo-p2-shard-NN, so nothing from pass 1 is overwritten.
  - A NEW learning-rate schedule for pass 2: short warm-up to LR_MAX = 5e-5 (half the pass-1 peak), then cosine down to 1e-6 over the 65 runs.
  - TOKENIZER v2: canary-yo-tokenizer-v2 adds 15+ pieces (capital Ẹ̀ Ẹ́ Ọ̀ Ọ́, ǹ Ǹ Ò ḿ, quotes, ; ( ) & +) that the old tokenizer turned into the
    unknown token in 9.5% of the clips. Old ids are unchanged. The embedding and the output head get extra rows for the new pieces
    (fixed-seed init, so every run builds identical rows); pass-1 weights are copied into the first 16,408 rows.
  - The text manifest is yo-manifest-step09 (step 5 text with a few stray accent marks removed).
Everything else (audio, validation set, batch size, LoRA, model rebuild, save/restore) is unchanged.

What one run does
  1. Downloads yo-audio-shard-NN (audio), yo-val (fixed validation audio), yo-manifest-step05 (text) and the previous model state.
     Every download is checked; any problem stops the run with a clear message.
  2. Rebuilds the model, then restores everything trained before (decoder LoRA adapter + encoder layers 28-31 + output head).
  3. Trains exactly one pass over this shard's clips.
  4. Validates on the fixed 1,410-clip set (same set as pass 1, so WER is comparable).
  5. Saves + pushes canary-yo-p2-shard-NN: lora_adapter/, encoder_top.pt, head.pt, state.json.

SMOKE_TEST = True runs 20 steps on 120 validation clips, checks that save/restore round-trips, and pushes nothing.
"""

import os, sys, re, json, math, glob, shutil, subprocess, zipfile, time
import pandas as pd
import faulthandler, traceback
faulthandler.enable(file=sys.stderr, all_threads=True)      # a hard crash (segfault, killed worker) now prints where it happened

def mem(tag):
    """One line of memory use, so a silent death can be traced to running out of RAM or GPU memory."""
    try:
        import psutil, torch
        vm = psutil.virtual_memory()
        gpu = " | ".join(f"gpu{i} free {torch.cuda.mem_get_info(i)[0]/2**30:.1f}/{torch.cuda.mem_get_info(i)[1]/2**30:.1f} GB" for i in range(torch.cuda.device_count()))
        print(f"[mem {tag}] RAM used {vm.used/2**30:.1f}/{vm.total/2**30:.1f} GB | {gpu}", flush=True)
    except Exception as e:
        print(f"[mem {tag}] unavailable: {e}", flush=True)

# ═══════════════════════════════════════════════════════════════
SHARD_NUMBER = 1
# ═══════════════════════════════════════════════════════════════
SMOKE_TEST = False
OVERWRITE = False          # True only if you really want to re-run a shard that is already on Kaggle
STOP_AFTER_DATA = False    # True: stop after the data checks (no model loaded, no GPU needed, nothing trained or pushed)

KAGGLE_USER = "abioduneesuola"
PASS1_FINAL = "canary-yo-shard-65"                   # run 1 of pass 2 starts from this (adapter + encoder top + head)
PASS1_LAST_SHARD = 65
SLUG_PREFIX = "canary-yo-p2-shard"                   # pass-2 outputs: canary-yo-p2-shard-01 ... -65
BASE_DATASET = "abioduneesuola/canary-nigerian-base"
MANIFEST_DATASET = "abioduneesuola/yo-manifest-step09"
MANIFEST_FILE = "manifest_step09.parquet"
TOKENIZER_DATASET = "abioduneesuola/canary-yo-tokenizer-v2"
TOKENIZER_FILE = "canary_nigerian_tokenizer_v2.model"
EMB_SEED = 1234                  # new embedding / head rows are drawn from this seed, so every run creates the same rows
VAL_DATASET = "abioduneesuola/yo-val"

BATCH_SIZE, GRAD_ACCUM = 4, 4
LORA_R, LORA_ALPHA = 32, 64
LR_MAX, LR_MIN = 5e-5, 1e-6      # pass 1 used a 1e-4 peak
WARMUP_STEPS = 200          # warm-up at the very start of pass 2 (run 1 only)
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
OUT_DIR = f"{OUT_ROOT}/{SLUG_PREFIX}-{SHARD_NUMBER:02d}"
SLUG = f"{SLUG_PREFIX}-{SHARD_NUMBER:02d}"
REF = f"{KAGGLE_USER}/{SLUG}"

# ── Learning-rate schedule across ALL 65 runs of pass 2 ──────────────────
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

def _file_ok(path):
    """A downloaded file counts only if it is non-empty and, for parquet, starts and ends with PAR1 (catches cut-off downloads)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    if path.endswith(".parquet"):
        with open(path, "rb") as f:
            head = f.read(4); f.seek(-4, 2); tail = f.read(4)
        return head == b"PAR1" and tail == b"PAR1"
    return True

def _per_file(ref, dest, names):
    """Single-file downloads (this endpoint works with the new API tokens). Parallel, retried, progress printed."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    def one(name):
        out = os.path.join(dest, os.path.dirname(name))
        os.makedirs(out, exist_ok=True)
        target = os.path.join(out, os.path.basename(name))
        if _file_ok(target):
            return None
        if os.path.exists(target):
            os.remove(target)                      # a cut-off or empty copy from an earlier attempt: download it again
        msg = ""
        for attempt in range(3):
            code, msg = run(["kaggle", "datasets", "download", ref, "-f", name, "--path", out, "--unzip"])
            if code == 0 and _file_ok(target):
                return None
            if os.path.exists(target) and not _file_ok(target):
                os.remove(target)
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
    have_all = all(os.path.exists(os.path.join(dest, f)) for f in files) if files else True   # a cached folder only counts if every requested file is there
    if os.path.exists(f"{dest}/.complete") and have_all:
        return dest
    if not KEY:
        raise RuntimeError(f"{ref} is not attached to this notebook as an input, and there is no Kaggle key to download it.")
    if not files:
        shutil.rmtree(dest, ignore_errors=True)       # whole-dataset routes start clean; single-file routes keep what is already downloaded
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
    d = fetch(MANIFEST_DATASET, files=[MANIFEST_FILE])
    path = find_one(d, MANIFEST_FILE)
    if not _file_ok(path):                         # stale or cut-off cached copy: delete the cache and download again
        print(f"  manifest at {path} is not a complete parquet file ({os.path.getsize(path):,} bytes): downloading it again")
        shutil.rmtree(d, ignore_errors=True)
        d = fetch(MANIFEST_DATASET, files=[MANIFEST_FILE])
        path = find_one(d, MANIFEST_FILE)
        if not _file_ok(path):
            raise RuntimeError(f"{MANIFEST_DATASET}/{MANIFEST_FILE} is still not a complete parquet file ({os.path.getsize(path):,} bytes, expected 103,877,483). Re-push it with push_to_kaggle.py.")
    m = pd.read_parquet(path, columns=["key", "answer", "shard", "split", "duration"])
    print(f"  manifest: {len(m):,} rows, {os.path.getsize(path):,} bytes")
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
    """Run 1: the final pass-1 model. Runs 2..65: the previous pass-2 run. Returns (state, dir with encoder_top/head, adapter dir)."""
    if SHARD_NUMBER == 1:
        prev_ref, expect = f"{KAGGLE_USER}/{PASS1_FINAL}", PASS1_LAST_SHARD
    else:
        prev_ref, expect = f"{KAGGLE_USER}/{SLUG_PREFIX}-{SHARD_NUMBER-1:02d}", SHARD_NUMBER - 1
    prev_dir = fetch(prev_ref, files=["state.json", "encoder_top.pt", "head.pt",
                                      "lora_adapter/adapter_config.json", "lora_adapter/adapter_model.safetensors"])
    state = json.load(open(find_one(prev_dir, "state.json"), encoding="utf-8"))
    if state["last_shard"] != expect:
        raise RuntimeError(f"{prev_ref} says it finished shard {state['last_shard']}, expected {expect}")
    for f in ("encoder_top.pt", "head.pt", "adapter_model.safetensors", "adapter_config.json"):
        find_one(prev_dir, f)
    adapter_dir = os.path.dirname(find_one(prev_dir, "adapter_config.json"))
    if SHARD_NUMBER == 1:     # new pass: fresh step counter and history, remember where it started
        state = {"last_shard": 0, "global_step": 0, "history": [], "pass": 2, "init_from": prev_ref,
                 "pass1_final_val_wer": state["history"][-1].get("val_wer") if state.get("history") else None}
    return state, os.path.dirname(find_one(prev_dir, "encoder_top.pt")), adapter_dir

# ═══════════════════════════════════════════════════════════════
#  Model + training (NeMo parts are copied from the old working script; new parts: restore/save of encoder top + head,
#  global LR schedule, explicit validation)
# ═══════════════════════════════════════════════════════════════
def run_validation(model):
    """NeMo's own validation step on every validation clip, without Lightning's trainer.
    WER = total word errors / total reference words, the same number the trainer reported in pass 1."""
    import torch
    dl = model.val_dataloader()
    model.cuda().eval()
    num = den = 0.0
    bleu, loss = [], []
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for i, batch in enumerate(dl):
            batch = model.transfer_batch_to_device(batch, torch.device("cuda:0"), 0)
            res = model.validation_pass(batch, i, 0)
            num += float(res["val_wer_num"]); den += float(res["val_wer_denom"])
            if "val_bleu" in res: bleu.append(float(res["val_bleu"]))
            if "val_loss" in res: loss.append(float(res["val_loss"]))
            if i % 5 == 0:
                print(f"  validation batch {i + 1}: running WER {num / max(den, 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {"val_wer": num / max(den, 1.0), "val_loss": sum(loss) / len(loss) if loss else -1.0, "val_bleu": sum(bleu) / len(bleu) if bleu else -1.0}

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

    tok = fetch(TOKENIZER_DATASET, files=[TOKENIZER_FILE])
    sp = spm.SentencePieceProcessor()
    sp.Load(find_one(tok, TOKENIZER_FILE))
    V2 = sp.get_piece_size()
    assert V2 > NEW_VOCAB_SIZE, f"tokenizer v2 has {V2} pieces, expected more than {NEW_VOCAB_SIZE}"
    if ctx.get("prev_vocab") and ctx["prev_vocab"] != V2:
        raise RuntimeError(f"previous run used a vocabulary of {ctx['prev_vocab']} but tokenizer v2 has {V2}")
    k = V2 - NEW_VOCAB_SIZE
    print(f"Extending the vocabulary {NEW_VOCAB_SIZE} -> {V2} (+{k} pieces)")
    g = torch.Generator().manual_seed(EMB_SEED)
    emb = model.transf_decoder._embedding.token_embedding
    ext_emb = torch.nn.Embedding(V2, emb.weight.shape[1]).to(device)
    ext_emb.weight.data[:NEW_VOCAB_SIZE] = emb.weight.data
    ext_emb.weight.data[NEW_VOCAB_SIZE:] = (torch.randn(k, emb.weight.shape[1], generator=g) * 0.02).to(device)
    model.transf_decoder._embedding.token_embedding = ext_emb
    proj = model.log_softmax.mlp.layer0
    ext_proj = torch.nn.Linear(proj.in_features, V2, bias=True).to(device)
    ext_proj.weight.data[:NEW_VOCAB_SIZE] = proj.weight.data
    ext_proj.weight.data[NEW_VOCAB_SIZE:] = (torch.randn(k, proj.in_features, generator=g) * 0.02).to(device)
    ext_proj.bias.data[:NEW_VOCAB_SIZE] = proj.bias.data
    ext_proj.bias.data[NEW_VOCAB_SIZE:] = 0.0
    model.log_softmax.mlp.layer0 = ext_proj
    model.tokenizer.tokenizer = sp

    def load_padded(module, saved):
        """Copy saved tensors into the first rows of the (possibly larger) module tensors."""
        cur = module.state_dict()
        assert set(saved) == set(cur), f"keys differ: {set(saved) ^ set(cur)}"
        for name, v in saved.items():
            t = cur[name]
            assert v.shape[0] <= t.shape[0] and v.shape[1:] == t.shape[1:], f"{name}: saved {tuple(v.shape)} vs model {tuple(t.shape)}"
            t[: v.shape[0]] = v.to(t.device)
        module.load_state_dict(cur)

    # Freeze encoder layers 0-27, train 28-31 (the output head stays trainable, as in the old script)
    for p in model.encoder.parameters():
        p.requires_grad = False
    for i in range(28, 32):
        for p in model.encoder.layers[i].parameters():
            p.requires_grad = True

    # Restore encoder top + head from the previous run (always present in pass 2)
    if ctx["prev_dir"]:
        enc = torch.load(f"{ctx['prev_dir']}/encoder_top.pt", map_location=device)
        for i in range(28, 32):
            model.encoder.layers[i].load_state_dict(enc[i])
        head_saved = torch.load(f"{ctx['prev_dir']}/head.pt", map_location=device)
        load_padded(model.log_softmax, head_saved)      # pass-1 head has 16,408 rows; later runs have all V2 rows
        n_rows = next(iter(head_saved.values())).shape[0]
        print(f"Output head restored: {n_rows} saved rows copied into {V2}" + (f", {V2 - n_rows} new rows keep their initial values" if V2 > n_rows else ""))
        print("Restored encoder layers 28-31 and the output head from the previous run")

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
        model.cfg.validation_ds = {**common, "manifest_filepath": ctx["val_manifest"], "use_bucketing": False, "shuffle": False, "num_workers": 0}   # no worker processes for validation (a stuck worker is a common silent hang)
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
    mem("before fit")
    trainer.fit(model)
    train_minutes = (time.time() - t0) / 60
    mem("after fit")
    print("[step] starting validation", flush=True)
    faulthandler.dump_traceback_later(240, repeat=False, file=sys.stderr)    # if validation is still running after 4 minutes, print where every thread is stuck
    try:
        tracker.last = run_validation(model)          # our own loop (Lightning's trainer.validate hung after fit; the same steps run fine by hand)
        faulthandler.cancel_dump_traceback_later()
        print(f"[validation] {tracker.last}", flush=True)
    except BaseException:
        print("[step] VALIDATION FAILED:\n" + traceback.format_exc(), flush=True)
        raise
    print("[step] validation finished", flush=True)
    mem("after validation")

    # Save everything that was trained
    print("[step] saving adapter, encoder top and head", flush=True)
    model.transf_decoder.save_pretrained(f"{OUT_DIR}/lora_adapter")
    torch.save({i: model.encoder.layers[i].state_dict() for i in range(28, 32)}, f"{OUT_DIR}/encoder_top.pt")
    torch.save(model.log_softmax.state_dict(), f"{OUT_DIR}/head.pt")

    if SMOKE_TEST:     # round-trip: what was saved must load back identically (Lightning moves the model to the CPU after fit/validate)
        enc = torch.load(f"{OUT_DIR}/encoder_top.pt", map_location="cpu")
        ok = all(torch.equal(enc[i][k], v.cpu()) for i in range(28, 32) for k, v in model.encoder.layers[i].state_dict().items())
        head = torch.load(f"{OUT_DIR}/head.pt", map_location="cpu")
        ok = ok and all(torch.equal(head[k], v.cpu()) for k, v in model.log_softmax.state_dict().items())
        print(f"[smoke test] save/restore round-trip of encoder layers 28-31 and head: {'PASS' if ok else 'FAIL'}")
        assert ok, "round-trip failed"
    del model
    torch.cuda.empty_cache()
    return {**tracker.last, "train_minutes": round(train_minutes, 1), "vocab_size": V2}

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

print(f"=== PASS 2, shard {SHARD_NUMBER}/{N_SHARDS} {'(SMOKE TEST)' if SMOKE_TEST else ''} ===")
man = read_manifest()
tar = f"shard-{SHARD_NUMBER-1:05d}.tar"
train_manifest, n_train = build_manifest(f"{KAGGLE_USER}/yo-audio-shard-{SHARD_NUMBER:02d}", man, "train", tar)
val_manifest, n_val = build_manifest(VAL_DATASET, man, "val", None, limit=SMOKE_VAL_CLIPS if SMOKE_TEST else None)
steps = SMOKE_STEPS if SMOKE_TEST else max(1, round(n_train / EFF_BATCH))

state, prev_dir, adapter_dir = load_previous_state()
offset = state["global_step"]
print(f"Train clips: {n_train} | validation clips: {n_val} | steps this run: {steps} | global step offset: {offset}/{TOTAL_STEPS}")
print(f"LR at start {lr_at(offset, 0):.2e} -> end {lr_at(offset + steps):.2e} | resuming from: "
      f"{PASS1_FINAL if SHARD_NUMBER == 1 else SLUG_PREFIX + '-' + format(SHARD_NUMBER - 1, '02d')} (adapter + encoder top + head)")

if STOP_AFTER_DATA:
    print("\nDATA CHECKS DONE (STOP_AFTER_DATA = True). Model not loaded, nothing trained, nothing pushed.")
else:
    ctx = {"prev_vocab": state.get("vocab_size"), "train_manifest": train_manifest, "val_manifest": val_manifest, "steps": steps, "global_offset": offset,
           "prev_dir": prev_dir, "adapter_dir": adapter_dir}
    metrics = _TEST_TRAIN_FN(ctx) if "_TEST_TRAIN_FN" in globals() else train_and_save(ctx)

    state["history"].append({"shard": SHARD_NUMBER, "train_clips": n_train, "steps": steps, "lr_end": lr_at(offset + steps), **metrics})
    state.update({"vocab_size": metrics.get("vocab_size"), "last_shard": SHARD_NUMBER, "pass": 2, "global_step": offset + steps, "total_steps": TOTAL_STEPS})
    json.dump(state, open(f"{OUT_DIR}/state.json", "w"), indent=2)
    print("\nWER history so far:", [(h["shard"], round(h.get("val_wer", -1), 4)) for h in state["history"]])

    if SMOKE_TEST:
        print("\nSMOKE TEST DONE. Nothing was pushed. If the numbers above look sane, set SMOKE_TEST = False and run shard 1 of pass 2.")
    elif not KEY:
        print(f"\nRESULTS SAVED AS RUN OUTPUT in {OUT_DIR}. NOT pushed to Kaggle (no Kaggle key): the agent publishes them as {REF}.")
    else:
        push(OUT_DIR, REF, SLUG, f"Canary Yoruba pass 2 shard {SHARD_NUMBER:02d}", f"pass 2, after shard {SHARD_NUMBER}")
        print(f"\nPushed {REF}. Next run: set SHARD_NUMBER = {SHARD_NUMBER + 1}" if SHARD_NUMBER < N_SHARDS else "\nALL 65 SHARDS DONE: pass 2 complete.")
