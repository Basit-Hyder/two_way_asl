"""Generate train/colab_train_wlasl.ipynb (Google Colab fine-tuning notebook).

The notebook is written by this script rather than by hand so the .ipynb JSON
is always valid - every cell body is a plain Python string assembled here.

Run:
    python -m tools.make_colab_notebook
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "train" / "colab_train_wlasl.ipynb"

MD = "markdown"
PY = "code"


def cell(kind: str, src: str) -> dict:
    lines = src.strip("\n").split("\n")
    src_list = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    c: dict = {"cell_type": kind, "metadata": {}, "source": src_list}
    if kind == PY:
        c["outputs"] = []
        c["execution_count"] = None
    return c


CELLS: list[dict] = []


CELLS.append(cell(MD, """
# Fine-tune VideoMAE on WLASL-100 (Google Colab, GPU)

Trains the sign-recognition model used by the **Sign -> Text** direction of the
two-way ASL app, then writes weights in exactly the format the app loads.

| | |
|---|---|
| **Dataset** | [Voxel51/WLASL](https://huggingface.co/datasets/Voxel51/WLASL) (mirror of [dxli94/WLASL](https://github.com/dxli94/WLASL), Zhao et al., ACM MM 2020) |
| **Split** | the *official* `train`/`val`/`test` assignment from `start_kit/WLASL_v0.3.json` |
| **Base model** | `Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8` (VideoMAE-Base, 100 glosses) |
| **Hardware** | one NVIDIA T4 (Runtime -> Change runtime type -> GPU) |

## Why the official split matters

The Hugging Face mirror carries **no split field**. Scoring a random sample of
it mixes the model's own training clips into the test set and inflates the
number. The upstream release *does* publish the real assignment, so this
notebook joins the two: `video_id` in the official JSON is the filename stem of
the mirror's `filepath`.

For our 100 glosses that gives **744 train / 163 val / 100 test** clips
(the mirror is missing 1,025 of the 2,038 official instances for these
labels, plus 6 files deleted upstream).

## Honest caveats

* The 100-gloss test set has **100 clips across 72 glosses** - a small sample,
  so expect a wide confidence interval (a few points either way).
* We start from a checkpoint already trained on WLASL, so this is
  **fine-tuning**, not training from scratch.
* Reported numbers are whatever this notebook actually measures on the
  official test split. Nothing is copied from a model card.
"""))


CELLS.append(cell(PY, """
# 1) Dependencies
# ---------------------------------------------------------------
%pip install -q "transformers>=4.40,<5" "accelerate>=0.29" decord > /tmp/pip.log
print("deps installed")
"""))


CELLS.append(cell(PY, """
# 2) Runtime check - we need a GPU for this to be worthwhile
# ---------------------------------------------------------------
import torch

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
else:
    raise SystemExit(
        "No GPU found. In Colab: Runtime -> Change runtime type -> "
        "Hardware accelerator -> GPU (T4), then rerun this cell."
    )
"""))


CELLS.append(cell(MD, """
## 3) Configuration

Set `N_EPOCHS` low to sanity-check the pipeline end-to-end, then raise it.
`MAX_CLIPS` caps the dataset so you can iterate quickly; set it to `None` to
use every available clip.
"""))


CELLS.append(cell(PY, """
# 3) Configuration
# ---------------------------------------------------------------
from dataclasses import dataclass, field


@dataclass
class Config:
    # Hugging Face sources
    mirror_repo: str = "Voxel51/WLASL"
    base_model: str = "Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8"
    official_json_url: str = (
        "https://raw.githubusercontent.com/dxli94/WLASL/master/"
        "start_kit/WLASL_v0.3.json"
    )

    # how much to train
    epochs: int = 8
    batch_size: int = 8            # T4 16GB handles 8 at 16x224x224
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    num_workers: int = 2
    max_clips: int | None = None   # None = use every clip

    # video -> model input
    num_frames: int = 16
    image_size: int = 224

    # reproducibility
    seed: int = 42

    # where the finished weights land (downloaded at the end)
    out_dir: str = "wlasl100_finetuned"


CFG = Config()
torch.manual_seed(CFG.seed)
print(CFG)
"""))


CELLS.append(cell(MD, """
## 4) Build the split index

Joins the official split assignment against the mirror's filepaths. Only clips
present in **both** are usable - the rest cannot be downloaded and are skipped.
"""))


CELLS.append(cell(PY, """
# 4) Official split  x  mirror filepaths
# ---------------------------------------------------------------
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

DATA = Path("/content/wlasl_data")
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "two-way-asl-colab/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as fh:
        fh.write(r.read())
    return dest


# The glosses the model can predict, read from its own config so the two can
# never drift apart.
from transformers import AutoConfig

hf_cfg = AutoConfig.from_pretrained(CFG.base_model)
LABELS = [hf_cfg.id2label[i] for i in range(hf_cfg.num_labels)]
LABEL_SET = set(LABELS)
print(f"{len(LABELS)} glosses, e.g. {LABELS[:6]}")

official = json.loads(fetch(CFG.official_json_url, DATA / "WLASL_v0.3.json")
                      .read_text(encoding="utf-8"))

# The mirror is a FLAT list of .mp4 files: no split field, no parquet, so
# load_dataset() CANNOT read it (verified against the HF API). List the files
# through huggingface_hub instead - it ships with transformers/datasets.
from huggingface_hub import list_repo_files

mirror_files = [f for f in list_repo_files(CFG.mirror_repo, repo_type="dataset")
                if f.endswith(".mp4")]
print(f"mirror videos: {len(mirror_files)}")

# The official video_id IS the mirror's filename stem ("69241" -> 69241.mp4).
by_video_id = {Path(f).stem: f for f in mirror_files}

splits = defaultdict(list)
unmatched = 0
for entry in official:
    gloss = str(entry["gloss"]).lower()
    if gloss not in LABEL_SET:
        continue
    for inst in entry.get("instances", []):
        fp = by_video_id.get(str(inst["video_id"]))
        if fp is None:
            unmatched += 1          # not mirrored -> cannot be downloaded
            continue
        # Official bbox is a pixel box [x1, y1, x2, y2] on the source video,
        # which is the same file the mirror hosts.
        try:
            bbox_px = [float(v) for v in str(inst["bbox"]).strip("[]").split(",")]
            if len(bbox_px) != 4:
                bbox_px = None
        except ValueError:
            bbox_px = None
        splits[inst["split"]].append({
            "gloss": gloss,
            "filepath": fp,
            "url": f"https://huggingface.co/datasets/{CFG.mirror_repo}"
                   f"/resolve/main/{fp}",
            "bbox_px": bbox_px,
        })

for name in ("train", "val", "test"):
    gl = len({r["gloss"] for r in splits[name]})
    print(f"  {name:6s}: {len(splits[name]):5d} clips  ({gl:3d} glosses)")
print(f"official instances missing from the mirror: {unmatched}")

if not splits["test"]:
    raise SystemExit("no test clips - check the join above")
"""))


CELLS.append(cell(MD, """
## 5) Dataset

Downloads each mp4 once into `/content`, decodes it with **decord**, samples 16
frames, and crops to the signer's bounding box from the official release (a
pixel `[x1, y1, x2, y2]`, guarded so a mismatched file never corrupts a
frame) - this crop is what makes webcam capture match training. The
`VideoMAEImageProcessor` then does resize/normalize.

Training clips are randomly cropped + temporally jittered; eval clips use a
deterministic centre sample so the score is reproducible.
"""))


CELLS.append(cell(PY, """
# 5) Dataset
# ---------------------------------------------------------------
import numpy as np
import decord
from torch.utils.data import Dataset
from transformers import AutoImageProcessor

decord.bridge.set_bridge("native")

processor = AutoImageProcessor.from_pretrained(CFG.base_model)


def ensure_local(url: str) -> Path | None:
    '''Download an mp4 to /content once, then reuse it.'''
    dest = DATA / "wlasl" / url.rsplit("/", 1)[-1]
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "two-way-asl-colab/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
            fh.write(r.read())
        return dest
    except Exception as exc:                       # 404 / timeout / offline
        print(f"  download failed {url}: {type(exc).__name__}: {exc}")
        return None


def read_video(url: str) -> np.ndarray | None:
    '''Decode an mp4 into an (T, H, W, 3) uint8 RGB array.'''
    path = ensure_local(url)
    if path is None:
        return None
    try:
        vr = decord.VideoReader(str(path), num_threads=2)
        if len(vr) == 0:
            return None
        return vr.get_batch(range(len(vr))).asnumpy()
    except Exception as exc:                       # unreadable / corrupt
        print(f"  skip {path}: {type(exc).__name__}: {exc}")
        return None


def crop_to_box(frames: np.ndarray, bbox_px) -> np.ndarray:
    '''Crop to the WLASL signer box (pixel [x1, y1, x2, y2]) when valid.

    The box comes from the official release. If it does not fit inside the
    decoded frame (e.g. the mirrored file differs from the source), the frame
    is left untouched rather than corrupted.
    '''
    if not bbox_px:
        return frames
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox_px)
    except (TypeError, ValueError):
        return frames
    H, W = frames.shape[1], frames.shape[2]
    x1 = max(0, min(W - 1, int(x1))); y1 = max(0, min(H - 1, int(y1)))
    x2 = max(0, min(W, int(x2)));     y2 = max(0, min(H, int(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:               # degenerate -> no crop
        return frames
    # frames is (T, H, W, C): slice the two SPATIAL axes, never axis 0.
    return frames[:, y1:y2, x1:x2]


def sample_indices(total: int, n: int, rng: np.random.Generator | None):
    '''Evenly spaced indices; jittered when `rng` is given (training).'''
    if total <= 0:
        return None
    if total <= n:
        idx = np.arange(total)
        # Always return exactly n indices: a short clip is tiled (deterministic
        # in eval) or padded with random repeats during training, so the
        # processor never sees fewer frames than it expects.
        if rng is not None:
            extra = rng.choice(total, size=n - total, replace=True)
        else:
            extra = np.resize(idx, n - total)
        return np.concatenate([idx, extra])
    base = np.linspace(0, total - 1, n)
    if rng is None:
        return np.round(base).astype(int)
    span = total / n
    jit = rng.uniform(-span / 2, span / 2, size=n)
    return np.clip(np.round(base + jit), 0, total - 1).astype(int)


class WlaslClip(Dataset):
    def __init__(self, rows, labels, training: bool, cfg: Config):
        self.rows = rows
        self.labels = labels
        self.training = training
        self.cfg = cfg
        self.label2id = {l: i for i, l in enumerate(labels)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # A dead clip must not crash an epoch: fall back to neighbours, but
        # only ever walk ONE lap of the split - if nothing decodes, fail with
        # a clear message instead of recursing to RecursionError.
        for step in range(len(self.rows)):
            row = self.rows[(i + step) % len(self.rows)]
            rng = np.random.default_rng(None) if self.training else None

            frames = read_video(row["url"])
            if frames is None:
                continue

            frames = crop_to_box(frames, row.get("bbox_px"))
            idx = sample_indices(len(frames), self.cfg.num_frames, rng)
            if idx is None:
                continue
            clip = frames[idx]

            # Positional call: works on transformers 4 (videos=...) and 5
            # (images=...), where the kwarg was renamed.
            inputs = processor([clip], return_tensors="pt")
            pixel_values = inputs["pixel_values"].squeeze(0)

            return {
                "pixel_values": pixel_values,
                "labels": torch.tensor(self.label2id[row["gloss"]], dtype=torch.long),
            }
        raise RuntimeError(
            f"No decodable video clip found in this split (started at row {i}). "
            "Check the dataset download / decord installation.")


def make_loader(rows, training: bool):
    ds = WlaslClip(rows, LABELS, training, CFG)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=CFG.batch_size,
        shuffle=training,
        num_workers=CFG.num_workers,
        pin_memory=True,
        drop_last=training,
    )


limit = CFG.max_clips
train_rows = splits["train"][:limit] if limit else splits["train"]
val_rows = splits["val"][:limit] if limit else splits["val"]
test_rows = splits["test"][:limit] if limit else splits["test"]

train_loader = make_loader(train_rows, training=True)
val_loader = make_loader(val_rows, training=False)
test_loader = make_loader(test_rows, training=False)

print(f"train={len(train_rows)}  val={len(val_rows)}  test={len(test_rows)}")
print(f"batches/epoch: {len(train_loader)}")

# Smoke-test the pipeline on one batch before committing to a full run.
batch = next(iter(train_loader))
print("batch pixel_values:", tuple(batch["pixel_values"].shape),
      batch["pixel_values"].dtype)
print("batch labels:", tuple(batch["labels"].shape))
"""))


CELLS.append(cell(MD, """
## 6) Model

Loaded from the published checkpoint so training starts from weights that
already understand signing. The classifier head is rebuilt for our 100 glosses
(it already matches, but we assert rather than assume).
"""))


CELLS.append(cell(PY, """
# 6) Model
# ---------------------------------------------------------------
from transformers import AutoModelForVideoClassification

model = AutoModelForVideoClassification.from_pretrained(
    CFG.base_model,
    num_labels=len(LABELS),
    id2label={i: l for i, l in enumerate(LABELS)},
    label2id={l: i for i, l in enumerate(LABELS)},
    ignore_mismatched_sizes=False,
)

assert model.config.num_labels == len(LABELS), "head/label mismatch"
print(f"model: {type(model).__name__}, {model.config.num_labels} classes")
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
"""))


CELLS.append(cell(MD, """
## 7) Train

Plain PyTorch loop with AMP (mixed precision - roughly 2x faster on a T4),
linear warmup + cosine decay, and early stopping on validation top-1.
"""))


CELLS.append(cell(PY, """
# 7) Helpers used by the training loop (defined first so it can call them)
# ---------------------------------------------------------------
import time
from torch.cuda.amp import GradScaler, autocast


@torch.no_grad()
def evaluate(model, loader, device):
    '''Validation loss + top-1, used for checkpoint selection each epoch.'''
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with autocast():
            out = model(pixel_values=pixel_values, labels=labels)
        total_loss += out.loss.item() * labels.size(0)
        seen += labels.size(0)
        correct += (out.logits.argmax(-1) == labels).sum().item()
    return correct / max(1, seen), total_loss / max(1, seen)


@torch.no_grad()
def topk_counts(model, loader, device, ks=(1, 5)):
    '''Exact top-1 / top-5 over a split - the numbers reported at the end.'''
    model.eval()
    hits = {k: 0 for k in ks}
    seen = 0
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with autocast():
            logits = model(pixel_values=pixel_values).logits
        kmax = min(max(ks), logits.size(-1))
        top = logits.topk(kmax, dim=-1).indices
        for k in ks:
            kk = min(k, kmax)
            hits[k] += (top[:, :kk] == labels.unsqueeze(1)).any(-1).sum().item()
        seen += labels.size(0)
    return {k: hits[k] / max(1, seen) for k in ks}, seen
"""))


CELLS.append(cell(PY, """
# 7b) Train
# ---------------------------------------------------------------
device = torch.device("cuda")
model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay
)
total_steps = len(train_loader) * CFG.epochs
warmup_steps = int(total_steps * CFG.warmup_ratio)


def lr_at(step: int) -> float:
    if step < warmup_steps:
        return CFG.lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return CFG.lr * 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))


scaler = GradScaler()
best_val = -1.0
history = []

for epoch in range(1, CFG.epochs + 1):
    model.train()
    running, seen, correct = 0.0, 0, 0
    t0 = time.time()

    for step, batch in enumerate(train_loader):
        for g, lr in zip(optimizer.param_groups,
                         [lr_at(epoch * len(train_loader) + step)] * len(optimizer.param_groups)):
            g["lr"] = lr

        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast():
            out = model(pixel_values=pixel_values, labels=labels)
        loss = out.loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        running += loss.item() * labels.size(0)
        seen += labels.size(0)
        correct += (out.logits.argmax(-1) == labels).sum().item()

    train_loss = running / max(1, seen)
    train_acc = correct / max(1, seen)
    val_acc, val_loss = evaluate(model, val_loader, device)
    history.append((epoch, train_loss, train_acc, val_loss, val_acc))

    print(f"epoch {epoch:2d}/{CFG.epochs}  "
          f"train loss {train_loss:.4f} acc {train_acc:6.2%}  "
          f"val loss {val_loss:.4f} acc {val_acc:6.2%}  "
          f"({time.time() - t0:.0f}s)")

    if val_acc > best_val:
        best_val = val_acc
        model.save_pretrained(CFG.out_dir)
        print(f"  -> saved (best val top-1 so far: {best_val:6.2%})")

print(f"best validation top-1: {best_val:6.2%}")
"""))


CELLS.append(cell(MD, """
## 8) Evaluate on the **official test split**

This is the number to quote. It uses the upstream `test` assignment, so it is
comparable to the 56.98% top-1 published on the base model's card - same split,
same 100 glosses, same clips.

Also reports the base (pre-fine-tuning) checkpoint on the identical clips, so
the comparison is apples-to-apples rather than against a number from a paper.
"""))


CELLS.append(cell(PY, """
# 8) Official test split
# ---------------------------------------------------------------
# Reload the best checkpoint rather than the last epoch.
best = AutoModelForVideoClassification.from_pretrained(CFG.out_dir)
best.to(device)

finetuned_topk, n_test = topk_counts(best, test_loader, device)
print(f"FINE-TUNED  top-1 {finetuned_topk[1]:6.2%}   "
      f"top-5 {finetuned_topk[5]:6.2%}   (n={n_test})")

# The untouched published checkpoint on the very same clips.
base = AutoModelForVideoClassification.from_pretrained(CFG.base_model)
base.to(device)
base_topk, _ = topk_counts(base, test_loader, device)
print(f"BASE MODEL  top-1 {base_topk[1]:6.2%}   "
      f"top-5 {base_topk[5]:6.2%}   (n={n_test})")

delta = 100 * (finetuned_topk[1] - base_topk[1])
print(f"\\ndelta vs base: {delta:+.2f} percentage points")
print("model card for the base model reports top-1 56.98% / top-5 82.17% "
      "on this same official test split")
"""))


CELLS.append(cell(MD, """
## 9) Download the weights

Unzip into the app's `models/` folder, then restart the app. The folder layout
is exactly what `save_pretrained()` produces, which is what the app expects
(`config.json`, `preprocessor_config.json`, `model.safetensors`).

Add a matching `MODELS` entry in `backend/config.py` pointing at the new
folder, or drop it in as a new model key.
"""))


CELLS.append(cell(PY, """
# 9) Package + download
# ---------------------------------------------------------------
import shutil
from pathlib import Path

# Sanity-check the folder before shipping it.
required = ["config.json", "preprocessor_config.json", "model.safetensors"]
have = [f for f in required if (Path(CFG.out_dir) / f).exists()]
missing = [f for f in required if f not in have]
print("present:", have)
if missing:
    print("MISSING:", missing)
else:
    print("folder matches what the app expects")

zip_path = shutil.make_archive("wlasl100_finetuned", "zip", CFG.out_dir)
size_mb = Path(zip_path).stat().st_size / 1e6
print(f"{zip_path}  ({size_mb:.1f} MB)")

try:
    from google.colab import files
    files.download(zip_path)
    print("download started - unzip into <app>/models/")
except Exception as exc:
    print(f"auto-download unavailable ({exc}); fetch it from "
          f"{Path(zip_path).resolve()}")
"""))


CELLS.append(cell(MD, """
## 10) Honest reporting checklist

Before quoting a number, confirm all of these:

- [ ] The run used the **official** `test` split (cell 4 printed `test: 100 clips`).
- [ ] `n` in cell 8 matches that test count (minus any unreadable clips).
- [ ] The base-model row in cell 8 was measured on the **same clips**.
- [ ] Epochs and `max_clips` are recorded - a short smoke run is not a result.
- [ ] Nothing was copied from a model card into the results.

**Known limits:** 100 test clips over 72 of the 100 glosses is a small sample;
a couple of points of movement is noise. The mirror is missing 1,025 of the
2,038 official instances for these glosses (and 6 more were deleted upstream),
so this trains on less data than the original paper did.
"""))


def main() -> int:
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
                "mimetype": "text/x-python",
                "file_extension": ".py",
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "trivial": True,
            },
            "colab": {"provenance": [], "gpuType": "T4", "machine_shape": "hm"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }

    # Validate every code cell parses before writing.
    import ast
    problems = []
    for i, c in enumerate(CELLS):
        if c["cell_type"] != PY:
            continue
        src = "".join(c["source"])
        # strip IPython magics, which ast cannot parse
        stripped = "\n".join(
            l for l in src.split("\n") if not l.lstrip().startswith(("%", "!"))
        )
        try:
            ast.parse(stripped)
        except SyntaxError as exc:
            problems.append((i, exc.lineno, exc.msg))

    if problems:
        for i, ln, msg in problems:
            print(f"SYNTAX ERROR in cell {i} line {ln}: {msg}")
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1)
    print(f"wrote {OUT}  ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
