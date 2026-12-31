"""
Build reference photos for the 100 WLASL glosses shown next to the webcam.

For every gloss of the bundled WLASL-100 model this tool picks ONE cached
(or on-demand downloaded) clip, scores its frames for sharpness and normal
brightness, and saves the best frame as a small JPEG under

    frontend/img/reference/<file>.jpg     +     manifest.json

The manifest maps the real gloss (spaces, hyphens, ...) to the file name, so
the frontend can show "the sign to copy" beside the live camera.

Run:   python -m tools.make_reference_images            (all 100 glosses)
       python -m tools.make_reference_images --limit 5  (quick smoke run)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "datasets" / "wlasl_samples.json"
CONFIG = ROOT / "models" / "Shawon16__VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8" / "config.json"
OUT_DIR = ROOT / "frontend" / "img" / "reference"
HF_BASE = "https://huggingface.co/datasets/Voxel51/WLASL/resolve/main/"

W, H = 320, 240          # 4:3, same framing as the capture box
JPEG_QUALITY = 85
MAX_CANDIDATES = 24      # frames scored per clip


def model_labels() -> list[str]:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in cfg["id2label"].items()}
    return [id2label[i] for i in range(len(id2label))]


def load_index() -> dict[str, list[str]]:
    """gloss -> [filepath, ...] for the WLASL-100 labels."""
    data = json.loads(SAMPLES.read_text(encoding="utf-8"))
    wanted = set(model_labels())
    out: dict[str, list[str]] = {}
    for it in data["samples"]:
        g = it.get("gloss")
        if isinstance(g, dict):
            g = g.get("label")
        if g in wanted:
            out.setdefault(g, []).append(it["filepath"])
    return out


def safe_name(gloss: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", gloss).strip("_").lower()
    return name or "sign"


def ensure_clip(filepath: str) -> Path | None:
    """Return the local mp4 for `filepath`, downloading it if missing."""
    local = ROOT / "datasets" / "wlasl" / filepath
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    url = HF_BASE + filepath
    try:
        urllib.request.urlretrieve(url, local)      # noqa: S310 - fixed HF base
        return local
    except Exception as exc:                        # noqa: BLE001
        print(f"    download failed for {filepath}: {exc}", file=sys.stderr)
        if local.exists():
            local.unlink(missing_ok=True)
        return None


def score_frame(img: np.ndarray) -> float:
    """Sharpness (Laplacian variance) with penalties for dark/blank frames."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if mean < 40 or mean > 235:            # under/over-exposed: unusable
        return -1.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def best_frame(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None

    # Score up to MAX_CANDIDATES evenly spaced frames.
    idxs = np.linspace(0, total - 1, min(MAX_CANDIDATES, total)).round().astype(int)
    best, best_score = None, -1.0
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        s = score_frame(frame)
        if s > best_score:
            best, best_score = frame, s
    cap.release()
    if best is None or best_score < 0:
        return None

    # Crop to 4:3 (the framing the model and the webcam box both use).
    h, w = best.shape[:2]
    if w / h > W / H:
        nw = int(h * W / H)
        x = (w - nw) // 2
        best = best[:, x:x + nw]
    else:
        nh = int(w * H / W)
        y = (h - nh) // 2
        best = best[y:y + nh, :]
    return cv2.resize(best, (W, H), interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="only the first N glosses")
    ap.add_argument("--force", action="store_true", help="rebuild existing images")
    args = ap.parse_args()

    if not CONFIG.exists():
        print(f"Model config not found: {CONFIG}", file=sys.stderr)
        return 2

    by_gloss = load_index()
    labels = model_labels()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict] = {}
    manifest_path = OUT_DIR / "manifest.json"
    # ALWAYS start from the existing manifest: --force re-renders the WLASL
    # images, but the A-Z letter entries (written into this same file by
    # build_static_alphabet) must survive the rebuild.
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    done = skipped = failed = 0
    todo = labels[: args.limit] if args.limit else labels
    print(f"building reference images for {len(todo)} glosses -> {OUT_DIR}")

    for n, gloss in enumerate(todo, 1):
        fname = safe_name(gloss) + ".jpg"
        out = OUT_DIR / fname
        if out.exists() and not args.force and gloss in manifest:
            skipped += 1
            continue

        frame = None
        used = None
        for filepath in by_gloss.get(gloss, []):
            clip = ensure_clip(filepath)
            if clip is None:
                continue
            frame = best_frame(clip)
            if frame is not None:
                used = filepath
                break
        if frame is None:
            failed += 1
            print(f"  [{n}/{len(todo)}] {gloss}: no usable frame", file=sys.stderr)
            continue

        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        manifest[gloss] = {"file": fname, "video": used, "w": W, "h": H}
        done += 1
        print(f"  [{n}/{len(todo)}] {gloss} -> {fname}")

    manifest_path.write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True),
        encoding="utf-8")

    total_kb = sum(f.stat().st_size for f in OUT_DIR.glob("*.jpg")) // 1024
    print(f"\nnew: {done}  reused: {skipped}  failed: {failed}  "
          f"total: {len(list(OUT_DIR.glob('*.jpg')))} images, {total_kb} KB")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
