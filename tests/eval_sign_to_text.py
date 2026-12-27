"""
Evaluate FEATURE B (sign video -> text) on real WLASL videos.

Dataset
-------
Voxel51/WLASL  - the WLASL dataset (Word-Level American Sign Language)
                 mirrored on Hugging Face, from the official project
                 https://github.com/dxli94/WLASL  (Zhao et al., ACM MM 2020)
                 11,980 real .mp4 clips with a gloss label and a signer
                 bounding box, for 2,000 glosses.
                 https://huggingface.co/datasets/Voxel51/WLASL

Only the 100 glosses of the loaded model (WLASL-100) are scored, so the
measurement is exactly "can this app recognise what it claims to recognise".

What is measured
----------------
    top-1  - the model's first choice is the real gloss
    top-5  - the real gloss is among the five choices shown in the dashboard

Optional improvements can be measured on the same videos:
    --box     crop the clip to the dataset's signer bounding box
    --crops N average the probabilities over N temporal windows
              (test-time augmentation; 1 = plain single pass)

Which clips are scored
----------------------
By default the harness round-robins over the HF mirror, which has NO split
field - that mixes the model's own training clips into the set and inflates
the result. Pass --official to score the upstream WLASL test split instead
(tools/build_official_split.py builds the index), which is comparable to the
number published on the model card.

Run:
    python -m tests.eval_sign_to_text --n 200                 # baseline
    python -m tests.eval_sign_to_text --n 200 --box           # cropped
    python -m tests.eval_sign_to_text --n 200 --box --crops 3 # + TTA
    python -m tests.eval_sign_to_text --official --box --crops 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

SAMPLES = config.DATA_DIR.parent / "datasets" / "wlasl_samples.json"
CACHE = config.DATA_DIR.parent / "datasets" / "wlasl"
URL = "https://huggingface.co/datasets/Voxel51/WLASL/resolve/main/{path}"
MODEL_KEY = "wlasl100"


# --------------------------------------------------------------------------- #
def load_samples() -> list[dict]:
    with open(SAMPLES, "r", encoding="utf-8") as fh:
        return json.load(fh)["samples"]


def pick_samples(samples: list[dict], labels: set[str], n: int,
                 seed: int) -> list[dict]:
    """Round-robin over the labels so every gloss is represented equally.

    With n = 200 and 100 labels this yields exactly two videos per gloss.
    """
    by_label: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        label = str(s["gloss"]["label"]).lower()
        if label in labels:
            by_label[label].append(s)

    rng = random.Random(seed)
    for items in by_label.values():
        rng.shuffle(items)

    # Drop buckets as they are consumed so the loop can tell when every
    # gloss has run out (the old `any(...)` test never became false).
    remaining = {label: list(items) for label, items in by_label.items()
                 if items}
    order = sorted(remaining)
    picked: list[dict] = []
    round_no = 0
    while len(picked) < n and order:
        live = []
        for label in order:
            bucket = remaining[label]
            if bucket and len(picked) < n:
                picked.append(bucket.pop(0))
            if bucket:
                live.append(label)
        order = live
        round_no += 1
        if round_no > n + 1:            # safety net, cannot normally trigger
            break
    return picked[:n]


def download(sample: dict) -> Path | None:
    """Fetch one clip into the local cache (stdlib only, no extra deps)."""
    rel = str(sample["filepath"])
    dest = CACHE / rel
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    import shutil
    import urllib.error
    import urllib.request

    url = URL.format(path=rel)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "two-way-asl-eval/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 18)
        if tmp.stat().st_size <= 0:
            raise OSError("empty response")
        tmp.replace(dest)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"    download failed for {rel}: {exc}")
        if tmp.exists():
            tmp.unlink()
        if dest.exists():
            dest.unlink()
        return None
    return dest


def read_frames(path: Path, box: list[float] | None, pad: float) -> list | None:
    """Decode an mp4 into RGB uint8 frames, optionally cropped to `box`."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if box:
            h, w = frame.shape[:2]
            x, y, bw, bh = box
            x0 = max(0, int((x - bw * pad) * w))
            y0 = max(0, int((y - bh * pad) * h))
            x1 = min(w, int((x + bw * (1 + pad)) * w))
            y1 = min(h, int((y + bh * (1 + pad)) * h))
            if x1 > x0 and y1 > y0:
                frame = frame[y0:y1, x0:x1]
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames or None


def signer_box(sample: dict) -> list[float] | None:
    det = (sample.get("bounding_box") or {}).get("detections") or []
    for d in det:
        box = d.get("bounding_box")
        if box and len(box) == 4:
            return [float(v) for v in box]
    return None


OFFICIAL_INDEX = config.DATA_DIR.parent / "datasets" / "wlasl_official_split.json"


def official_samples(which: str) -> list[dict]:
    """Clips from the upstream WLASL split assignment (train/val/test).

    The HF mirror carries no split field, so without this the eval would score
    clips the model was trained on. ``video_id`` in the official release is the
    mirror's filename stem, which is how the two sources are joined.
    """
    if not OFFICIAL_INDEX.exists():
        raise SystemExit(
            f"missing {OFFICIAL_INDEX}\n"
            "run:  python -m tools.build_official_split")
    with open(OFFICIAL_INDEX, encoding="utf-8") as fh:
        idx = json.load(fh)
    rows = idx.get("splits", {}).get(which)
    if not rows:
        raise SystemExit(f"split '{which}' is empty in {OFFICIAL_INDEX}")
    return [{
        "filepath": r["filepath"],
        "gloss": {"label": r["gloss"]},
        "bounding_box": r.get("bounding_box"),
    } for r in rows]


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Feature B on WLASL videos")
    ap.add_argument("--n", type=int, default=200, help="videos to score")
    ap.add_argument("--crops", type=int, default=1,
                    help="temporal windows to average (test-time augmentation)")
    ap.add_argument("--box", action="store_true",
                    help="crop to the dataset's signer bounding box")
    ap.add_argument("--pad", type=float, default=0.10,
                    help="padding added around the bounding box (fraction)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--official", type=str, default="",
                    choices=["", "train", "val", "test"],
                    help="score an upstream WLASL split instead of a random "
                         "sample of the mirror (test is comparable to the "
                         "model card); needs tools/build_official_split.py")
    ap.add_argument("--out", type=str, default="",
                    help="where to store the per-video results (json)")
    args = ap.parse_args()

    if not SAMPLES.exists():
        print(f"missing {SAMPLES}")
        return 1

    from backend.recognizer import RECOGNIZER

    labels = [l.lower() for l in RECOGNIZER.labels(MODEL_KEY)]
    label_set = set(labels)
    print(f"model: {config.MODELS[MODEL_KEY]['label']}  ({len(labels)} glosses)")

    if args.official:
        samples = official_samples(args.official)
        print(f"clips selected: {len(samples)}  "
              f"(source=official WLASL '{args.official}' split, "
              f"box={'yes' if args.box else 'no'}, crops={args.crops})")
    else:
        samples = pick_samples(load_samples(), label_set, args.n, args.seed)
        print(f"videos selected: {len(samples)}  "
              f"(box={'yes' if args.box else 'no'}, crops={args.crops})")
        print("  NOTE: the HF mirror has no split field - this sample mixes "
              "train/val/test and is not comparable to the model card.")

    stats = {"n": 0, "top1": 0, "top5": 0, "skipped": 0}
    results = []
    t_start = time.time()

    for i, s in enumerate(samples, 1):
        path = download(s)
        if path is None:
            stats["skipped"] += 1
            continue
        frames = read_frames(path, signer_box(s) if args.box else None,
                             args.pad)
        if not frames:
            print(f"    no frames decoded for {s['filepath']}")
            stats["skipped"] += 1
            continue

        try:
            out = RECOGNIZER.predict(frames, MODEL_KEY,
                                     temporal_crops=args.crops)
        except Exception as exc:                      # noqa: BLE001
            print(f"    prediction failed for {s['filepath']}: {exc}")
            stats["skipped"] += 1
            continue

        truth = str(s["gloss"]["label"]).lower()
        top5 = [t["gloss"] for t in out["top5"]]
        hit1 = out["gloss"] == truth
        hit5 = truth in top5
        stats["n"] += 1
        stats["top1"] += int(hit1)
        stats["top5"] += int(hit5)
        results.append({
            "filepath": s["filepath"],
            "label": truth,
            "pred": out["gloss"],
            "top5": top5,
            "top1": bool(hit1),
            "top5_hit": bool(hit5),
            "confidence": out["confidence"],
            "inference_seconds": out["inference_seconds"],
        })

        if i % 10 == 0 or i == len(samples):
            n = max(1, stats["n"])
            print(f"  [{i}/{len(samples)}] top-1 {100*stats['top1']/n:5.1f}%  "
                  f"top-5 {100*stats['top5']/n:5.1f}%  "
                  f"({time.time()-t_start:.0f}s elapsed)")

    n = max(1, stats["n"])
    print()
    print("=" * 74)
    print(f"  FEATURE B  (sign video -> text)  -  "
          f"{'official WLASL ' + args.official if args.official else 'WLASL-100 held-out'} videos")
    print("=" * 74)
    print(f"  configuration      : box={'yes' if args.box else 'no'}, "
          f"temporal crops={args.crops}, pad={args.pad}")
    print(f"  videos evaluated   : {stats['n']}"
          + (f"   skipped: {stats['skipped']}" if stats["skipped"] else ""))
    print(f"  top-1 accuracy     : {100*stats['top1']/n:6.2f} %")
    print(f"  top-5 accuracy     : {100*stats['top5']/n:6.2f} %")
    if args.official == "test":
        print(f"  model card top-1   : "
              f"{100*config.MODELS[MODEL_KEY]['published_top1']:6.2f} %  "
              f"(same model, official WLASL test split)")
        print(f"  model card top-5   : "
              f"{100*config.MODELS[MODEL_KEY]['published_top5']:6.2f} %")
        print("  ^ directly comparable: same split, same labels")
    elif not args.official:
        print(f"  model card top-1   : "
              f"{100*config.MODELS[MODEL_KEY]['published_top1']:6.2f} %  "
              f"(official test split - NOT comparable to the sample above)")
        print(f"  model card top-5   : "
              f"{100*config.MODELS[MODEL_KEY]['published_top5']:6.2f} %")
    print(f"  wall clock         : {time.time()-t_start:.0f} s")
    print("=" * 74)

    if args.out:
        out_path = Path(args.out)
    else:
        # NB: build the name as a string first - Path + str raises TypeError.
        name = (f"wlasl_official_{args.official}" if args.official
                else f"wlasl_eval_box{int(args.box)}_crops{args.crops}")
        if args.official:
            name += f"_box{int(args.box)}_crops{args.crops}"
        out_path = config.DATA_DIR.parent / "datasets" / (name + ".json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "config": {"n": args.n, "crops": args.crops, "box": args.box,
                       "pad": args.pad, "seed": args.seed,
                       "official_split": args.official or None,
                       "model": MODEL_KEY},
            "stats": {**stats,
                      "top1_pct": 100 * stats["top1"] / n,
                      "top5_pct": 100 * stats["top5"] / n},
            "results": results,
        }, fh, indent=1)
    print(f"  results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
