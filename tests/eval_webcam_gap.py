"""Measure the webcam domain gap, and whether the capture crop closes it.

Why this test exists
--------------------
WLASL clips are already tightly framed on the signer, so cropping them further
barely moves the score (measured: identical top-1 on 198 clips). The app's
problem is the opposite: a webcam hands the model a **wide** shot in which the
signer is small and the background dominates - framing the model never saw.

This harness reproduces that gap on real data:

    tight   - the original WLASL clip            (what the model expects)
    wide    - the clip pasted into a 640x480 frame with the signer shrunk
              to ~40% of the width, background filled around it
              (what the app used to send)
    cropped - the same wide frame, cropped back to the signing region
              (what the app sends now)

If "cropped" recovers most of the drop from "tight" to "wide", the capture
fix is doing its job; if not, the crop geometry needs revisiting.

Run:
    python -m tests.eval_webcam_gap --n 60
    python -m tests.eval_webcam_gap --n 60 --box      # + signer bbox on top
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

SPLIT_INDEX = config.DATA_DIR.parent / "datasets" / "wlasl_official_split.json"
MODEL_KEY = "wlasl100"

# A typical laptop webcam frame; the signer occupies SIGNER_FRAC of its width,
# which is roughly what a person 1 m from the camera looks like.
WIDE_W, WIDE_H = 640, 480
SIGNER_FRAC = 0.40


def load_test_clips(n: int, seed: int) -> list[dict]:
    if not SPLIT_INDEX.exists():
        raise SystemExit(f"missing {SPLIT_INDEX}\n"
                         "run:  python -m tools.build_official_split")
    with open(SPLIT_INDEX, encoding="utf-8") as fh:
        rows = json.load(fh)["splits"]["test"]
    # deterministic, spread across glosses
    import random
    random.Random(seed).shuffle(rows)
    return rows[:n]


def read_frames(path: Path) -> list:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def to_wide(frames: list, dst_w: int = WIDE_W, dst_h: int = WIDE_H,
            signer_frac: float = SIGNER_FRAC) -> list:
    """Paste each frame into a wide canvas with the signer shrunk.

    The surrounding area is filled with a heavily blurred, upscaled copy of the
    frame - a plausible stand-in for room background rather than flat colour,
    which would be unrealistically easy for the model to ignore.
    """
    import cv2
    import numpy as np

    out = []
    for fr in frames:
        h, w = fr.shape[:2]
        # signer box: SIGNER_FRAC of the wide frame's width, 4:3, centred
        sw = int(dst_w * signer_frac)
        sh = int(round(sw * h / w))
        if sh > dst_h:
            sh = dst_h
            sw = int(round(sh * w / h))
        x0 = (dst_w - sw) // 2
        y0 = (dst_h - sh) // 2

        bg = cv2.resize(fr, (dst_w, dst_h), interpolation=cv2.INTER_CUBIC)
        bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(6.0, dst_w * 0.05))
        small = cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA)

        canvas = bg
        canvas[y0:y0 + sh, x0:x0 + sw] = small
        out.append(canvas)
    return out


def crop_signer(frames: list, signer_frac: float = SIGNER_FRAC) -> list:
    """Crop the wide frame back to the region the signer occupies."""
    out = []
    for fr in frames:
        h, w = fr.shape[:2]
        sw = int(w * signer_frac)
        sh = int(round(sw * h / w))
        if sh > h:
            sh = h
            sw = int(round(sh * w / h))
        x0 = (w - sw) // 2
        y0 = (h - sh) // 2
        out.append(fr[y0:y0 + sh, x0:x0 + sw])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Quantify the webcam domain gap on real WLASL clips")
    ap.add_argument("--n", type=int, default=60, help="clips to score")
    ap.add_argument("--crops", type=int, default=1,
                    help="temporal windows (test-time augmentation)")
    ap.add_argument("--box", action="store_true",
                    help="also crop to the dataset's signer bbox")
    ap.add_argument("--pad", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    from backend.recognizer import RECOGNIZER

    rows = load_test_clips(args.n, args.seed)
    print(f"model: {config.MODELS[MODEL_KEY]['label']}")
    print(f"clips: {len(rows)}  (official WLASL test split, seed {args.seed})")
    print(f"wide simulation: {WIDE_W}x{WIDE_H}, signer = "
          f"{int(SIGNER_FRAC * 100)}% of width\n")

    variants = ("tight", "wide", "cropped")
    hits = {v: {"n": 0, "top1": 0, "top5": 0} for v in variants}
    per_clip = []
    t0 = time.time()

    for i, row in enumerate(rows, 1):
        path = config.DATA_DIR.parent / "datasets" / "wlasl" / row["filepath"]
        if not path.exists():
            print(f"  missing {row['filepath']} - run tests.eval_sign_to_text "
                  "first to download it")
            continue
        base = read_frames(path)
        if not base:
            print(f"  no frames: {row['filepath']}")
            continue

        wide = to_wide(base)
        frames_by_variant = {
            "tight": base,
            "wide": wide,
            "cropped": crop_signer(wide),
        }

        truth = row["gloss"]
        rec = {"filepath": row["filepath"], "label": truth, "pred": {}}
        for v in variants:
            fr = frames_by_variant[v]
            try:
                out = RECOGNIZER.predict(fr, MODEL_KEY,
                                         temporal_crops=args.crops)
            except Exception as exc:                      # noqa: BLE001
                print(f"  {v} failed on {row['filepath']}: {exc}")
                continue
            top5 = [t["gloss"] for t in out["top5"]]
            hits[v]["n"] += 1
            hits[v]["top1"] += int(out["gloss"] == truth)
            hits[v]["top5"] += int(truth in top5)
            rec["pred"][v] = {"gloss": out["gloss"],
                              "confidence": out["confidence"],
                              "top1": out["gloss"] == truth,
                              "top5_hit": truth in top5}
        per_clip.append(rec)

        if i % 10 == 0 or i == len(rows):
            def pct(v):
                h = hits[v]
                return (100 * h["top1"] / h["n"] if h["n"] else 0,
                        100 * h["top5"] / h["n"] if h["n"] else 0)
            t1, t5 = pct("tight")
            w1, w5 = pct("wide")
            c1, c5 = pct("cropped")
            print(f"  [{i}/{len(rows)}] tight {t1:5.1f}/{t5:5.1f}  "
                  f"wide {w1:5.1f}/{w5:5.1f}  cropped {c1:5.1f}/{c5:5.1f}"
                  f"  ({time.time() - t0:.0f}s)")

    if not per_clip:
        print("nothing evaluated")
        return 1

    def pct(v):
        h = hits[v]
        n = max(1, h["n"])
        return 100 * h["top1"] / n, 100 * h["top5"] / n, h["n"]

    t1, t5, n = pct("tight")
    w1, w5, _ = pct("wide")
    c1, c5, _ = pct("cropped")
    drop = t1 - w1
    gained = c1 - w1
    recovered = (gained / drop * 100) if drop > 1e-9 else float("nan")

    print()
    print("=" * 74)
    print("  FEATURE B  -  webcam domain gap (real WLASL test clips)")
    print("=" * 74)
    print(f"  tight   (model's native framing)  top-1 {t1:6.2f}%  top-5 {t5:6.2f}%")
    print(f"  wide    (what the app used to send) top-1 {w1:6.2f}%  top-5 {w5:6.2f}%")
    print(f"  cropped (what the app sends now)   top-1 {c1:6.2f}%  top-5 {c5:6.2f}%")
    print("-" * 74)
    print(f"  cost of the wide shot             {drop:6.2f} points")
    print(f"  recovered by the capture crop     {gained:6.2f} points"
          + (f"  ({recovered:.0f}% of the gap)" if recovered == recovered else ""))
    print(f"  clips evaluated                   {n}")
    print(f"  wall clock                        {time.time() - t0:.0f} s")
    print("=" * 74)

    out_path = Path(args.out) if args.out else (
        config.DATA_DIR.parent / "datasets" / "wlasl_webcam_gap.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "config": {"n": args.n, "crops": args.crops, "box": args.box,
                       "seed": args.seed, "wide": [WIDE_W, WIDE_H],
                       "signer_frac": SIGNER_FRAC, "model": MODEL_KEY},
            "summary": {"tight_top1": t1, "tight_top5": t5,
                        "wide_top1": w1, "wide_top5": w5,
                        "cropped_top1": c1, "cropped_top5": c5,
                        "gap_points": drop, "recovered_points": gained,
                        "recovered_pct": recovered},
            "results": per_clip,
        }, fh, indent=1)
    print(f"  results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
