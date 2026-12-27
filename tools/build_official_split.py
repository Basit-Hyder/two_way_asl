"""Build an official-split index for the WLASL-100 labels.

Why this exists
---------------
The Hugging Face mirror (Voxel51/WLASL) carries **no split field**, so a
random sample of it mixes the model's own training clips into the eval set and
inflates the score. The upstream project (dxli94/WLASL) does publish the real
train/val/test assignment in ``start_kit/WLASL_v0.3.json``.

This tool joins the two:

    official video_id  <->  mirror filepath (the filename stem IS the video_id)

and writes ``datasets/wlasl_official_split.json`` holding, for every split,
the glosses and mirror filepaths that are actually downloadable.

Run:
    python -m tools.build_official_split
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OFFICIAL = ROOT / "datasets" / "WLASL_v0.3.json"
MIRROR = ROOT / "datasets" / "wlasl_samples.json"
OUT = ROOT / "datasets" / "wlasl_official_split.json"
MIRROR_ID = "Voxel51/WLASL"

# Only these are scored: the glosses the loaded model can actually predict.
MODEL_KEY = "wlasl100"


def main() -> int:
    if not OFFICIAL.exists():
        print(f"missing {OFFICIAL}")
        print("fetch it from "
              "https://raw.githubusercontent.com/dxli94/WLASL/master/"
              "start_kit/WLASL_v0.3.json")
        return 1
    if not MIRROR.exists():
        print(f"missing {MIRROR}")
        return 1

    from backend.recognizer import RECOGNIZER

    labels = [l.lower() for l in RECOGNIZER.labels(MODEL_KEY)]
    label_set = set(labels)

    with open(OFFICIAL, encoding="utf-8") as fh:
        official = json.load(fh)
    with open(MIRROR, encoding="utf-8") as fh:
        mirror = json.load(fh)["samples"]

    # The mirror's filename stem is the official video_id.
    by_id: dict[str, dict] = {}
    for s in mirror:
        stem = str(s["filepath"]).replace("\\", "/").split("/")[-1]
        stem = stem.rsplit(".", 1)[0]
        by_id[stem] = s

    splits: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    for entry in official:
        gloss = str(entry["gloss"]).lower()
        if gloss not in label_set:
            continue
        for inst in entry.get("instances", []):
            vid = str(inst["video_id"])
            hit = by_id.get(vid)
            if hit is None:
                missing += 1          # not mirrored -> cannot be downloaded
                continue
            splits[inst["split"]].append({
                "gloss": gloss,
                "video_id": vid,
                "filepath": hit["filepath"],
                "signer_id": inst.get("signer_id"),
                "bounding_box": hit.get("bounding_box"),
            })

    # The local mirror index can go stale: files get deleted upstream (they
    # then 404 at download time). Re-check against the live file list so this
    # index matches what the Colab notebook builds from the HF API. Skipped
    # silently when offline or huggingface_hub is unavailable.
    dropped = 0
    try:
        from huggingface_hub import list_repo_files
        live = {f for f in list_repo_files(MIRROR_ID, repo_type="dataset")
                if f.endswith(".mp4")}
        for sp in list(splits):
            keep = [r for r in splits[sp] if r["filepath"] in live]
            dead = len(splits[sp]) - len(keep)
            if dead:
                dropped += dead
                splits[sp] = keep
        print(f"live file list checked: {dropped} stale entries dropped")
    except Exception as exc:                       # noqa: BLE001
        print(f"live file check skipped ({type(exc).__name__})")

    payload = {
        "source_official": "https://github.com/dxli94/WLASL "
                           "(start_kit/WLASL_v0.3.json)",
        "source_mirror": "https://huggingface.co/datasets/Voxel51/WLASL",
        "model_key": MODEL_KEY,
        "num_labels": len(labels),
        "note": ("Split assignment comes from the upstream WLASL release; "
                 "filepaths come from the HF mirror. Only instances present "
                 "in both are usable."),
        "splits": {k: splits[k] for k in ("train", "val", "test")},
        "unmatched_official_instances": missing,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)

    print(f"labels scored      : {len(labels)}")
    for sp in ("train", "val", "test"):
        rows = splits[sp]
        gl = len({r["gloss"] for r in rows})
        print(f"  {sp:6s}: {len(rows):5d} clips  ({gl:3d} glosses)")
    print(f"official instances not in the mirror: {missing}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
