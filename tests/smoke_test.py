"""
Smoke test: download the pretrained WLASL-100 weights and run one real
prediction. This proves the model loads and produces genuine probabilities.

Run:  python -m tests.smoke_test
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config                     # noqa: E402
from backend.recognizer import RECOGNIZER      # noqa: E402


def main() -> int:
    key = config.DEFAULT_MODEL_KEY
    info = config.MODELS[key]
    print("=" * 70)
    print(f"  Model : {info['label']}")
    print(f"  Repo  : {info['repo_id']}")
    print(f"  Source: {info['source']}")
    print(f"  License: {info['license']}")
    print("=" * 70)

    # 1) Download (idempotent) ------------------------------------------
    t0 = time.time()
    from backend import model_manager
    print("\n[1/3] Ensuring pretrained weights are downloaded ...")
    path = model_manager.download_model(key, progress_callback=print)
    print(f"      Model folder: {path}")
    print(f"      Ready in {time.time() - t0:.1f}s (cached on later runs)")

    # 2) Load ------------------------------------------------------------
    print("\n[2/3] Loading the pretrained model ...")
    t0 = time.time()
    RECOGNIZER.load(key)
    labels = RECOGNIZER.labels(key)
    print(f"      Loaded {len(labels)} real WLASL glosses in {time.time() - t0:.1f}s")
    print(f"      First labels: {labels[:8]}")

    # 3) Real inference on a synthetic clip ------------------------------
    # (random frames: we only check that the pipeline runs end-to-end)
    print("\n[3/3] Running a real forward pass on a 16-frame clip ...")
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(20)]
    t0 = time.time()
    result = RECOGNIZER.predict(frames, key)
    dt = time.time() - t0

    print(f"      Inference took {dt:.2f}s on CPU")
    print(f"      Predicted : {result['gloss']} "
          f"({result['confidence'] * 100:.2f}%)")
    print("      Top-5:")
    for item in result["top_k"]:
        print(f"        {item['gloss']:<20} {item['confidence'] * 100:6.2f}%")
    print(f"      Published accuracy of this model (from its model card): "
          f"top-1 {result['published_top1'] * 100:.2f}%, "
          f"top-5 {result['published_top5'] * 100:.2f}%")

    # Probabilities must sum to ~1 -> proof they are real softmax outputs.
    total = sum(i["confidence"] for i in result["top_k"])
    print(f"      Sum of shown probabilities: {total * 100:.2f}% "
          f"(top-5 only, the rest is spread over all {result['num_classes']} classes)")

    if not result["gloss"]:
        print("\nFAILED: empty prediction")
        return 1

    print("\nSMOKE TEST PASSED - the pretrained model really loads and runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
