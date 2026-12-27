"""Timing experiment: warm inference cost for 16 / 8 / 4 input frames."""
import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config, model_manager
from backend.recognizer import RECOGNIZER

key = config.DEFAULT_MODEL_KEY
RECOGNIZER.load(key)
model = RECOGNIZER._models[key]
processor = RECOGNIZER._processors[key]

rng = np.random.default_rng(0)
all_frames = [rng.integers(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(16)]

import torch


def run(n: float) -> float:
    clip = np.stack(all_frames[:n], axis=0)
    try:
        inputs = processor(videos=[clip], return_tensors="pt")
    except TypeError:
        inputs = processor([clip], return_tensors="pt")
    t0 = time.time()
    with torch.inference_mode():
        model(**inputs)
    return time.time() - t0


run(16)  # warm up
for n in (16, 8, 4, 2):
    try:
        times = [run(n) for _ in range(3)]
        print(f"{n:2d} frames: best {min(times):.2f}s  worst {max(times):.2f}s")
    except Exception as exc:
        print(f"{n:2d} frames: FAILED -> {type(exc).__name__}: {str(exc)[:140]}")
