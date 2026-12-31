"""
Sign recognition using the pretrained VideoMAE / WLASL models.

The weights are NOT trained here - they are downloaded from Hugging Face and
loaded as-is. This module only:
    1. loads the pretrained model,
    2. converts a list of RGB video frames into the format the model expects,
    3. runs one forward pass and returns the probabilities.

Every number returned (including the published accuracy shown in the UI) comes
from the model's own configuration / test_results.json - nothing is invented.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional

import numpy as np

from . import config, model_manager


class RecognitionError(RuntimeError):
    """Raised when the model cannot be loaded or a prediction fails."""


class SignRecognizer:
    """Lazy, thread-safe wrapper around a pretrained video classifier."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: Dict[str, object] = {}        # key -> model
        self._processors: Dict[str, object] = {}    # key -> image processor
        self._labels: Dict[str, List[str]] = {}     # key -> gloss labels
        self._load_errors: Dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load(self, key: str) -> None:
        """Download (if needed) and load a model. Caller must hold the lock."""
        if key in self._models:
            return
        if key not in config.MODELS:
            raise RecognitionError(f"Unknown model '{key}'.")

        info = config.MODELS[key]

        try:
            # Make sure the weights are on disk (downloads on first run).
            folder = model_manager.download_model(key)
        except model_manager.ModelDownloadError as exc:
            raise RecognitionError(str(exc)) from exc

        try:
            from transformers import (AutoImageProcessor,
                                      AutoModelForVideoClassification)

            processor = AutoImageProcessor.from_pretrained(folder)
            model = AutoModelForVideoClassification.from_pretrained(folder)
            model.eval()
        except Exception as exc:                      # noqa: BLE001
            msg = (f"Could not load the pretrained model '{info['label']}'. "
                   f"Try deleting the folder '{folder}' and restart to "
                   f"re-download it. Technical detail: {exc}")
            self._load_errors[key] = msg
            raise RecognitionError(msg) from exc

        # Label list comes straight from the model config (real WLASL glosses).
        # Some configs serialise the keys as strings ("0", "1", ...), so index
        # them defensively instead of assuming int keys.
        id2label = model.config.id2label or {}
        by_index: Dict[int, str] = {}
        for raw_index, raw_label in id2label.items():
            try:
                by_index[int(raw_index)] = str(raw_label)
            except (TypeError, ValueError):
                continue
        num_labels = int(getattr(model.config, "num_labels", 0) or 0) or len(by_index)
        labels = [by_index.get(i, str(i)) for i in range(num_labels)]

        self._models[key] = model
        self._processors[key] = processor
        self._labels[key] = labels
        self._load_errors.pop(key, None)

    def load(self, key: str) -> None:
        """Public, thread-safe load."""
        with self._lock:
            self._load(key)

    def is_loaded(self, key: str) -> bool:
        return key in self._models

    def labels(self, key: str) -> List[str]:
        with self._lock:
            self._load(key)
            return list(self._labels[key])

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sample_frames(frames: List[np.ndarray], num_frames: int,
                       start_frac: float = 0.0,
                       end_frac: float = 1.0) -> np.ndarray:
        """
        Uniformly sample exactly `num_frames` frames from one temporal window
        of the clip (`[start_frac, end_frac]` of its length).

        VideoMAE is trained with 16 frames, so we must always feed 16. When the
        window holds fewer than 16 frames the indices are still spread across
        the whole window (linspace), so the repeats are interleaved instead of
        being piled up as a static tail - a frozen tail reads as "no motion"
        to a temporal model and costs accuracy.
        """
        frames = [f for f in frames if f is not None]
        if not frames:
            raise RecognitionError("No video frames were received from the browser.")

        count = len(frames)
        lo = int(round(start_frac * (count - 1)))
        hi = int(round(end_frac * (count - 1)))
        window = frames[lo:hi + 1] or frames

        n = len(window)
        idx = np.linspace(0, n - 1, num_frames).round().astype(int)
        picked = [window[i] for i in idx]

        return np.stack(picked, axis=0)              # (T, H, W, 3) uint8

    @staticmethod
    def _temporal_windows(num_crops: int) -> List[tuple]:
        """Temporal windows used for test-time augmentation.

        Crop 0 always covers the whole clip (that is the plain prediction);
        the extra crops are 80% windows spread over the clip, so a sign that
        is only visible in part of the recording still gets a full vote.
        Deterministic on purpose: the evaluation must be reproducible.
        """
        if num_crops <= 1:
            return [(0.0, 1.0)]
        windows = [(0.0, 1.0)]
        span = 0.8
        if num_crops == 2:
            # whole clip + one right-aligned 80% window (a left-aligned pair
            # would give the end of the sign no vote at all).
            windows.append((1.0 - span, 1.0))
            return windows
        for i in range(num_crops - 1):
            start = (1.0 - span) * (i / (num_crops - 2))
            windows.append((start, start + span))
        return windows

    def predict(self, frames: List[np.ndarray], key: str,
                temporal_crops: int = 1) -> Dict:
        """
        Run the pretrained model on a clip.

        Parameters
        ----------
        frames : list of RGB uint8 arrays with shape (H, W, 3)
        key    : model key ("wlasl100" or "wlasl2000")
        temporal_crops : how many temporal windows to average over.
                         1 = a single pass (interactive use), 3 = test-time
                         augmentation (better accuracy, ~3x slower).

        Returns a dictionary with the predicted gloss, the confidence and the
        top-5 alternatives - all computed from the real model probabilities.
        """
        info = config.MODELS[key]
        crops = max(1, int(temporal_crops))

        with self._lock:
            self._load(key)
            model = self._models[key]
            processor = self._processors[key]
            labels = self._labels[key]

            # ---- 1) preprocessing of every temporal window ---------------
            windows = self._temporal_windows(crops)
            videos = [self._sample_frames(frames, info["num_frames"], lo, hi)
                      for lo, hi in windows]
            for video in videos:
                if video.ndim != 4 or video.shape[-1] != 3:
                    raise RecognitionError(
                        "Received frames with an unexpected shape.")
            videos = [video.astype(np.uint8) for video in videos]

            # ---- 2) forward pass (one per window) -----------------------
            start = time.time()
            total = None
            try:
                import torch

                for video in videos:
                    try:
                        inputs = processor(videos=[video], return_tensors="pt")
                    except TypeError:
                        # Older processor versions used a positional argument.
                        inputs = processor([video], return_tensors="pt")
                    with torch.no_grad():
                        outputs = model(**inputs)
                    logits = outputs.logits.detach().cpu().numpy()[0]
                    probs = self._softmax(logits)
                    total = probs if total is None else total + probs
            except RecognitionError:
                raise
            except Exception as exc:                  # noqa: BLE001
                raise RecognitionError(
                    f"The model failed while processing the video: {exc}"
                ) from exc
            elapsed = time.time() - start

            # ---- 3) average the probabilities over the windows ---------
            probs = total / len(videos)
            if len(labels) < probs.size:
                labels = list(labels) + [str(i) for i in
                                         range(len(labels), probs.size)]

        order = np.argsort(probs)[::-1]
        top_k = [
            {
                "gloss": labels[int(i)],
                "confidence": float(probs[int(i)]),
            }
            for i in order[:5]
            if float(probs[int(i)]) >= config.MIN_CONFIDENCE_DISPLAY
        ]
        if not top_k and len(order):
            i = int(order[0])
            top_k = [{"gloss": labels[i], "confidence": float(probs[i])}]

        # Unfiltered top-5: the evaluation harness needs every rank, not only
        # the ones the dashboard chooses to display.
        top5 = [{"gloss": labels[int(i)], "confidence": float(probs[int(i)])}
                for i in order[:5]]

        best = top_k[0]

        return {
            "gloss": best["gloss"],
            "confidence": best["confidence"],
            "top_k": top_k,
            "top5": top5,
            "temporal_crops": crops,
            "model_key": key,
            "model_label": info["label"],
            "architecture": info["architecture"],
            "num_classes": info["num_classes"],
            "num_input_frames": int(info["num_frames"]),
            "inference_seconds": round(elapsed, 3),
            "published_top1": info["published_top1"],
            "published_top5": info["published_top5"],
            "source": info["source"],
            "license": info["license"],
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        e = np.exp(x)
        return e / e.sum()


# Singleton used by the API layer.
RECOGNIZER = SignRecognizer()
