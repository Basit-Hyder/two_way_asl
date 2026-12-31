"""
Static sign classifier (Phase 3): instant letter/gesture prediction from
MediaPipe hand landmarks.

Trained by tools/build_static_alphabet.py on the public HF dataset
Marxulia/asl_sign_languages_alphabets_v03 (ASL alphabet A-Z, 10,873 images).
The model and this module share the SAME normalization, so the browser's
landmarks are transformed exactly like the training features:

    wrist origin -> canonical rotation (wrist->middle-MCP aligned to +Y)
    -> unit scale -> 21 x (x, y) = 42 floats -> sklearn MLP -> softmax

Prediction is sub-millisecond on CPU, which is what makes a LIVE readout
possible while the 11-33 s VideoMAE model handles full signs.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import config

MODEL_PATH = config.MODELS_DIR / "static_sign" / "model.pkl"
# Below this confidence the UI shows the letter as uncertain instead of
# asserting a guess (a 26-way softmax always returns *something*).
MIN_CONFIDENCE_DISPLAY = 0.55


class StaticSignError(RuntimeError):
    """Raised when the static model is missing or a prediction fails."""


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """21 x (x, y[, z]) raw MediaPipe landmarks -> flat 42 normalized floats.

    Identical to tools/build_static_alphabet.normalize (that module imports
    this function so train and serve can never drift apart).
    """
    pts = np.asarray(landmarks, dtype=np.float64)[:, :2]
    pts = pts - pts[0]                                # wrist at origin
    axis = pts[9]                                     # wrist -> middle MCP
    ang = np.arctan2(axis[0], axis[1])                # angle from +Y
    c, s = np.cos(-ang), np.sin(-ang)
    pts = pts @ np.array([[c, -s], [s, c]]).T
    scale = np.abs(pts).max()
    if scale < 1e-6:
        raise StaticSignError("Landmarks are degenerate (all points identical).")
    return (pts / scale).astype(np.float32).reshape(-1)


class StaticSignClassifier:
    """Lazy, thread-safe wrapper around the trained sklearn model."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payload = None          # {"clf": ..., "meta": ...}

    # ------------------------------------------------------------------ #
    def available(self) -> bool:
        return Path(MODEL_PATH).exists()

    def _load(self) -> dict:
        if self._payload is None:
            if not self.available():
                raise StaticSignError(
                    "The static sign model has not been trained yet. "
                    "Run: python -m tools.build_static_alphabet")
            import joblib
            try:
                self._payload = joblib.load(MODEL_PATH)
            except Exception as exc:          # corrupt / partially-written file
                raise StaticSignError(
                    f"The static sign model file could not be read ({exc}). "
                    "Retrain it from the Update & Health tab."
                ) from exc
        return self._payload

    def load(self) -> dict:
        with self._lock:
            return self._load()

    def reload(self) -> dict:
        """Drop the cached payload and re-read model.pkl from disk.

        Used by the Update Center after a retrain so the running server
        serves the NEW model without a restart.
        """
        with self._lock:
            self._payload = None
            return self._load()

    def meta(self) -> dict:
        with self._lock:
            return dict(self._load().get("meta", {}))

    # ------------------------------------------------------------------ #
    def predict(self, landmarks: List[List[float]]) -> Dict:
        """21 x (x, y, z) raw landmarks -> letter + real probabilities."""
        with self._lock:
            payload = self._load()
        clf = payload["clf"]
        meta = payload.get("meta", {})
        labels: List[str] = meta.get("classes", [])

        feats = normalize_landmarks(np.asarray(landmarks, dtype=np.float64))
        if feats.size != 42:
            raise StaticSignError(
                f"Expected 21 landmarks, got shape {np.asarray(landmarks).shape}.")

        proba = clf.predict_proba(feats.reshape(1, -1))[0]
        order = np.argsort(proba)[::-1]
        top_k = [
            {"gloss": labels[int(i)] if int(i) < len(labels) else str(int(i)),
             "confidence": float(proba[int(i)])}
            for i in order[:5]
            if float(proba[int(i)]) >= MIN_CONFIDENCE_DISPLAY
        ]
        if not top_k and len(order):
            i = int(order[0])
            top_k = [{"gloss": labels[int(i)] if int(i) < len(labels) else str(int(i)),
                      "confidence": float(proba[int(i)])}]

        best = top_k[0]
        return {
            "gloss": best["gloss"],
            "confidence": best["confidence"],
            "top_k": top_k,
            "certain": bool(best["confidence"] >= MIN_CONFIDENCE_DISPLAY),
            "num_classes": int(len(labels) or proba.size),
            "model_label": "Static alphabet MLP (landmarks)",
            "published_top1": meta.get("test_accuracy"),
            "published_top3": meta.get("test_top3"),
            "dataset": meta.get("dataset", ""),
        }


# Singleton used by the API layer.
STATIC_SIGN = StaticSignClassifier()
