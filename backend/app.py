"""
FastAPI server for the Two-Way ASL Recognition & Translation System.

Two directions are exposed:

    Feature A   POST /api/translate    English text  -> ASL sign sequence (for the 3D avatar)
    Feature B   POST /api/recognize    webcam frames -> WLASL gloss + real confidence

Everything else (/api/status, /api/sentences, /api/vocabulary, /api/model/load)
feeds the dashboard. The static frontend is served from the same process.

Run with:   python run.py     (or:  python -m uvicorn backend.app:app --port 8000)
"""

from __future__ import annotations

import base64
import json
import threading
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, model_manager
from .recognizer import RECOGNIZER, RecognitionError
from .static_sign import STATIC_SIGN, StaticSignError
from .text_to_sign import translate_text, load_signs, load_sentences

# --------------------------------------------------------------------------- #
# App state
# --------------------------------------------------------------------------- #
WARMUP = {"state": "idle", "message": "Server just started.", "key": config.DEFAULT_MODEL_KEY}


def _warmup_default_model() -> None:
    """Download + load the default model in the background at startup.

    The requirement is that the model loads automatically when the app starts;
    doing it in a thread keeps the server responsive while 345 MB downloads.
    """
    key = config.DEFAULT_MODEL_KEY
    WARMUP.update(state="loading",
                  message=f"Downloading/loading {config.MODELS[key]['label']} ...",
                  key=key)
    try:
        model_manager.download_model(key,
                                     progress_callback=lambda m: WARMUP.update(message=m))
        RECOGNIZER.load(key)
        WARMUP.update(state="ready",
                      message=f"{config.MODELS[key]['label']} is loaded and ready.")
    except Exception as exc:                       # noqa: BLE001 - surfaced to the UI
        WARMUP.update(state="error", message=str(exc), key=key)


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class TranslateRequest(BaseModel):
    text: str = Field(..., max_length=600, description="English sentence to translate")


class RecognizeRequest(BaseModel):
    frames: List[str] = Field(..., max_length=64,
                              description="Video frames as data:image/jpeg;base64,... URLs")
    model: Optional[str] = None    # default model when omitted
    temporal_crops: int = Field(1, ge=1, le=4,
                                description="Temporal windows to average over: "
                                            "1 = fast, 3 = test-time augmentation (better)")


class ModelKeyRequest(BaseModel):
    key: Optional[str] = None


class StaticRecognizeRequest(BaseModel):
    landmarks: List[List[float]] = Field(
        ..., max_length=64,
        description="21 hand landmarks as [x, y, z] (MediaPipe normalized coords)")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
app = FastAPI(title="Two-Way ASL Recognition & Translation System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # local demo app
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_warmup_default_model, daemon=True).start()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _decode_frame(data_url: str) -> np.ndarray:
    """Decode one base64 JPEG/PNG frame into an RGB uint8 array."""
    import cv2

    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
    except Exception as exc:                       # noqa: BLE001
        raise HTTPException(status_code=400,
                            detail=f"A video frame could not be decoded: {exc}") from exc
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400,
                            detail="A video frame was not a valid JPEG/PNG image.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _library_stats() -> dict:
    signs = load_signs()
    return {
        "signs": len(signs.get("signs", {})),
        "handshapes": len(signs.get("handshapes", {})),
        "alphabet": len(signs.get("alphabet", {})),
        "sentences": len(load_sentences()),
        "disclaimer": signs.get("meta", {}).get("disclaimer", ""),
    }


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict:
    """Tiny liveness probe used by tools and container managers."""
    return {"status": "ok", "app": "two-way-asl"}


@app.get("/api/status")
def status() -> dict:
    """Everything the dashboard needs to render honestly, in one call."""
    models = []
    for key, info in config.MODELS.items():
        st = model_manager.status(key)
        models.append({
            "key": key,
            "label": info["label"],
            "source": info["source"],
            "license": info["license"],
            "architecture": info["architecture"],
            "num_classes": info["num_classes"],
            "num_frames": info["num_frames"],
            "size_mb": info["size_mb"],
            "trained_on": info["trained_on"],
            "published_top1": info["published_top1"],
            "published_top5": info["published_top5"],
            "published_f1": info["published_f1"],
            "downloaded": st["downloaded"],
            "state": st["state"],
            "error": st["error"],
            "loaded": RECOGNIZER.is_loaded(key),
        })
    try:
        library = _library_stats()
        library["categories"] = len(
            json.loads(config.DATA_DIR.joinpath("vocabulary.json").read_text(encoding="utf-8"))
            .get("categories", []))
    except Exception as exc:                       # noqa: BLE001
        library = {"error": f"Sign library problem: {exc}"}

    return {
        "app": "Two-Way ASL Recognition & Translation System",
        "version": "1.0.0",
        "default_model": config.DEFAULT_MODEL_KEY,
        "warmup": dict(WARMUP),
        "models": models,
        "library": library,
        "features": {
            "text_to_sign": True,      # Feature A: text/speech -> animated 3D avatar
            "sign_to_text": True,      # Feature B: webcam -> text -> speech
        },
    }


@app.post("/api/translate")
def api_translate(req: TranslateRequest) -> dict:
    """Feature A: English sentence -> ASL gloss + animation steps for the avatar."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Please type or say something first.")
    try:
        result = translate_text(text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    result["library"] = _library_stats()
    return result


@app.post("/api/recognize")
def api_recognize(req: RecognizeRequest) -> dict:
    """Feature B: video frames -> pretrained WLASL model -> gloss + confidence."""
    key = req.model or config.DEFAULT_MODEL_KEY
    if key not in config.MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model '{key}'.")

    if not req.frames:
        raise HTTPException(status_code=400,
                            detail="No video frames were received from the browser.")

    if not model_manager.is_downloaded(key):
        # NOTE: WARMUP is a single shared slot that tracks whichever model the
        # server happens to be loading right now. Only quote it when it really
        # is about *this* request's model, otherwise the user gets another
        # model's progress message (or a stale "ready").
        st = model_manager.status(key)
        warming_this = (WARMUP.get("key") == key and WARMUP.get("state") == "loading")
        if st["state"] == "downloading" or warming_this:
            detail = (WARMUP["message"] if warming_this
                      else f"Downloading {config.MODELS[key]['label']} ...")
            raise HTTPException(status_code=409,
                                detail=f"The pretrained model is still downloading. {detail}")
        if st["state"] == "error" and st.get("error"):
            raise HTTPException(status_code=409,
                                detail=f"Download failed for "
                                       f"'{config.MODELS[key]['label']}': {st['error']}")
        raise HTTPException(
            status_code=409,
            detail=f"Model weights for '{config.MODELS[key]['label']}' are missing. "
                   "Check your internet connection and press 'Reload model'.")

    frames = [_decode_frame(f) for f in req.frames]
    try:
        # temporal_crops=3 averages three overlapping windows over the clip
        # (test-time augmentation) - measurably better top-1, ~3x slower.
        result = RECOGNIZER.predict(frames, key,
                                    temporal_crops=req.temporal_crops)
    except RecognitionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result["frames_received"] = len(frames)
    result["input_size"] = [int(frames[0].shape[0]), int(frames[0].shape[1])]
    return result


@app.post("/api/recognize_static")
def api_recognize_static(req: StaticRecognizeRequest) -> dict:
    """Instant static-sign (alphabet) prediction from hand landmarks.

    Trained by tools/build_static_alphabet.py on a public A-Z dataset; runs
    in <1 ms on CPU so the UI can update a LIVE letter readout while the
    video model works on full signs.
    """
    if not STATIC_SIGN.available():
        raise HTTPException(
            status_code=503,
            detail="The static sign model is not trained yet. "
                   "Run: python -m tools.build_static_alphabet")
    if len(req.landmarks) != 21:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 21 hand landmarks, got {len(req.landmarks)}.")
    try:
        return STATIC_SIGN.predict(req.landmarks)
    except StaticSignError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/model/load")
def api_model_load(req: ModelKeyRequest) -> dict:
    """Download + load a model in the background (used by the model switcher)."""
    key = req.key or config.DEFAULT_MODEL_KEY
    if key not in config.MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model '{key}'.")

    def _worker() -> None:
        WARMUP.update(state="loading", key=key,
                      message=f"Downloading/loading {config.MODELS[key]['label']} ...")
        try:
            model_manager.download_model(
                key, progress_callback=lambda m: WARMUP.update(message=m))
            RECOGNIZER.load(key)
            WARMUP.update(state="ready", key=key,
                          message=f"{config.MODELS[key]['label']} is loaded and ready.")
        except Exception as exc:                   # noqa: BLE001
            WARMUP.update(state="error", key=key, message=str(exc))

    if RECOGNIZER.is_loaded(key):
        WARMUP.update(state="ready", key=key,
                      message=f"{config.MODELS[key]['label']} is loaded and ready.")
    else:
        threading.Thread(target=_worker, daemon=True).start()

    return {"accepted": True, "key": key, "warmup": dict(WARMUP)}


@app.get("/api/sentences")
def api_sentences() -> dict:
    """The sentence phrasebook (used for the example chips in the UI)."""
    out = []
    for key, entry in sorted(load_sentences().items()):
        out.append({
            "key": key,
            "display": entry.get("display", key),
            "gloss": entry["gloss"],
            "question": entry.get("question"),
            "note": entry.get("note", ""),
        })
    return {"count": len(out), "sentences": out}


@app.get("/api/vocabulary")
def api_vocabulary() -> dict:
    """Every sign the avatar can perform, grouped by category."""
    path = config.DATA_DIR / "vocabulary.json"
    if not path.exists():
        raise HTTPException(status_code=500, detail="data/vocabulary.json is missing.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/signs")
def api_signs() -> dict:
    """The full animation library (handshapes, signs, alphabet) for the avatar engine."""
    try:
        return load_signs()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------------------------------- #
# Static frontend (mounted last so /api/* wins)
# --------------------------------------------------------------------------- #
app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host=config.HOST, port=config.PORT, reload=False)
