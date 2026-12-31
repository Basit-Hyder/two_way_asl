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
import re
import shutil
import subprocess
import sys
import threading
import time
from importlib import metadata as importlib_metadata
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
# The startup warmup thread and the /api/model/load worker both write this
# dict; serialize every mutation so a reader can never see e.g. one model's
# state with another model's message/key.
_WARMUP_LOCK = threading.Lock()


def _warmup_set(**fields) -> None:
    with _WARMUP_LOCK:
        WARMUP.update(fields)


def _warmup_default_model() -> None:
    """Download + load the default model in the background at startup.

    The requirement is that the model loads automatically when the app starts;
    doing it in a thread keeps the server responsive while 345 MB downloads.
    """
    key = config.DEFAULT_MODEL_KEY
    _warmup_set(state="loading",
                message=f"Downloading/loading {config.MODELS[key]['label']} ...",
                key=key)
    try:
        model_manager.download_model(key,
                                     progress_callback=lambda m: _warmup_set(message=m))
        RECOGNIZER.load(key)
        _warmup_set(state="ready", key=key,
                    message=f"{config.MODELS[key]['label']} is loaded and ready.")
    except Exception as exc:                       # noqa: BLE001 - surfaced to the UI
        _warmup_set(state="error", message=str(exc), key=key)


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


_PRED_LOG = config.PROJECT_ROOT / "logs" / "predictions.jsonl"


def _log_prediction(record: dict) -> None:
    """Append one JSON line to logs/predictions.jsonl - the live-test audit
    trail: every recognition attempt (result or error) with timestamp, so a
    session in the user's own browser can be reviewed after the fact.
    Never raises: logging must not be able to break recognition.
    """
    try:
        _PRED_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with _PRED_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


@app.post("/api/recognize")
def api_recognize(req: RecognizeRequest) -> dict:
    """Feature B: video frames -> pretrained WLASL model -> gloss + confidence.

    Wraps _recognize_impl and appends every attempt (success or HTTP error)
    to logs/predictions.jsonl for after-the-fact review of live tests.
    """
    try:
        result = _recognize_impl(req)
    except HTTPException as exc:
        _log_prediction({"error": str(exc.detail),
                         "model": req.model or config.DEFAULT_MODEL_KEY,
                         "frames": len(req.frames or [])})
        raise
    _log_prediction({
        "error": None,
        "gloss": result["gloss"],
        "confidence": round(float(result["confidence"]), 4),
        "top5": [[t["gloss"], round(float(t["confidence"]), 4)]
                 for t in result["top5"]],
        "seconds": result["inference_seconds"],
        "frames": result["frames_received"],
        "model": result["model_key"],
        "temporal_crops": result["temporal_crops"],
    })
    return result


def _recognize_impl(req: RecognizeRequest) -> dict:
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
    # Mixed resolutions (only reachable by non-browser clients) would blow up
    # np.stack inside the model as a bare ValueError -> surface a clean 400.
    shapes = {f.shape for f in frames}
    if len(shapes) > 1:
        raise HTTPException(
            status_code=400,
            detail="All frames must share one resolution, got: " +
                   ", ".join(f"{s[1]}x{s[0]}" for s in sorted(shapes)))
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
    # FastAPI only guarantees List[List[float]] - a short inner row (e.g. [x])
    # would crash normalize_landmarks with IndexError -> 500 instead of 400.
    bad = next((i for i, p in enumerate(req.landmarks)
                if not isinstance(p, (list, tuple)) or len(p) < 2), None)
    if bad is not None:
        raise HTTPException(
            status_code=400,
            detail=f"Landmark {bad} must be [x, y] or [x, y, z].")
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
        _warmup_set(state="loading", key=key,
                    message=f"Downloading/loading {config.MODELS[key]['label']} ...")
        try:
            model_manager.download_model(
                key, progress_callback=lambda m: _warmup_set(message=m))
            RECOGNIZER.load(key)
            _warmup_set(state="ready", key=key,
                        message=f"{config.MODELS[key]['label']} is loaded and ready.")
        except Exception as exc:                   # noqa: BLE001
            _warmup_set(state="error", key=key, message=str(exc))

    if RECOGNIZER.is_loaded(key):
        _warmup_set(state="ready", key=key,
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
# Update Center:  status  /  log  /  run  (pull code, retrain letter model)
# --------------------------------------------------------------------------- #
UPDATE_JOB: dict = {
    "state": "idle",          # idle | running | done | error
    "action": None,           # pull | retrain
    "progress": 0,            # 0..100
    "log": [],                # [{"t": "...", "msg": "...", "level": "info|ok|err"}]
    "started": None,
    "finished": None,
}
_UPDATE_LOCK = threading.Lock()
_LOG_LIMIT = 600

# Packages the app needs; checked in one pass by the health report.
_REQUIRED_DIST = [
    ("fastapi", "FastAPI"), ("uvicorn", "uvicorn"), ("numpy", "NumPy"),
    ("opencv-python", "OpenCV"), ("mediapipe", "MediaPipe"),
    ("scikit-learn", "scikit-learn"), ("joblib", "joblib"),
    ("pandas", "pandas"), ("pyarrow", "pyarrow"), ("torch", "PyTorch"),
    ("transformers", "transformers"), ("huggingface-hub", "huggingface_hub"),
]

_DATASETS_DIR = config.PROJECT_ROOT / "datasets"
_EVAL_PATH = _DATASETS_DIR / "static_alphabet_eval.json"
_STATIC_MODEL = config.MODELS_DIR / "static_sign" / "model.pkl"
_STATIC_BACKUP_PRE = config.MODELS_DIR / "static_sign" / "model_pre_update.pkl"
_EVAL_BACKUP_PRE = _DATASETS_DIR / "static_alphabet_pre_update.json"
# meta.json travels with model.pkl (the trainer rewrites it too), and a
# stalled retrain must never leave the Update Center stuck on "running".
_STATIC_META = config.MODELS_DIR / "static_sign" / "meta.json"
_STATIC_META_BACKUP_PRE = config.MODELS_DIR / "static_sign" / "meta_pre_update.json"
_RETRAIN_TIMEOUT_S = 1800          # hard deadline: 30 minutes


def _ulog(msg: str, level: str = "info") -> None:
    """Append one line to the update log (thread-safe, capped)."""
    with _UPDATE_LOCK:
        UPDATE_JOB["log"].append(
            {"t": time.strftime("%H:%M:%S"), "msg": str(msg)[:4000], "level": level})
        if len(UPDATE_JOB["log"]) > _LOG_LIMIT:
            del UPDATE_JOB["log"][: len(UPDATE_JOB["log"]) - _LOG_LIMIT]


def _git(*args: str, timeout: int = 60):
    """Run a git command in the project root -> (rc, stdout, stderr)."""
    try:
        r = subprocess.run(["git", *args], cwd=config.PROJECT_ROOT,
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except FileNotFoundError:
        return 127, "", "git is not installed / not on PATH"
    except subprocess.TimeoutExpired:
        return 124, "", f"git {' '.join(args)} timed out"


def _dir_size_mb(path) -> float:
    if path.is_file():
        return round(path.stat().st_size / 1e6, 1)
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / 1e6, 1)
    return 0.0


def _dataset_status() -> list:
    """Presence + size of every dataset the two directions depend on."""
    pq = _DATASETS_DIR / "asl_alphabet" / "train-00000-of-00001.parquet"
    aslnow = _DATASETS_DIR / "asl_now_fingerspelling"
    robo = _DATASETS_DIR / "asl_letters"
    n_aslnow = len(list(aslnow.glob("*/*.json"))) if aslnow.exists() else 0
    n_robo = len(list(robo.glob("train_val/*/*.jpg"))) if robo.exists() else 0
    return [
        {"key": "marxulia", "label": "Marxulia ASL alphabet (images, HF)",
         "present": pq.exists(), "files": 1 if pq.exists() else 0,
         "size_mb": _dir_size_mb(pq)},
        {"key": "aslnow", "label": "ASLNow! fingerspelling landmarks (MIT)",
         "present": n_aslnow > 0, "files": n_aslnow,
         "size_mb": _dir_size_mb(aslnow)},
        {"key": "robo", "label": "Roboflow ASL letters (images, HF)",
         "present": n_robo > 0, "files": n_robo,
         "size_mb": _dir_size_mb(robo)},
        {"key": "wlasl", "label": "WLASL split + clips (sign → text)",
         "present": (_DATASETS_DIR / "wlasl_official_split.json").exists(),
         "files": 1 if (_DATASETS_DIR / "wlasl_official_split.json").exists() else 0,
         "size_mb": _dir_size_mb(_DATASETS_DIR / "wlasl_samples.json")},
        {"key": "aslg", "label": "ASLG-PC12 corpus (grammar)",
         "present": (_DATASETS_DIR / "aslg_pc12.parquet").exists(),
         "files": 1 if (_DATASETS_DIR / "aslg_pc12.parquet").exists() else 0,
         "size_mb": _dir_size_mb(_DATASETS_DIR / "aslg_pc12.parquet")},
    ]


def _model_status() -> dict:
    """Metrics of the trained A-Z letter model (from the eval JSON)."""
    out = {"trained": _STATIC_MODEL.exists(),
           "size_mb": _dir_size_mb(_STATIC_MODEL)}
    if _EVAL_PATH.exists():
        try:
            ev = json.loads(_EVAL_PATH.read_text(encoding="utf-8"))
            out.update({
                "top1": ev.get("top1_pct"), "top3": ev.get("top3_pct"),
                "n_train": ev.get("n_train"), "n_test": ev.get("n_test"),
                "n_samples": ev.get("n_with_hand"),
                "sources": ev.get("sources", []),
                "per_source": ev.get("per_source_test", {}),
                "weakest": sorted(
                    (v * 100, k) for k, v in
                    ev.get("per_class_recall", {}).items())[:3],
            })
        except (OSError, ValueError):
            out["error"] = "datasets/static_alphabet_eval.json is unreadable"
    if _STATIC_META.exists():
        try:
            m = json.loads(_STATIC_META.read_text(encoding="utf-8"))
            out["trained_at"] = m.get("trained_at")
        except (OSError, ValueError):
            pass
    return out


def _deps_status() -> list:
    out = []
    for dist, label in _REQUIRED_DIST:
        try:
            out.append({"name": label, "ok": True,
                        "version": importlib_metadata.version(dist)})
        except importlib_metadata.PackageNotFoundError:
            out.append({"name": label, "ok": False, "version": None})
    return out


@app.get("/api/update/status")
def update_status() -> dict:
    """Everything the Update Center tab shows, in one call."""
    rc, sha, _ = _git("rev-parse", "--short", "HEAD")
    commit = sha if rc == 0 else None
    _, msg, _ = _git("log", "-1", "--pretty=%s") if commit else (1, "", "")
    _, date, _ = _git("log", "-1", "--pretty=%ci") if commit else (1, "", "")
    _, branch, _ = _git("rev-parse", "--abbrev-ref", "HEAD")
    _, remote, _ = _git("remote", "get-url", "origin")
    _, dirty_out, _ = _git("status", "--porcelain")

    datasets = _dataset_status()
    model = _model_status()
    deps = _deps_status()

    issues = []
    missing = [d["label"] for d in datasets if not d["present"]]
    if missing:
        issues.append("Missing datasets: " + ", ".join(missing))
    if not model.get("trained"):
        issues.append("Letter model not trained yet")
    bad_deps = [d["name"] for d in deps if not d["ok"]]
    if bad_deps:
        issues.append("Missing packages: " + ", ".join(bad_deps))
    if not commit:
        issues.append("Not a git checkout (cannot pull updates)")

    with _UPDATE_LOCK:
        job = {"state": UPDATE_JOB["state"], "action": UPDATE_JOB["action"],
               "progress": UPDATE_JOB["progress"]}

    return {
        "git": {"commit": commit, "message": msg, "date": date,
                "branch": branch, "remote": remote, "dirty": bool(dirty_out)},
        "datasets": datasets,
        "model": model,
        "deps": deps,
        "issues": issues,
        "healthy": not issues,
        "job": job,
    }


@app.get("/api/update/log")
def update_log() -> dict:
    """Poll target while a pull/retrain job is running."""
    with _UPDATE_LOCK:
        return {"state": UPDATE_JOB["state"], "action": UPDATE_JOB["action"],
                "progress": UPDATE_JOB["progress"], "log": list(UPDATE_JOB["log"])}


class UpdateRequest(BaseModel):
    action: str = Field(..., description="'pull' or 'retrain'")


def _read_top1() -> Optional[float]:
    try:
        return float(json.loads(_EVAL_PATH.read_text(encoding="utf-8"))["top1_pct"])
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _pull_worker() -> None:
    try:
        _ulog("Fetching latest commits from GitHub …")
        rc, out, err = _git("fetch", "origin", "main")
        if rc != 0:
            raise RuntimeError(err or out or "git fetch failed")
        _ulog("Pulling (fast-forward only) …")
        rc, out, err = _git("pull", "--ff-only", "origin", "main")
        if rc != 0:
            raise RuntimeError(
                (err or out or "git pull failed") +
                "  →  local edits conflict; commit or stash them first.")
        _ulog(out or "Already up to date.", "ok")
        _, sha, _ = _git("rev-parse", "--short", "HEAD")
        _ulog(f"Now at commit {sha}. Refresh the page to apply UI changes; "
              "backend/data changes only take effect after a server restart "
              "(stop it, then run: python run.py).", "ok")
        UPDATE_JOB["progress"] = 100
        UPDATE_JOB["state"] = "done"
    except Exception as exc:                       # noqa: BLE001
        UPDATE_JOB["state"] = "error"
        _ulog(f"Pull failed: {exc}", "err")
    finally:
        UPDATE_JOB["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")


def _retrain_worker() -> None:
    """Re-run the 3-source letter pipeline; roll back if accuracy drops."""
    old_top1 = _read_top1()
    try:
        if _STATIC_MODEL.exists():
            shutil.copy2(_STATIC_MODEL, _STATIC_BACKUP_PRE)
        if _EVAL_PATH.exists():
            shutil.copy2(_EVAL_PATH, _EVAL_BACKUP_PRE)
        if _STATIC_META.exists():
            shutil.copy2(_STATIC_META, _STATIC_META_BACKUP_PRE)
        if old_top1 is not None:
            _ulog(f"Previous model: top-1 {old_top1}%. Retraining …")
        else:
            _ulog("Retraining letter model …")

        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "tools.build_static_alphabet",
             "--skip-refs"],
            cwd=config.PROJECT_ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace")

        # Watchdog: a stalled download must not leave this job "running"
        # forever (the Update buttons stay disabled until it finishes).
        timed_out = {"hit": False}

        def _kill_stalled() -> None:
            timed_out["hit"] = True
            proc.kill()

        killer = threading.Timer(_RETRAIN_TIMEOUT_S, _kill_stalled)
        killer.start()

        stage = 0
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            if "from cache" in line or ": ok," in line:
                stage = min(stage + 15, 55)
                UPDATE_JOB["progress"] = stage
            elif line.startswith("pooled:"):
                UPDATE_JOB["progress"] = 60
            else:
                m = re.match(r"Iteration (\d+),", line)
                if m:
                    pct = 60 + min(30.0, int(m.group(1)) / 150.0 * 30.0)
                    UPDATE_JOB["progress"] = max(UPDATE_JOB["progress"], pct)
                elif "TEST accuracy" in line:
                    UPDATE_JOB["progress"] = 92
                elif line.startswith("saved:"):
                    UPDATE_JOB["progress"] = 99
            # mediapipe/absl noise is not useful in the UI log
            if not (line.startswith("W0000") or line.startswith("WARNING:")
                    or line.startswith("INFO:")):
                _ulog(line)
        rc = proc.wait()
        killer.cancel()
        if timed_out["hit"]:
            raise RuntimeError(
                f"trainer produced no output for {_RETRAIN_TIMEOUT_S // 60} "
                "minutes and was stopped (network stall?). The previous model "
                "is still in place.")
        if rc != 0:
            raise RuntimeError(f"trainer exited with code {rc}")

        new_top1 = _read_top1()
        if old_top1 is not None and new_top1 is not None and new_top1 < old_top1:
            # Restore every artifact the trainer rewrote; a missing backup
            # (first-ever training) simply means nothing to roll back to.
            for src, dst in ((_STATIC_BACKUP_PRE, _STATIC_MODEL),
                             (_EVAL_BACKUP_PRE, _EVAL_PATH),
                             (_STATIC_META_BACKUP_PRE, _STATIC_META)):
                if src.exists():
                    shutil.copy2(src, dst)
            _ulog(f"New model {new_top1}% < previous {old_top1}% → "
                  "rolled back to the previous model.", "err")
        else:
            _ulog(f"New model kept: top-1 {new_top1}% "
                  f"(previous {old_top1}%)", "ok")
        try:
            STATIC_SIGN.reload()                   # serve the new model now
            _ulog("Letter model hot-reloaded — no server restart needed.", "ok")
        except Exception as exc:                   # noqa: BLE001
            _ulog(f"Reload note: {exc} (restart the server to pick it up)",
                  "err")
        UPDATE_JOB["progress"] = 100
        UPDATE_JOB["state"] = "done"
    except Exception as exc:                       # noqa: BLE001
        UPDATE_JOB["state"] = "error"
        _ulog(f"Retrain failed: {exc}", "err")
    finally:
        UPDATE_JOB["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")


@app.post("/api/update/run")
def update_run(req: UpdateRequest) -> dict:
    """Start a background 'pull' or 'retrain' job (one at a time)."""
    action = req.action.strip().lower()
    if action not in ("pull", "retrain"):
        raise HTTPException(status_code=400,
                            detail="action must be 'pull' or 'retrain'.")
    with _UPDATE_LOCK:
        if UPDATE_JOB["state"] == "running":
            raise HTTPException(status_code=409,
                                detail="An update is already running.")
        UPDATE_JOB.update(state="running", action=action, progress=0,
                          log=[], started=time.strftime("%Y-%m-%d %H:%M:%S"),
                          finished=None)
    _ulog(f"— {action} started —")
    worker = _pull_worker if action == "pull" else _retrain_worker
    threading.Thread(target=worker, daemon=True).start()
    return {"accepted": True, "action": action}


# --------------------------------------------------------------------------- #
# Static frontend (mounted last so /api/* wins)
# --------------------------------------------------------------------------- #
app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host=config.HOST, port=config.PORT, reload=False)
