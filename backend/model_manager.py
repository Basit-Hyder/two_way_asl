"""
Downloads and caches the pretrained ASL recognition weights.

The weights are stored in models/ and downloaded on first use from Hugging
Face. Every failure (no internet, disk error, missing file) is converted into
a clear, human readable message instead of a stack trace.
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from . import config


class ModelDownloadError(RuntimeError):
    """Raised when a model cannot be downloaded or a file is missing."""


# Which files are already present on disk: {repo_id: [filenames]}
_cache_lock = threading.Lock()
_status: Dict[str, str] = {}      # repo_id -> "missing" | "downloading" | "ready" | "error"
_errors: Dict[str, str] = {}      # repo_id -> last error message
_repo_locks: Dict[str, threading.Lock] = {}   # one download at a time per repo


def _repo_lock(repo_id: str) -> threading.Lock:
    """Per-repository mutex so two threads never download the same repo."""
    with _cache_lock:
        lock = _repo_locks.get(repo_id)
        if lock is None:
            lock = _repo_locks[repo_id] = threading.Lock()
        return lock


def _hub_download(repo_id: str, filename: str, models_dir: str):
    """Download one file with huggingface_hub (falls back to plain urllib)."""
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=models_dir,
        )
    except ImportError:
        # Very old environment without huggingface_hub -> use urllib.
        import os
        import urllib.request

        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        dest = os.path.join(models_dir, filename)
        os.makedirs(models_dir, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        return dest


def model_dir(key: str) -> str:
    """Local folder that holds the weights for a model key."""
    info = config.MODELS[key]
    # Use the repo id as folder name so two models never overwrite each other.
    folder = config.MODELS_DIR / info["repo_id"].replace("/", "__")
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def local_file(key: str, filename: str) -> str:
    import os

    return os.path.join(model_dir(key), filename)


def is_downloaded(key: str) -> bool:
    """True when every required file is present and non-empty."""
    import os

    info = config.MODELS[key]
    for fname in info["files"]:
        path = local_file(key, fname)
        if not os.path.exists(path) or os.path.getsize(path) < 100:
            return False
    return True


def download_model(key: str, progress_callback=None) -> str:
    """
    Make sure all weights for `key` are on disk. Returns the model folder.

    Safe to call repeatedly - already downloaded files are skipped.
    Raises ModelDownloadError with a friendly message on failure.
    """
    if key not in config.MODELS:
        raise ModelDownloadError(f"Unknown model '{key}'.")

    info = config.MODELS[key]
    folder = model_dir(key)
    repo_id = info["repo_id"]

    # Serialize per repository: a second caller waits here, then finds nothing
    # missing and returns instead of racing the first download.
    with _repo_lock(repo_id):
        missing: List[str] = []
        for fname in info["files"]:
            path = local_file(key, fname)
            import os

            if not os.path.exists(path) or os.path.getsize(path) < 100:
                missing.append(fname)

        # Nothing to do -> never flip the status to "downloading", otherwise a
        # fully cached model briefly reports itself as in-flight and the UI
        # blocks recognition for no reason.
        if not missing:
            with _cache_lock:
                _status[repo_id] = "ready"
                _errors.pop(repo_id, None)
            return folder

        with _cache_lock:
            _status[repo_id] = "downloading"

        try:
            for fname in missing:
                if progress_callback:
                    progress_callback(f"Downloading {fname} ...")
                _hub_download(repo_id, fname, folder)

                # Verify the file really arrived.
                import os

                path = local_file(key, fname)
                if not os.path.exists(path) or os.path.getsize(path) < 100:
                    raise ModelDownloadError(
                        f"File '{fname}' was not downloaded correctly. "
                        "Check your internet connection and try again."
                    )
        except ModelDownloadError as exc:
            with _cache_lock:
                _status[repo_id] = "error"
                _errors[repo_id] = str(exc)
            raise
        except Exception as exc:                      # noqa: BLE001
            msg = (
                f"Could not download the pretrained model '{info['label']}' "
                f"({repo_id}). Check your internet connection. "
                f"Technical detail: {exc}"
            )
            with _cache_lock:
                _status[repo_id] = "error"
                _errors[repo_id] = msg
            raise ModelDownloadError(msg) from exc

        with _cache_lock:
            _status[repo_id] = "ready"
            _errors.pop(repo_id, None)
    return folder


def status(key: str) -> Dict[str, str]:
    """Status report used by the /api/status endpoint."""
    info = config.MODELS[key]
    repo_id = info["repo_id"]
    with _cache_lock:
        state = _status.get(repo_id, "ready" if is_downloaded(key) else "missing")
        error = _errors.get(repo_id)
    return {
        "key": key,
        "state": state,
        "error": error,
        "downloaded": is_downloaded(key),
        "path": model_dir(key),
    }


def ensure_default_model(progress_callback=None) -> str:
    """Download the default model at startup (idempotent)."""
    return download_model(config.DEFAULT_MODEL_KEY, progress_callback=progress_callback)
