"""
Configuration for the Two-Way ASL Recognition & Translation System.

Everything that points to a file, a folder or an external model lives here so
the rest of the code never hardcodes paths.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

ASL_SIGNS_FILE = DATA_DIR / "asl_signs.json"          # avatar animation library
SENTENCES_FILE = DATA_DIR / "sentences.json"          # phrasebook (sentence -> ASL gloss)
WORDLIST_FILE = DATA_DIR / "wordlist.txt"             # English word list (tools/build_wordlist.py)
LEXICON_FILE = DATA_DIR / "lexicon.json"              # corpus-trained word -> gloss map (tools/build_lexicon.py)
# NOTE: the WLASL gloss labels are read from the downloaded model's own
# config.json, so they can never drift out of sync with the weights.

# --------------------------------------------------------------------------- #
# Pretrained recognition models (downloaded automatically from Hugging Face).
#
# IMPORTANT: these are REAL, publicly published weights. Each entry records the
# accuracy published by its own model card / test_results.json so the app never
# displays an invented number.
# --------------------------------------------------------------------------- #
MODELS = {
    "wlasl100": {
        "key": "wlasl100",
        "label": "WLASL-100 (fast, recommended)",
        "repo_id": "Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8",
        "architecture": "VideoMAE-Base (video transformer)",
        "num_classes": 100,
        "num_frames": 16,
        "image_size": 224,
        # Published in the model's own test_results.json on Hugging Face.
        "published_top1": 0.5697674418604651,
        "published_top5": 0.8217054263565892,
        "published_f1": 0.5385868653310515,
        "license": "CC-BY-NC-4.0",
        "source": "https://huggingface.co/Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8",
        "trained_on": "WLASL (Word-Level American Sign Language) subset of 100 glosses",
        "files": ["config.json", "preprocessor_config.json", "model.safetensors"],
        "size_mb": 345,
        "default": True,
    },
    "wlasl2000": {
        "key": "wlasl2000",
        "label": "WLASL-2000 (large vocabulary, harder)",
        "repo_id": "Shawon16/VideoMAE_WLASL_2000_200_epochs_p20_SR_8_kinetics",
        "architecture": "VideoMAE-Base (video transformer)",
        "num_classes": 2000,
        "num_frames": 16,
        "image_size": 224,
        # Published in the model's own test_results.json on Hugging Face.
        "published_top1": 0.06879777623349548,
        "published_top5": 0.12404447533009035,
        "published_f1": 0.05917027918417773,
        "license": "CC-BY-NC-4.0",
        "source": "https://huggingface.co/Shawon16/VideoMAE_WLASL_2000_200_epochs_p20_SR_8_kinetics",
        "trained_on": "WLASL (Word-Level American Sign Language) subset of 2000 glosses",
        "files": ["config.json", "preprocessor_config.json", "model.safetensors"],
        "size_mb": 351,
        "default": False,
    },
}

DEFAULT_MODEL_KEY = next(k for k, v in MODELS.items() if v["default"])

# --------------------------------------------------------------------------- #
# Recognition settings
# --------------------------------------------------------------------------- #
# NOTE: the browser sends 16 frames spread over 3.2 s (frontend CAPTURE_MS);
# there is deliberately no server-side clip-length setting anymore.
MIN_CONFIDENCE_DISPLAY = 0.02  # hide probabilities below 2% from the top-5 list

# Server
HOST = os.environ.get("ASL_HOST", "127.0.0.1")
PORT = int(os.environ.get("ASL_PORT", "8000"))
