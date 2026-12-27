"""
Entry point for the Two-Way ASL Recognition & Translation System.

    python run.py

Starts the FastAPI backend (which also serves the web UI) on http://127.0.0.1:8000
and automatically starts downloading/loading the pretrained recognition model.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure the project root is on the path no matter where you run this from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402

from backend import config  # noqa: E402


def main() -> None:
    print("=" * 72)
    print("  Two-Way ASL Recognition & Translation System")
    print("=" * 72)
    print(f"  UI:        http://{config.HOST}:{config.PORT}")
    print(f"  API docs:  http://{config.HOST}:{config.PORT}/docs")
    print(f"  Models:    {config.MODELS_DIR}")
    print("  The pretrained model downloads on first run (about 345 MB).")
    print("  Press Ctrl+C to stop.")
    print("=" * 72)

    uvicorn.run("backend.app:app", host=config.HOST, port=config.PORT, reload=False)


if __name__ == "__main__":
    main()
