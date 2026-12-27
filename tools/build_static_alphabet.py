"""
Train the project's OWN static sign classifier (Phase 3) on a public dataset.

Dataset:  Marxulia/asl_sign_languages_alphabets_v03  (Hugging Face, ungated)
          ASL alphabet A-Z, 10,873 images, 74 MB parquet.

Why landmarks?  The live app already tracks 21 MediaPipe hand landmarks in the
browser, so training on the SAME representation means train and inference see
identical features - robust to lighting/background, and prediction is <1 ms on
CPU (the 11-33 s VideoMAE model keeps handling full signs).

Pipeline:
  1. download the parquet (cached under datasets/asl_alphabet/)
  2. run MediaPipe Hands over every image -> 21 x (x, y) landmarks
  3. normalize (wrist origin, unit scale, canonical rotation) + augment
  4. train an sklearn MLP, evaluate a held-out stratified test split
  5. save  models/static_sign/{model.pkl,meta.json}  +  datasets/static_alphabet_eval.json
  6. save the best sample per letter as a reference photo
     frontend/img/reference/letters/<X>.jpg  (merged into manifest.json)

Run:   python -m tools.build_static_alphabet            (full run)
       python -m tools.build_static_alphabet --limit 400  (quick smoke run)
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "asl_alphabet"
PARQUET = DATA_DIR / "train-00000-of-00001.parquet"
HF_URL = ("https://huggingface.co/datasets/Marxulia/"
          "asl_sign_languages_alphabets_v03/resolve/main/data/"
          "train-00000-of-00001.parquet")
MODEL_DIR = ROOT / "models" / "static_sign"
EVAL_OUT = ROOT / "datasets" / "static_alphabet_eval.json"
REF_DIR = ROOT / "frontend" / "img" / "reference"
LETTER_REF_DIR = REF_DIR / "letters"
MANIFEST = REF_DIR / "manifest.json"

SEED = 42
TEST_FRAC = 0.2
AUG_FACTOR = 3                # augmented copies of every training sample
LETTER_W, LETTER_H = 320, 240


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def download() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {HF_URL}")
    urllib.request.urlretrieve(HF_URL, PARQUET)      # noqa: S310 - fixed HF URL
    return PARQUET


def iter_images(limit: int = 0):
    """Yield (label:int, bgr_image) rows from the parquet."""
    df = pd.read_parquet(PARQUET, columns=["image", "label"])
    if limit:
        df = df.iloc[:limit]
    for row in df.itertuples(index=False):
        blob = row.image
        raw = blob["bytes"] if isinstance(blob, dict) else blob.bytes
        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            continue
        yield int(row.label), img


def label_names() -> list[str]:
    df = pd.read_parquet(PARQUET, columns=["label"])
    # parquet stores class names only in the arrow schema of `datasets` exports;
    # fall back to A-Z ordering if unavailable.
    try:
        names = df["label"].cat.categories.tolist()          # type: ignore[attr-defined]
        if names:
            return [str(n) for n in names]
    except (AttributeError, TypeError):
        pass
    return [chr(ord("A") + i) for i in range(26)]


# --------------------------------------------------------------------------- #
# Landmarks + normalization
# --------------------------------------------------------------------------- #
def extract_landmarks():
    """Return (hands, mp_solutions) - lazy MediaPipe init."""
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1,
        model_complexity=1, min_detection_confidence=0.3)
    return hands, mp.solutions


def normalize(lm: np.ndarray) -> np.ndarray:
    """Wrist-origin, unit-scale, canonical rotation (hand points +Y).

    lm: (21, 2|3) raw landmarks -> (21, 2) normalized floats.
    """
    pts = lm[:, :2].astype(np.float64)
    origin = pts[0].copy()                     # wrist
    pts = pts - origin
    # canonical direction: wrist (0) -> middle-finger MCP (9)
    axis = pts[9]
    ang = np.arctan2(axis[0], axis[1])         # angle from +Y
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    pts = pts @ rot.T
    scale = np.abs(pts).max()
    if scale < 1e-6:
        return None
    return (pts / scale).astype(np.float32)


def augment(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotation / scale / translation / jitter around a normalized hand.

    Accepts or returns the flat (42,) layout used by the feature matrix.
    """
    pts = pts.reshape(21, 2) if pts.ndim == 1 else pts
    th = rng.uniform(-0.5, 0.5)                # ~ +/-29 degrees
    c, s = np.cos(th), np.sin(th)
    out = pts @ np.array([[c, -s], [s, c]]).T
    out *= rng.uniform(0.9, 1.1)
    out += rng.uniform(-0.05, 0.05, size=2)
    out += rng.normal(0, 0.01, size=out.shape)
    return out.reshape(-1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images")
    ap.add_argument("--skip-refs", action="store_true",
                    help="do not rebuild the letter reference photos")
    args = ap.parse_args()

    if not PARQUET.exists():
        download()
    names = label_names()
    print(f"dataset: {PARQUET.name}  classes: {len(names)} ({names[0]}..{names[-1]})")

    hands, _ = extract_landmarks()
    t0 = time.time()

    feats, labels, skipped = [], [], 0
    # best sample per class for the reference photos (highest hand score)
    best: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}

    for i, (label, img) in enumerate(iter_images(args.limit), 1):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            skipped += 1
            continue
        h = res.multi_hand_landmarks[0]
        lm = np.array([[p.x, p.y, p.z] for p in h.landmark], dtype=np.float64)
        norm = normalize(lm)
        if norm is None:
            skipped += 1
            continue
        feats.append(norm.reshape(-1))
        labels.append(label)

        score = 1.0
        if res.multi_handedness:
            hd = res.multi_handedness[0]
            # mediapipe wraps the score differently across versions
            score = (hd.score if hasattr(hd, "score")
                     else hd.classification[0].score)
        if label not in best or score > best[label][0]:
            best[label] = (score, lm[:, :2], img)

        if i % 1000 == 0:
            print(f"  {i} images  ({time.time() - t0:.0f}s)")

    X = np.asarray(feats, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    print(f"landmarks: {len(y)} ok, {skipped} skipped (no hand), "
          f"{time.time() - t0:.0f}s")

    # ---- stratified split ------------------------------------------------
    rng = np.random.default_rng(SEED)
    Xtr, ytr, Xte, yte = [], [], [], []
    for c in range(len(names)):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n_test = max(1, int(round(TEST_FRAC * len(idx))))
        Xte.append(X[idx[:n_test]]); yte.append(y[idx[:n_test]])
        Xtr.append(X[idx[n_test:]]); ytr.append(y[idx[n_test:]])
    Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
    Xte = np.vstack(Xte); yte = np.concatenate(yte)

    # ---- augment the TRAIN side only (no leakage) ------------------------
    aug_x = [Xtr]
    aug_y = [ytr]
    for _ in range(AUG_FACTOR - 1):
        aug_x.append(np.stack([augment(p, rng) for p in Xtr]))
        aug_y.append(ytr)
    Xtr = np.vstack(aug_x); ytr = np.concatenate(aug_y)
    order = rng.permutation(len(ytr))
    Xtr, ytr = Xtr[order], ytr[order]
    print(f"train: {len(ytr)} (x{AUG_FACTOR} augmented)   test: {len(yte)}")

    # ---- model -----------------------------------------------------------
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                        alpha=1e-4, batch_size=128, max_iter=80,
                        early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=10, random_state=SEED, verbose=True)
    clf.fit(Xtr, ytr)

    acc = float(clf.score(Xte, yte))
    proba = clf.predict_proba(Xte)
    top3 = float(np.mean(
        [yte[i] in np.argsort(proba[i])[::-1][:3] for i in range(len(yte))]))
    print(f"\nTEST accuracy: {acc * 100:.2f}%   top-3: {top3 * 100:.2f}%")

    # per-class recall for the honest report
    pred = clf.predict(Xte)
    per_class = {}
    for c, name in enumerate(names):
        mask = yte == c
        if mask.any():
            per_class[name] = round(float((pred[mask] == c).mean()), 4)

    # ---- save model + metrics -------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "sklearn MLP on normalized MediaPipe hand landmarks",
        "classes": names,
        "feature": "21 landmarks x (x, y), wrist origin, unit scale, "
                   "canonical rotation (wrist->middle-MCP aligned to +Y)",
        "feature_dim": 42,
        "dataset": "Marxulia/asl_sign_languages_alphabets_v03 (Hugging Face)",
        "dataset_url": "https://huggingface.co/datasets/Marxulia/"
                       "asl_sign_languages_alphabets_v03",
        "license_note": "Dataset card lists no license - used here for "
                        "non-commercial educational evaluation; see README.",
        "n_images_with_hand": int(len(y)),
        "n_images_skipped": int(skipped),
        "train_vectors": int(len(ytr)),
        "test_samples": int(len(yte)),
        "test_accuracy": round(acc, 4),
        "test_top3": round(top3, 4),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump({"clf": clf, "meta": meta}, MODEL_DIR / "model.pkl")
    (MODEL_DIR / "meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")

    EVAL_OUT.write_text(json.dumps({
        "config": {"seed": SEED, "test_frac": TEST_FRAC,
                   "aug_factor": AUG_FACTOR, "model": "mlp(128,64)"},
        "n_with_hand": int(len(y)), "n_skipped": int(skipped),
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "top1_pct": round(acc * 100, 2), "top3_pct": round(top3 * 100, 2),
        "per_class_recall": per_class,
    }, indent=1), encoding="utf-8")

    # ---- reference photos for the 26 letters ----------------------------
    if not args.skip_refs:
        LETTER_REF_DIR.mkdir(parents=True, exist_ok=True)
        manifest = {}
        if MANIFEST.exists():
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for c, name in enumerate(names):
            if c not in best:
                continue
            _, lm2, img = best[c]
            h, w = img.shape[:2]
            x0, y0 = lm2.min(axis=0)
            x1, y1 = lm2.max(axis=0)
            mx, my = (x1 - x0) * 0.35 + 8, (y1 - y0) * 0.35 + 8
            crop = img[max(0, int(y0 - my)):min(h, int(y1 + my)),
                       max(0, int(x0 - mx)):min(w, int(x1 + mx))]
            if crop.size == 0:
                crop = img
            ch, cw = crop.shape[:2]
            if cw / ch > LETTER_W / LETTER_H:
                nw = int(ch * LETTER_W / LETTER_H)
                crop = crop[:, (cw - nw) // 2:(cw - nw) // 2 + nw]
            else:
                nh = int(cw * LETTER_H / LETTER_W)
                crop = crop[(ch - nh) // 2:(ch - nh) // 2 + nh, :]
            crop = cv2.resize(crop, (LETTER_W, LETTER_H),
                              interpolation=cv2.INTER_AREA)
            fname = f"letters/{name}.jpg"
            cv2.imwrite(str(LETTER_REF_DIR / f"{name}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            manifest[name] = {"file": fname, "w": LETTER_W, "h": LETTER_H,
                              "display": f"{name} (fingerspelled letter)"}
        MANIFEST.write_text(json.dumps(manifest, indent=1,
                                       ensure_ascii=False, sort_keys=True),
                            encoding="utf-8")
        print(f"letter reference photos -> {LETTER_REF_DIR}")

    print(f"\nsaved: {MODEL_DIR / 'model.pkl'}  metrics: {EVAL_OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
