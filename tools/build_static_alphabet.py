"""
Train the project's OWN static sign classifier (Phase 3) on PUBLIC datasets.

Sources (three, pooled; all A-Z labels):
  1. Marxulia/asl_sign_languages_alphabets_v03  (Hugging Face, ungated)
     ASL alphabet images, 10,873 rows, 74 MB parquet.  -> MediaPipe -> landmarks
  2. sid220/asl-now-fingerspelling              (Hugging Face, MIT)
     REAL webcam fingerspelling collected from multiple participants;
     every JSON file IS one hand (21 x {x,y,z} MediaPipe landmarks).
     No MediaPipe extraction needed - the exact live-app representation.
  3. EitanG98/asl_letters                       (Hugging Face, Unlicense)
     Roboflow-hosted ASL alphabet photos (train_val/<L>/*.jpg).
     -> MediaPipe -> landmarks

Why landmarks?  The live app already tracks 21 MediaPipe hand landmarks in the
browser, so training on the SAME representation means train and inference see
identical features - robust to lighting/background, and prediction is <1 ms on
CPU (the 11-33 s VideoMAE model keeps handling full signs).

Pipeline:
  1. download any missing source (cached under datasets/)
  2. MediaPipe over the IMAGE sources -> 21 landmarks (results cached in
     datasets/static_cache/*.npz so retraining for updates takes ~1 min)
  3. normalize (wrist origin, unit scale, canonical rotation) + augment
     (rotation / scale / translation / jitter / horizontal flip)
  4. train an sklearn MLP, evaluate a held-out stratified test split,
     report OVERALL and PER-SOURCE accuracy (honest - no mixing tricks)
  5. save  models/static_sign/{model.pkl,meta.json}  +  datasets/static_alphabet_eval.json
  6. optionally rebuild the best sample per letter as a reference photo
     frontend/img/reference/letters/<X>.jpg  (merged into manifest.json)

Run:   python -m tools.build_static_alphabet             (full run)
       python -m tools.build_static_alphabet --limit 400  (quick smoke run)
       python -m tools.build_static_alphabet --refresh-cache  (re-extract)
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

# single source of truth for the feature transform (train == serve)
from backend.static_sign import normalize_landmarks as normalize
from backend.static_sign import StaticSignError

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "asl_alphabet"
PARQUET = DATA_DIR / "train-00000-of-00001.parquet"
HF_URL = ("https://huggingface.co/datasets/Marxulia/"
          "asl_sign_languages_alphabets_v03/resolve/main/data/"
          "train-00000-of-00001.parquet")

# source 2: real-webcam fingerspelling LANDMARKS (MIT)
ASLNOW_REPO = "sid220/asl-now-fingerspelling"
ASLNOW_DIR = ROOT / "datasets" / "asl_now_fingerspelling"

# source 3: Roboflow ASL alphabet photos (Unlicense)
ROBO_REPO = "EitanG98/asl_letters"
ROBO_DIR = ROOT / "datasets" / "asl_letters"

CACHE_DIR = ROOT / "datasets" / "static_cache"
MODEL_DIR = ROOT / "models" / "static_sign"
EVAL_OUT = ROOT / "datasets" / "static_alphabet_eval.json"
REF_DIR = ROOT / "frontend" / "img" / "reference"
LETTER_REF_DIR = REF_DIR / "letters"
MANIFEST = REF_DIR / "manifest.json"

SEED = 42
TEST_FRAC = 0.2
AUG_FACTOR = 5                # augmented copies of every training sample
LETTER_W, LETTER_H = 320, 240

SOURCES = ("marxulia", "aslnow", "robo")
SRC_MARXULIA, SRC_ASLNOW, SRC_ROBO = range(3)


# --------------------------------------------------------------------------- #
# Downloads (idempotent - safe to re-run for the Update Center)
# --------------------------------------------------------------------------- #
def ensure_marxulia() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not PARQUET.exists():
        print(f"downloading {HF_URL}")
        urllib.request.urlretrieve(HF_URL, PARQUET)   # noqa: S310 - fixed HF URL
    return PARQUET


def _snapshot(repo: str, dest: Path, patterns: list[str], marker: str) -> Path:
    """Download a Hugging Face dataset repo (cached in place)."""
    if dest.exists() and any(dest.glob(marker)):
        print(f"{repo}: already present at {dest}")
        return dest
    from huggingface_hub import snapshot_download
    print(f"downloading {repo} -> {dest}")
    snapshot_download(
        repo_id=repo, repo_type="dataset", local_dir=str(dest),
        allow_patterns=patterns, max_workers=16,
    )
    return dest


def ensure_aslnow() -> Path:
    return _snapshot(ASLNOW_REPO, ASLNOW_DIR, ["*/*.json", "README.md"],
                     "*/*.json")


def ensure_robo() -> Path:
    return _snapshot(ROBO_REPO, ROBO_DIR, ["train_val/*", "README.md"],
                     "train_val/*/*.jpg")


# --------------------------------------------------------------------------- #
# Per-source sample collection  ->  (label:int, landmarks 21x3)
# --------------------------------------------------------------------------- #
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


def iter_marxulia(limit: int = 0):
    """Yield (label, bgr_image) rows from the parquet."""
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


def iter_robo(limit: int = 0):
    """Yield (label, bgr_image) from train_val/<L>/*.jpg."""
    root = ROBO_DIR / "train_val"
    if not root.exists():
        return
    n = 0
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or len(folder.name) != 1:
            continue
        letter = folder.name.upper()
        if not ("A" <= letter <= "Z"):
            continue
        label = ord(letter) - 65
        for jpg in sorted(folder.glob("*.jpg")):
            img = cv2.imread(str(jpg))
            if img is None:
                continue
            yield label, img
            n += 1
            if limit and n >= limit:
                return


def iter_aslnow(limit: int = 0):
    """Yield (label, landmarks 21x3) from the ASLNow! landmark JSON files."""
    n = 0
    for folder in sorted(ASLNOW_DIR.iterdir()) if ASLNOW_DIR.exists() else []:
        if not folder.is_dir() or len(folder.name) != 1:
            continue
        letter = folder.name.upper()
        if not ("A" <= letter <= "Z"):
            continue
        label = ord(letter) - 65
        for jf in sorted(folder.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                for key in ("landmarks", "points", "hand", "data"):
                    if key in data:
                        data = data[key]
                        break
            if not isinstance(data, list) or len(data) != 21:
                continue
            try:
                if isinstance(data[0], dict):
                    lm = np.array([[p["x"], p["y"], p.get("z", 0.0)]
                                   for p in data], dtype=np.float64)
                else:
                    lm = np.array(data, dtype=np.float64)
                    if lm.shape != (21, 3):
                        continue
            except (KeyError, TypeError, ValueError):
                continue
            yield label, lm
            n += 1
            if limit and n >= limit:
                return


def extract_landmarks():
    """Return (hands, mp_solutions) - lazy MediaPipe init."""
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1,
        model_complexity=1, min_detection_confidence=0.3)
    return hands, mp.solutions


# --------------------------------------------------------------------------- #
# Landmark extraction with on-disk cache (retrain == fast for the Update Center)
# --------------------------------------------------------------------------- #
def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.npz"


def _source_fingerprint(name: str, limit: int) -> dict:
    if name == "marxulia":
        return {"limit": limit, "bytes": PARQUET.stat().st_size}
    if name == "robo":
        root = ROBO_DIR / "train_val"
        n = sum(1 for _ in root.glob("*/*.jpg")) if root.exists() else 0
        return {"limit": limit, "files": n}
    if name == "aslnow":
        n = sum(1 for _ in ASLNOW_DIR.glob("*/*.json")) if ASLNOW_DIR.exists() else 0
        return {"limit": limit, "files": n}
    return {"limit": limit}


def collect_source(name: str, hands, limit: int, refresh: bool,
                   with_images: bool = False):
    """Return (X float32 (n,42), y int64 (n,), best_refs, skipped).

    Landmark results are cached on disk per source + fingerprint.
    best_refs only populated on a FRESH extraction of an image source.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fp = _source_fingerprint(name, limit)
    cpath = _cache_path(name)
    if not refresh and cpath.exists():
        try:
            z = np.load(cpath, allow_pickle=False)
            if json.loads(str(z["fingerprint"])) == fp:
                print(f"{name}: {len(z['y'])} samples from cache")
                return z["X"], z["y"], {}, 0
        except Exception:                               # noqa: BLE001
            pass                                        # corrupt -> re-extract

    t0 = time.time()
    feats, labels, skipped = [], [], 0
    best: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}

    if name == "aslnow":
        # landmarks are already in the file - no MediaPipe needed
        for label, lm in iter_aslnow(limit):
            try:
                norm = normalize(lm)
            except StaticSignError:
                skipped += 1
                continue
            feats.append(norm.reshape(-1))
            labels.append(label)
    else:
        rows = iter_marxulia(limit) if name == "marxulia" else iter_robo(limit)
        for i, (label, img) in enumerate(rows, 1):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            if not res.multi_hand_landmarks:
                skipped += 1
                continue
            h = res.multi_hand_landmarks[0]
            lm = np.array([[p.x, p.y, p.z] for p in h.landmark],
                          dtype=np.float64)
            try:
                norm = normalize(lm)
            except StaticSignError:
                skipped += 1
                continue
            feats.append(norm.reshape(-1))
            labels.append(label)

            if with_images:
                score = 1.0
                if res.multi_handedness:
                    hd = res.multi_handedness[0]
                    # mediapipe wraps the score differently across versions
                    score = (hd.score if hasattr(hd, "score")
                             else hd.classification[0].score)
                if label not in best or score > best[label][0]:
                    best[label] = (score, lm[:, :2], img)

            if i % 1000 == 0:
                print(f"  {name}: {i} images  ({time.time() - t0:.0f}s)")

    X = np.asarray(feats, dtype=np.float32).reshape(-1, 42)
    y = np.asarray(labels, dtype=np.int64)
    print(f"{name}: {len(y)} ok, {skipped} skipped  ({time.time() - t0:.0f}s)")
    np.savez_compressed(cpath, X=X, y=y,
                        fingerprint=np.array(
                            json.dumps(fp), dtype="<U256"))
    return X, y, best, skipped


# --------------------------------------------------------------------------- #
# Augmentation
# --------------------------------------------------------------------------- #
def augment(pts: np.ndarray, rng: np.random.Generator, flip: bool = True
            ) -> np.ndarray:
    """Rotation / scale / translation / jitter (+ optional mirror flip)
    around a normalized hand.

    Accepts or returns the flat (42,) layout used by the feature matrix.
    The mirror flip makes the model robust to mirrored camera views and
    reconciles datasets recorded from either side (no ASL letter is the
    mirror image of a DIFFERENT letter, so labels are unaffected).
    """
    pts = pts.reshape(21, 2) if pts.ndim == 1 else pts
    if flip and rng.random() < 0.5:
        pts = pts * np.array([-1.0, 1.0])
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
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N samples per source")
    ap.add_argument("--skip-refs", action="store_true",
                    help="do not rebuild the letter reference photos")
    ap.add_argument("--no-flip", action="store_true",
                    help="disable mirror-flip augmentation")
    ap.add_argument("--refresh-cache", action="store_true",
                    help="re-extract landmarks instead of using the cache")
    args = ap.parse_args()

    ensure_marxulia()
    ensure_aslnow()
    ensure_robo()
    names = label_names()
    print(f"classes: {len(names)} ({names[0]}..{names[-1]})  "
          f"flip={'off' if args.no_flip else 'on'}")

    hands, _ = extract_landmarks()
    t0 = time.time()

    Xs, ys, ss = [], [], []
    best: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
    skipped = 0
    for name in SOURCES:
        X, y, src_best, sk = collect_source(
            name, hands, args.limit, args.refresh_cache,
            with_images=(name != "aslnow" and not args.skip_refs))
        Xs.append(X)
        ys.append(y)
        ss.append(np.full(len(y), SOURCES.index(name), dtype=np.int8))
        skipped += sk
        # image sources only compete for the reference photos
        for k, v in src_best.items():
            if v[1] is not None and (k not in best or v[0] > best[k][0]):
                best[k] = v

    X = np.vstack(Xs)
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    print(f"pooled: {len(y)} samples from {len(SOURCES)} sources "
          f"({time.time() - t0:.0f}s)")

    # ---- stratified split (per class, keeps source proportions by chance) --
    rng = np.random.default_rng(SEED)
    tr_idx, te_idx = [], []
    for c in range(len(names)):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n_test = max(1, int(round(TEST_FRAC * len(idx))))
        te_idx.append(idx[:n_test])
        tr_idx.append(idx[n_test:])
    te_idx = np.concatenate(te_idx)
    tr_idx = np.concatenate(tr_idx)
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xte, yte, ste = X[te_idx], y[te_idx], s[te_idx]

    # ---- augment the TRAIN side only (no leakage) ------------------------
    aug_x = [Xtr]
    aug_y = [ytr]
    for _ in range(AUG_FACTOR - 1):
        aug_x.append(np.stack([augment(p, rng, flip=not args.no_flip)
                               for p in Xtr]))
        aug_y.append(ytr)
    Xtr = np.vstack(aug_x); ytr = np.concatenate(aug_y)
    order = rng.permutation(len(ytr))
    Xtr, ytr = Xtr[order], ytr[order]
    print(f"train: {len(ytr)} (x{AUG_FACTOR} augmented)   test: {len(yte)}")

    # ---- model -----------------------------------------------------------
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                        alpha=1e-4, batch_size=128, max_iter=150,
                        early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=10, random_state=SEED, verbose=True)
    clf.fit(Xtr, ytr)

    acc = float(clf.score(Xte, yte))
    proba = clf.predict_proba(Xte)
    top3 = float(np.mean(
        [yte[i] in np.argsort(proba[i])[::-1][:3] for i in range(len(yte))]))
    print(f"\nTEST accuracy: {acc * 100:.2f}%   top-3: {top3 * 100:.2f}%")

    # per-class recall + PER-SOURCE accuracy for the honest report
    pred = clf.predict(Xte)
    per_class = {}
    for c, name in enumerate(names):
        mask = yte == c
        if mask.any():
            per_class[name] = round(float((pred[mask] == c).mean()), 4)
    per_source = {}
    for i, sname in enumerate(SOURCES):
        mask = ste == i
        if mask.any():
            per_source[sname] = {
                "n_test": int(mask.sum()),
                "top1_pct": round(float((pred[mask] == yte[mask]).mean()) * 100, 2),
            }

    # ---- save model + metrics -------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "sklearn MLP on normalized MediaPipe hand landmarks",
        "classes": names,
        "feature": "21 landmarks x (x, y), wrist origin, unit scale, "
                   "canonical rotation (wrist->middle-MCP aligned to +Y)",
        "feature_dim": 42,
        "dataset": "Marxulia/asl_sign_languages_alphabets_v03 + "
                   "sid220/asl-now-fingerspelling + EitanG98/asl_letters "
                   "(Hugging Face)",
        "dataset_url": "https://huggingface.co/datasets/Marxulia/"
                       "asl_sign_languages_alphabets_v03",
        "license_note": "Marxulia card lists no license (non-commercial "
                        "educational use); sid220 = MIT; EitanG98 = Unlicense. "
                        "See README.",
        "sources": list(SOURCES),
        "n_samples_total": int(len(y)),
        "n_images_skipped": int(skipped),
        "train_vectors": int(len(ytr)),
        "test_samples": int(len(yte)),
        "test_accuracy": round(acc, 4),
        "test_top3": round(top3, 4),
        "per_source_test": per_source,
        "augmentation": "rotation+scale+translation+jitter+mirror-flip"
                        if not args.no_flip else
                        "rotation+scale+translation+jitter",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump({"clf": clf, "meta": meta}, MODEL_DIR / "model.pkl")
    (MODEL_DIR / "meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")

    EVAL_OUT.write_text(json.dumps({
        "config": {"seed": SEED, "test_frac": TEST_FRAC,
                   "aug_factor": AUG_FACTOR, "model": "mlp(128,64)",
                   "flip": not args.no_flip},
        "sources": list(SOURCES),
        "n_with_hand": int(len(y)), "n_skipped": int(skipped),
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "top1_pct": round(acc * 100, 2), "top3_pct": round(top3 * 100, 2),
        "per_source_test": per_source,
        "per_class_recall": per_class,
    }, indent=1), encoding="utf-8")

    # ---- reference photos for the 26 letters ----------------------------
    if not args.skip_refs and best:
        LETTER_REF_DIR.mkdir(parents=True, exist_ok=True)
        manifest = {}
        if MANIFEST.exists():
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for c, name in enumerate(names):
            if c not in best or best[c][1] is None:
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
