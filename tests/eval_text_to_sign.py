"""
Evaluate FEATURE A (English -> ASL gloss) on a real public dataset.

Dataset
-------
ASLG-PC12  - "English-ASL Gloss Parallel Corpus 2012"
             Othman & Jemni, LREC 2012 (Workshop on Sign Languages).
             87,710 English/ASL-gloss pairs.
             https://huggingface.co/datasets/achrafothman/aslg_pc12
             (mirrors the corpus distributed by the ASLG project; CC-BY-NC-4.0)

Split discipline
----------------
The corpus is used in two disjoint halves:
    even rows  -> data/wordlist.txt (the English lexicon the morphology rules need)
    odd  rows  -> this evaluation
so nothing that is scored can also have leaked into the lexicon.

Scoring
-------
ASLG-PC12 glosses are produced by word alignment, so they keep English function
words ("this BE what people IN street BE WAIT FOR") that real ASL does not sign.
Our engine deliberately drops those (articles, the copula, do/does/did, the
filler words listed in text_to_sign.FILLERS). Scoring them would reward the
system for producing *worse* ASL.

So both the reference and the hypothesis are passed through `canonical()`, which
strips exactly the tokens the engine is designed to drop, plus the corpus-only
annotation prefixes (DESC-, X-, X-POSS). What is left is the content gloss.

Reported metrics (all in %):
    content F1 / content exact   - primary accuracy numbers
    raw F1     / raw exact       - strict numbers, no grammar normalisation
    coverage   - share of produced glosses that have a real avatar animation
                 (the rest are fingerspelled, which is honest but not ideal)
    ... and the same F1/exact numbers against a reference with the dataset's
    own "the"-deletion defect repaired (see repair_artifact), because the
    published gloss column deletes the substring "the" from every word that
    contains it (these -> SE, there -> RE, together -> TOGER, ...).

Run:
    python -m tests.eval_text_to_sign                 # 500 held-out sentences
    python -m tests.eval_text_to_sign --n 2000
    python -m tests.eval_text_to_sign --download-only
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.text_to_sign import (  # noqa: E402
    ARTICLES,
    AUXILIARY,
    COPULA,
    FILLERS,
    PRONOUN_CANON,
    load_signs,
    translate_text,
)

DATASET_URL = (
    "https://huggingface.co/datasets/achrafothman/aslg_pc12/"
    "resolve/main/data/train-00000-of-00001.parquet"
)
PARQUET = config.DATA_DIR.parent / "datasets" / "aslg_pc12.parquet"

# Tokens the engine is built to drop: scoring them would penalise correct ASL.
# (The word lists in text_to_sign are lower-case; glosses are upper-case.)
STOP = ({w.upper() for w in ARTICLES}
        | {w.upper() for w in COPULA}
        | {w.upper() for w in AUXILIARY}
        | ({w.upper() for w in FILLERS} - {"HERE", "THERE"}))
STOP |= {"X-POSS", "POSS", "#", "@", "!", ",", ".", "?", "REF", "TOPIC", "CL"}

# Corpus annotation prefixes -> the gloss underneath.
PREFIXES = ("DESC-", "X-", "POSS-", "ROLE-", "BATCH-", "CLA-", "NEG-",
            "YES-", "NO-", "WH-", "FOCUS-", "TOPIC-")

# Pronoun variants that are the same ASL sign (PRONOUN_CANON lives in
# backend/text_to_sign.py so the lexicon builder and this scorer agree).
PUNCT = re.compile(r"[^\w'-]+")


# --------------------------------------------------------------------------- #
def canonical(text: str, keep_grammar: bool = False) -> list[str]:
    """Normalise a gloss string into comparable content-gloss tokens."""
    out: list[str] = []
    for raw in PUNCT.sub(" ", str(text).replace("\ufeff", " ")).upper().split():
        t = raw
        if keep_grammar:
            out.append(PRONOUN_CANON.get(t, t))
            continue
        if t in STOP:
            continue
        for p in PREFIXES:
            if t.startswith(p):
                t = t[len(p):]
                break
        if t in STOP or not t:
            continue
        t = PRONOUN_CANON.get(t, t)
        if t in STOP:
            continue
        out.append(t)
    return out


def f1(ref: list[str], hyp: list[str]) -> float:
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    cr, ch = Counter(ref), Counter(hyp)
    overlap = sum((cr & ch).values())
    p, r = overlap / len(hyp), overlap / len(ref)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


# --------------------------------------------------------------------------- #
# The published gloss column has a defect
# --------------------------------------------------------------------------- #
# ASLG-PC12 was built by deleting the article "the" from the gloss string with
# a plain string replace, so it also deleted the substring "the" from the words
# that contain it.  Across all 87,710 rows the gloss column contains ZERO
# tokens with the substring "THE":
#
#     English      gloss as published      intended
#     these        SE                      THESE
#     there        DESC-RE                 DESC-THERE
#     therefore    DESC-REFORE             DESC-THEREFORE
#     together     TOGER                   TOGETHER
#     another      ANOR                    ANOTHER
#     whether      WHER                    WHETHER
#     strengthen   STRENGN                 STRENGTHEN
#
# This is a property of the dataset, not of ASL, so the primary numbers above
# are reported exactly as published.  A second number is also reported in which
# the reference is repaired, using the English sentence that came with it: a
# gloss token is repaired only when exactly one word of the sentence reduces to
# it by deleting "the", which keeps genuine tokens untouched.
def repair_artifact(ref: list[str], english: str) -> list[str]:
    words = set(re.sub(r"[^\w'-]+", " ", english.lower()).split())
    out: list[str] = []
    for t in ref:
        key = t.lower()
        sources = [w for w in words
                   if w != key and w.replace("the", "") == key]
        out.append(sources[0].upper() if len(sources) == 1 else t)
    return out


def download() -> Path:
    import requests

    PARQUET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ASLG-PC12 -> {PARQUET}")
    with requests.get(DATASET_URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(PARQUET, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    print(f"  saved {PARQUET.stat().st_size / 1e6:.1f} MB")
    return PARQUET


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Feature A on ASLG-PC12")
    ap.add_argument("--n", type=int, default=500, help="held-out sentences to score")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    if not PARQUET.exists():
        download()
        if args.download_only:
            return 0
    if args.download_only:
        return 0

    import pandas as pd

    df = pd.read_parquet(PARQUET)
    # Odd rows only - even rows built data/wordlist.txt (see tools/build_wordlist.py).
    held_out = df.iloc[1::2].reset_index(drop=True)
    if len(held_out) < args.n:
        print(f"warning: only {len(held_out)} held-out rows available")
    sample = held_out.sample(min(args.n, len(held_out)), random_state=args.seed)

    signs = load_signs()
    anim = signs.get("signs", {})
    alphabet = signs.get("alphabet", {})

    def has_animation(gloss: str) -> bool:
        if gloss in anim:
            return True
        wanted = gloss.replace("_", "-").replace(" ", "-").upper()
        return any(k.replace("_", "-").replace(" ", "-").upper() == wanted for k in anim)

    stats = Counter()
    c_f1: list[float] = []
    r_f1: list[float] = []
    c_f1_fixed: list[float] = []
    r_f1_fixed: list[float] = []
    covered: list[float] = []
    examples: list[tuple[str, str, str]] = []

    for _, row in sample.iterrows():
        text = str(row["text"])
        ref_gloss = str(row["gloss"])
        try:
            result = translate_text(text)
        except Exception as exc:                       # noqa: BLE001
            print(f"  translate failed for {text!r}: {exc}")
            stats["errors"] += 1
            continue

        ref_c, hyp_c = canonical(ref_gloss), canonical(result["gloss"])
        ref_r = canonical(ref_gloss, keep_grammar=True)
        hyp_r = canonical(result["gloss"], keep_grammar=True)

        c_f1.append(f1(ref_c, hyp_c))
        r_f1.append(f1(ref_r, hyp_r))
        if ref_c == hyp_c:
            stats["content_exact"] += 1
        if ref_r == hyp_r:
            stats["raw_exact"] += 1

        # same scores against a reference repaired for the dataset's
        # "the"-deletion defect (see repair_artifact)
        ref_c_fix = repair_artifact(ref_c, text)
        ref_r_fix = repair_artifact(ref_r, text)
        c_f1_fixed.append(f1(ref_c_fix, hyp_c))
        r_f1_fixed.append(f1(ref_r_fix, hyp_r))
        if ref_c_fix == hyp_c:
            stats["content_exact_fixed"] += 1
        if ref_r_fix == hyp_r:
            stats["raw_exact_fixed"] += 1

        # avatar coverage: how many produced glosses get a real sign animation
        # (letters of a fingerspelled word do NOT count as a sign)
        toks = [t for t in result["gloss"].split() if t]
        if toks:
            covered.append(sum(1 for t in toks if has_animation(t)) / len(toks))
        stats["n"] += 1
        if len(examples) < 5 and ref_c != hyp_c:
            examples.append((text, " ".join(ref_c), " ".join(hyp_c)))

    n = max(1, stats["n"])
    content_f1 = 100 * sum(c_f1) / n
    raw_f1 = 100 * sum(r_f1) / n
    content_exact = 100 * stats["content_exact"] / n
    raw_exact = 100 * stats["raw_exact"] / n
    content_f1_fix = 100 * sum(c_f1_fixed) / n
    raw_f1_fix = 100 * sum(r_f1_fixed) / n
    content_exact_fix = 100 * stats["content_exact_fixed"] / n
    coverage = 100 * sum(covered) / max(1, len(covered))

    print()
    print("=" * 74)
    print("  FEATURE A  (English -> ASL gloss)  -  ASLG-PC12 held-out evaluation")
    print("=" * 74)
    print(f"  sentences evaluated : {stats['n']}  (seed {args.seed})")
    print(f"  content gloss  F1   : {content_f1:6.2f} %   <- primary accuracy")
    print(f"  content gloss  exact: {content_exact:6.2f} %")
    print(f"  raw gloss      F1   : {raw_f1:6.2f} %   (no grammar normalisation)")
    print(f"  raw gloss      exact: {raw_exact:6.2f} %")
    print(f"  avatar animation coverage: {coverage:6.2f} %   "
          f"(rest is fingerspelled)")
    print("-" * 74)
    print("  against the reference with the dataset's 'the'-deletion defect")
    print("  repaired (the published gloss column deletes the substring 'the'")
    print("  from every word that contains it: these -> SE, there -> RE, ...):")
    print(f"  content gloss  F1   : {content_f1_fix:6.2f} %")
    print(f"  content gloss  exact: {content_exact_fix:6.2f} %")
    print(f"  raw gloss      F1   : {raw_f1_fix:6.2f} %")
    if stats["errors"]:
        print(f"  errors               : {stats['errors']}")
    print("=" * 74)
    for en, ref, hyp in examples:
        print(f"\n  EN : {en[:88]}")
        print(f"  REF: {ref[:88]}")
        print(f"  HYP: {hyp[:88]}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
