"""
Build data/wordlist.txt - the English lexicon used by the morphology rules in
backend/text_to_sign.py.

Why this file exists
--------------------
`translate_text()` has to decide whether an inflected English word can be reduced
to a base form ("results" -> RESULT, "waiting" -> WAIT, "closed" -> CLOSE).
Doing that safely requires knowing which strings are real English words, otherwise
rules like "-s -> strip" corrupt words such as "news" -> "new" or "always" -> "alway".

Source of the lexicon
---------------------
ASLG-PC12 (English-ASL Gloss Parallel Corpus, Othman & Jemni, LREC 2012), the same
public corpus used by tests/eval_text_to_sign.py.

Leakage guard
-------------
Only rows with an EVEN index are used to build the word list; the evaluation only
ever runs on ODD-indexed rows, so no sentence that is scored also contributes to
the lexicon.

Usage:  python tools/build_wordlist.py
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

PARQUET = ROOT / "datasets" / "aslg_pc12.parquet"
OUT = config.DATA_DIR / "wordlist.txt"
MIN_FREQ = 2
MAX_WORDS = 60000


def main() -> int:
    if not PARQUET.exists():
        print(f"Missing {PARQUET}. Run: python tests/eval_text_to_sign.py --download-only")
        return 1

    df = pd.read_parquet(PARQUET)
    # Even rows only -> the odd half is held out for evaluation.
    train = df.iloc[::2]

    counts: Counter[str] = Counter()
    for text in train["text"].astype(str):
        for tok in re.split(r"[^a-z]+", text.lower()):
            if tok:
                counts[tok] += 1

    words = sorted(w for w, c in counts.items() if c >= MIN_FREQ and len(w) <= 24)
    words = words[:MAX_WORDS]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"wrote {len(words)} words -> {OUT}  (from {len(train)} held-in sentences)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
