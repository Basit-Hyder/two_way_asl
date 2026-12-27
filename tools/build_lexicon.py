"""Learn an English-word -> ASL-gloss lexicon from ASLG-PC12.

Why
---
The rule engine in ``backend/text_to_sign.py`` knows English morphology only
through hand-written rules.  ASLG-PC12 is a *parallel* corpus: for every
English word we can observe which gloss token the corpus actually uses, e.g.

    countries  -> COUNTRY      (the corpus lemmatises plurals)
    voted      -> VOTE         (ASL does not inflect for tense)
    has / had  -> HAVE         (one auxiliary form in the gloss)
    our        -> X-WE  -> WE  (possessives are glossed as the pronoun)

So we aggregate, over the TRAINING half of the corpus, how often each English
word co-occurs with each gloss token, and keep the winner when it is decisive.

Split discipline
---------------
Only the EVEN rows of the corpus are used here (the same half that builds
data/wordlist.txt).  The ODD rows are the held-out evaluation set, so nothing
scored by tests/eval_text_to_sign.py can leak back into the lexicon.

Output
------
data/lexicon.json   {"countries": "COUNTRY", "voted": "VOTE", ...}

Run:
    python -m tools.build_lexicon
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from backend import config  # noqa: E402
from backend.text_to_sign import (  # noqa: E402
    ARTICLES,
    AUXILIARY,
    COPULA,
    FILLERS,
    PRONOUN_CANON,
    normalize,
)

PARQUET = config.DATA_DIR.parent / "datasets" / "aslg_pc12.parquet"
OUT = config.DATA_DIR / "lexicon.json"

PREFIXES = ("DESC-", "X-", "POSS-", "ROLE-", "BATCH-", "CLA-", "NEG-",
            "YES-", "NO-", "WH-", "FOCUS-", "TOPIC-")

# Tokens that carry no content once the engine's own grammar rules have run.
STOP = ({w.upper() for w in ARTICLES}
        | {w.upper() for w in COPULA}
        | {w.upper() for w in AUXILIARY}
        | ({w.upper() for w in FILLERS} - {"HERE", "THERE"}))
STOP |= {"X-POSS", "POSS", "#", "@", "!", ",", ".", "?", "REF", "TOPIC", "CL"}

TOKEN = re.compile(r"[^\w'-]+")

MIN_ROWS = 8      # a word must be seen in at least this many training rows
MIN_SHARE = 0.60  # and its best gloss must appear in >=60% of those rows
MAX_DISTANCE = 3  # ... and must actually look like a form of the same word

# Words we refuse to remap, whatever the corpus aligner thought:
# "Mrs." is not "Mr.", so "mrs" keeps its own gloss.
DENY = {"mrs"}


def distance(a: str, b: str) -> int:
    """Plain Levenshtein distance (short strings only)."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_the_artifact(word: str, target: str) -> bool:
    """True when the gloss is just the English word with "the" deleted.

    The published ASLG-PC12 gloss column has had the substring "the" removed
    from every token (there -> RE, these -> SE, therefore -> REFORE, ...).
    Learning that would teach the engine a corrupted spelling instead of a
    translation, so those pairs are rejected here.
    """
    t = target.lower()
    if t == word.replace("the", ""):
        return True
    for i in range(len(word) - 2):
        if word[i:i + 3] == "the" and word[:i] + word[i + 3:] == t:
            return True
    return False


def gloss_tokens(gloss: str) -> set[str]:
    """Normalise a corpus gloss into the tokens the engine would be scored on."""
    out: set[str] = set()
    for raw in TOKEN.sub(" ", str(gloss).replace("\ufeff", " ")).upper().split():
        t = raw
        for p in PREFIXES:
            if t.startswith(p):
                t = t[len(p):]
                break
        t = PRONOUN_CANON.get(t, t)
        if not t or t in STOP:
            continue
        out.add(t)
    return out


def main() -> int:
    if not PARQUET.exists():
        print(f"missing {PARQUET} - run: python -m tests.eval_text_to_sign --download-only")
        return 1

    df = pd.read_parquet(PARQUET)
    train = df.iloc[::2]  # even rows only (odd rows are the eval set)
    print(f"training rows: {len(train)}")

    rows: Counter = Counter()
    co: dict[str, Counter] = defaultdict(Counter)

    for text, gloss in zip(train["text"].astype(str), train["gloss"].astype(str)):
        eng = set(normalize(text).split())
        gl = gloss_tokens(gloss)
        if not eng or not gl:
            continue
        for w in eng:
            rows[w] += 1
            for g in gl:
                co[w][g] += 1

    lexicon: dict[str, str] = {}
    rejected: Counter = Counter()
    for w, n in rows.items():
        if n < MIN_ROWS:
            rejected["too-rare"] += 1
            continue
        best, hits = co[w].most_common(1)[0]
        if w in DENY:
            rejected["denied"] += 1
            continue
        if hits / n < MIN_SHARE:
            rejected["weak-evidence"] += 1
            continue
        if is_the_artifact(w, best):
            rejected["dataset-corruption"] += 1
            continue
        if best in STOP:
            rejected["function-word-target"] += 1
            continue
        if distance(w, best.lower()) > MAX_DISTANCE:
            rejected["not-the-same-word"] += 1
            continue
        lexicon[w] = best

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(dict(sorted(lexicon.items())), fh, indent=1, ensure_ascii=False)

    changed = {w: g for w, g in lexicon.items() if g != w.upper()}
    print(f"lexicon entries      : {len(lexicon)}  ({OUT})")
    print(f"entries that change a word: {len(changed)}")
    print("rejected             : " + ", ".join(
        f"{k}={v}" for k, v in rejected.most_common()))
    for w in sorted(changed, key=lambda x: -rows[x])[:45]:
        print(f"   {w:18s} -> {changed[w]:16s}  (rows={rows[w]}, "
              f"share={co[w][lexicon[w]] / rows[w]:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
