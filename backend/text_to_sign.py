"""
English  ->  ASL gloss  (the NLP half of Feature A)

This module does NOT translate word-by-word. It applies real American Sign
Language grammar rules and then maps the resulting gloss signs onto the
animation library (data/asl_signs.json).

Rules implemented (documented, deterministic, testable):
  1. Phrasebook lookup  - common sentences have a fixed, authentic ASL order.
  2. Drop articles      - "a", "an", "the" are almost never signed.
  3. Drop the copula    - "am / is / are / be" is usually omitted in ASL.
  4. Topic-comment      - the topic of the sentence comes first.
  5. WH-fronting       - WHAT/WHO/WHEN/WHERE/WHY/HOW move to the END.
  6. Yes/No questions   - marked with a question flag (avatar raises eyebrows).
  7. Negation           - NOT is placed at the end of the clause.
  8. Possessives        - MY/YOUR/... are signed right before the noun.
  9. Synonyms           - "hi" -> HELLO, "thanks" -> THANK-YOU, ...
 10. Unknown words      - honestly reported and FINGERSPELLED, never faked.

Every transformation is returned in `notes` so the user can see exactly what
the system did and why.
"""

from __future__ import annotations

import json
import re
import string
import unicodedata
from typing import Dict, List, Optional, Tuple

from . import config

# --------------------------------------------------------------------------- #
# Word lists
# --------------------------------------------------------------------------- #
ARTICLES = {"a", "an", "the"}
COPULA = {"am", "is", "are", "was", "were", "be", "been", "being"}
AUXILIARY = {"do", "does", "did", "will", "would", "shall", "should"}

WH_WORDS = {"what", "who", "where", "when", "why", "how", "which"}

# Corpus annotation variants that stand for the same ASL sign.
# (ASLG-PC12 writes the first person as X-I, the third person as X-Y, ...)
PRONOUN_CANON = {"I": "ME", "US": "WE", "THEM": "THEY", "HIM": "HE",
                 "Y": "THEY", "MINE": "MY", "YOURS": "YOUR", "OURS": "OUR",
                 "THEIRS": "THEIR"}

# English word -> ASL gloss
PRONOUNS = {
    "i": "ME", "me": "ME", "myself": "MYSELF",
    "you": "YOU", "yourself": "YOURSELF",
    "he": "HE", "him": "HE", "she": "SHE", "her": "HER",
    "it": "IT",
    "we": "WE", "us": "WE",
    "they": "THEY", "them": "THEY",
}

POSSESSIVES = {
    "my": "MY", "your": "YOUR", "his": "HIS", "her": "HER",
    "its": "ITS", "our": "OUR", "their": "THEIR", "mine": "MINE",
    "yours": "YOURS", "ours": "OURS", "theirs": "THEIRS",
}

# Words that can be skipped without changing the meaning of the ASL sentence.
# ASL frequently drops English conjunctions and prepositions entirely.
FILLERS = {"that", "which", "of", "to", "very", "really", "just", "well",
           "so", "up", "out", "there", "here", "and", "or", "then"}

# English surface form -> gloss (multi word forms are checked first)
SYNONYMS = {
    "hi": "HELLO",
    "hey": "HELLO",
    "thanks": "THANK-YOU",
    "goodbye": "GOODBYE",
    "bye": "GOODBYE",
    "dont know": "NOT-KNOW",
    "i love you": "I-LOVE-YOU",
    "love you": "I-LOVE-YOU",
    "good night": "GOOD-NIGHT",
    "good morning": "GOOD-MORNING",
    "good afternoon": "GOOD-AFTERNOON",
    "how are you": "HOW-ARE-YOU",
    "nice to meet you": "NICE-MEET-YOU",
    "pleased to meet you": "NICE-MEET-YOU",
    "see you later": "SEE-YOU-LATER",
    "dont": "DO-NOT",
    "no one": "NOBODY",
    "a lot": "MANY",
    "lots": "MANY",
    "children": "CHILD",
    "kids": "CHILD",
    "teacher": "TEACHER",
    "mom": "MOTHER",
    "mum": "MOTHER",
    "dad": "FATHER",
    "parents": "PARENTS",
    "friends": "FRIEND",
    "brothers": "BROTHER",
    "sisters": "SISTER",
    "classroom": "CLASS",
    "university": "UNIVERSITY",
    "college": "UNIVERSITY",
    "programming": "PROGRAM",
    "program": "PROGRAM",
    "computer": "COMPUTER",
    "email": "EMAIL",
    "feeling": "FEEL",
    "feel": "FEEL",
    "do": "DO",
    "does": "DO",
    "did": "DO",
    "doing": "DO",
    # The corpus (and ASL glossing) uses one form of the auxiliary:
    # "he has gone" / "they had gone" -> HAVE.
    "has": "HAVE",
    "had": "HAVE",
    "everyone": "EVERYONE",
    "everybody": "EVERYONE",
    "hello": "HELLO",
    "please": "PLEASE",
    "sorry": "SORRY",
    "yes": "YES",
    "no": "NO",
    "not": "NOT",
    "never": "NEVER",
    "always": "ALWAYS",
    "now": "NOW",
    "today": "TODAY",
    "tomorrow": "TOMORROW",
    "yesterday": "YESTERDAY",
    "morning": "MORNING",
    "night": "NIGHT",
    "happy": "HAPPY",
    "sad": "SAD",
    "tired": "TIRED",
    "hungry": "HUNGRY",
    "thirsty": "THIRSTY",
    "help": "HELP",
    "need": "NEED",
    "want": "WANT",
    "love": "LOVE",
    "like": "LIKE",
    "hate": "HATE",
    "finish": "FINISH",
    "finished": "FINISH",
    "done": "FINISH",
    "again": "AGAIN",
    "family": "FAMILY",
    "school": "SCHOOL",
    "water": "WATER",
    "food": "FOOD",
    "eat": "EAT",
    "drink": "DRINK",
    "name": "NAME",
    "sign": "SIGN",
    "language": "LANGUAGE",
    "american sign language": "ASL",
    "asl": "ASL",
    "book": "BOOK",
    "friend": "FRIEND",
    "time": "TIME",
    "day": "DAY",
    "week": "WEEK",
    "year": "YEAR",
    "people": "PEOPLE",
    "person": "PERSON",
    "man": "MAN",
    "woman": "WOMAN",
    "boy": "BOY",
    "girl": "GIRL",
}

NUMBER_WORDS = {
    "zero": "ZERO",
    "one": "ONE", "two": "TWO", "three": "THREE", "four": "FOUR",
    "five": "FIVE", "six": "SIX", "seven": "SEVEN", "eight": "EIGHT",
    "nine": "NINE", "ten": "TEN",
}

# Digit -> the number sign the avatar plays (ASL signs numbers digit by digit).
# The gloss string itself keeps the numeral ("15", "2008"), which is how ASL
# notation writes it; only the animation is spelled out digit by digit.
DIGIT_GLOSS = {
    "0": "ZERO", "1": "ONE", "2": "TWO", "3": "THREE", "4": "FOUR",
    "5": "FIVE", "6": "SIX", "7": "SEVEN", "8": "EIGHT", "9": "NINE",
}

# Words the avatar has an animation for are matched case-insensitively.
_CONTRACTIONS = {
    "i'm": "i am", "you're": "you are", "we're": "we are",
    "they're": "they are", "it's": "it is", "he's": "he is",
    "she's": "she is", "isn't": "is not", "aren't": "are not",
    "wasn't": "was not", "weren't": "were not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "can't": "can not",
    "cannot": "can not", "won't": "will not", "wouldn't": "would not",
    "shouldn't": "should not", "haven't": "have not", "hasn't": "have not",
    "i've": "i have", "we've": "we have", "i'll": "i will",
    "you'll": "you will", "let's": "let us",
    # "'d" and "'ll" used to survive as a stray letter D / L in the gloss.
    "i'd": "i would", "you'd": "you would", "he'd": "he would",
    "she'd": "she would", "we'd": "we would", "they'd": "they would",
    "he'll": "he will", "she'll": "she will", "we'll": "we will",
    "they'll": "they will", "it'll": "it will",
    # contracted copula in questions: "there's" -> "there is" (the copula is
    # then dropped by the normal rules instead of leaving a "s" behind)
    "that's": "that is", "there's": "there is", "here's": "here is",
    "who's": "who is", "what's": "what is", "where's": "where is",
    "when's": "when is", "why's": "why is", "how's": "how is",
    "couldn't": "could not", "mustn't": "must not", "needn't": "need not",
}

# Auxiliary words that carry NO meaning of their own in ASL: English uses them to
# build questions and tenses, ASL builds those with facial grammar and word order.
# They are dropped (with a note), exactly like the copula.
AUXILIARY_DROP = {"do", "does", "did"}

# English words whose trailing "s" is not a plural marker. Stripping it would
# produce a different (wrong) word: news -> new, politics -> politic, ...
NON_PLURAL = {
    "news", "this", "his", "has", "was", "does", "yes", "plus", "lens", "bus",
    "gas", "chaos", "series", "species", "always", "perhaps", "besides",
    "physics", "mathematics", "economics", "statistics", "politics", "ethics",
    "athletics", "business", "process", "success", "address", "class",
    "press", "stress", "cross", "miss", "kiss", "pass", "glass", "grass",
    "mass", "less", "boss", "loss", "tourist", "artist",
    # demonstratives: these -> "the" is not a plural of anything
    "these", "those", "whose",
}

# "-ing" words whose stem happens to be a different English word:
# thing -> thin, bring -> brine, evening -> even. Never strip those.
ING_TRAPS = {"thing", "bring", "evening", "spring", "string", "during",
             "ceiling", "clothing", "morning", "nothing", "something",
             "anything", "everything"}

# Plurals that do not follow the "-s" rule.
IRREGULAR_PLURAL = {
    "children": "child", "men": "man", "women": "woman", "feet": "foot",
    "teeth": "tooth", "mice": "mouse", "geese": "goose", "oxen": "ox",
    "knives": "knife", "wives": "wife", "lives": "life", "leaves": "leaf",
    "wolves": "wolf", "halves": "half", "shelves": "shelf", "people": "people",
}

# Past / past-participle forms ASL simply signs in the base form.
IRREGULAR_VERB = {
    "made": "make", "went": "go", "gone": "go", "took": "take", "taken": "take",
    "spoke": "speak", "spoken": "speak", "wrote": "write", "written": "write",
    "sent": "send", "gave": "give", "given": "give", "found": "find",
    "thought": "think", "bought": "buy", "taught": "teach", "brought": "bring",
    "caught": "catch", "kept": "keep", "left": "leave", "felt": "feel",
    "told": "tell", "held": "hold", "stood": "stand", "heard": "hear",
    "meant": "mean", "met": "meet", "lost": "lose", "paid": "pay",
    "said": "say", "saw": "see", "seen": "see", "sat": "sit", "ran": "run",
    "ate": "eat", "eaten": "eat", "drank": "drink", "drunk": "drink",
    "broke": "break", "broken": "break", "chose": "choose", "chosen": "choose",
    "drew": "draw", "drawn": "draw", "flew": "fly", "flown": "fly",
    "grew": "grow", "grown": "grow", "knew": "know", "known": "know",
    "wore": "wear", "worn": "wear", "won": "win", "drove": "drive",
    "driven": "drive", "rode": "ride", "ridden": "ride", "put": "put",
    "cut": "cut", "set": "set", "read": "read", "became": "become",
    "began": "begin", "begun": "begin", "built": "build", "fell": "fall",
    "fallen": "fall", "froze": "freeze", "frozen": "freeze", "hid": "hide",
    "hidden": "hide", "held": "hold", "led": "lead", "lent": "lend",
    "rose": "rise", "risen": "rise", "shone": "shine", "shot": "shoot",
    "shut": "shut", "slid": "slide", "spent": "spend", "stole": "steal",
    "stolen": "steal", "struck": "strike", "swam": "swim", "swum": "swim",
    "woke": "wake", "woken": "wake", "wound": "wind", "wept": "weep",
}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
_signs_cache: Optional[Dict] = None
_sentences_cache: Optional[Dict] = None


def load_signs() -> Dict:
    """Load the avatar animation library (data/asl_signs.json)."""
    global _signs_cache
    if _signs_cache is None:
        if not config.ASL_SIGNS_FILE.exists():
            raise FileNotFoundError(
                f"Animation library not found: {config.ASL_SIGNS_FILE}. "
                "The project files are incomplete."
            )
        with open(config.ASL_SIGNS_FILE, "r", encoding="utf-8") as fh:
            _signs_cache = json.load(fh)
    return _signs_cache


def load_sentences() -> Dict:
    """Load the sentence phrasebook (data/sentences.json)."""
    global _sentences_cache
    if _sentences_cache is None:
        if not config.SENTENCES_FILE.exists():
            raise FileNotFoundError(
                f"Sentence phrasebook not found: {config.SENTENCES_FILE}."
            )
        with open(config.SENTENCES_FILE, "r", encoding="utf-8") as fh:
            _sentences_cache = json.load(fh)
    return _sentences_cache


_wordlist_cache: Optional[frozenset] = None
_lexicon_cache: Optional[Dict[str, str]] = None


def load_wordlist() -> frozenset:
    """English word list (data/wordlist.txt) used to validate morphological
    guesses such as "countries" -> "country".

    Falls back to the keys we already know when the file is missing, so the
    engine still runs on a partial checkout.
    """
    global _wordlist_cache
    if _wordlist_cache is None:
        words = set(SYNONYMS.keys())
        if config.WORDLIST_FILE.exists():
            with open(config.WORDLIST_FILE, "r", encoding="utf-8") as fh:
                words.update(line.strip().lower() for line in fh if line.strip())
        _wordlist_cache = frozenset(words)
    return _wordlist_cache


def load_lexicon() -> Dict[str, str]:
    """Corpus-derived English -> gloss lexicon (data/lexicon.json).

    Built by tools/build_lexicon.py from the training half of ASLG-PC12.
    Optional: an empty dictionary is returned when it has not been generated,
    in which case the engine behaves exactly as the hand-written rules dictate.
    """
    global _lexicon_cache
    if _lexicon_cache is None:
        if config.LEXICON_FILE.exists():
            with open(config.LEXICON_FILE, "r", encoding="utf-8") as fh:
                _lexicon_cache = json.load(fh)
        else:
            _lexicon_cache = {}
    return _lexicon_cache


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    """Lowercase, expand contractions, strip punctuation, collapse spaces."""
    text = text.strip().lower()
    # Smart quotes are what word processors actually produce ("don’t"), and the
    # contraction table below only knows the straight form.
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    for a, b in _CONTRACTIONS.items():
        text = text.replace(a, b)
    # Possessives are not a separate sign: "women's" -> "women", "James'" ->
    # "james". Without this the apostrophe becomes a space and a stray "s"
    # ends up in the gloss as its own (unsigned) token.
    text = text.replace("'s", " ")
    # Keep hyphens inside words like "sign-language"? We normalise them away.
    text = text.replace("-", " ")
    text = re.sub(rf"[{re.escape(string.punctuation)}]", " ", text)
    # Names and borrowed words keep their accents ("Roithová"); ASL gloss
    # notation is plain ASCII, so fold the diacritics instead of emitting a
    # letter the avatar has no handshape for.
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def _find_animation(gloss: str, signs: Dict) -> Optional[Dict]:
    """Look up an animation spec for a gloss (exact, then loose match)."""
    table = signs.get("signs", {})
    if gloss in table:
        return table[gloss]
    # Loose match: ignore case / underscores / spaces
    wanted = gloss.replace("_", "-").replace(" ", "-").upper()
    for key, spec in table.items():
        if key.replace("_", "-").replace(" ", "-").upper() == wanted:
            return spec
    return None


def _morphology_fallback(tok: str, signs: Dict,
                         wordlist: Optional[frozenset] = None) -> Optional[str]:
    """
    Reduce an English inflection to the base form that ASL actually signs.

    ASL does not inflect for number or tense - "cats", "the cat" and "two cats"
    are all signed CAT - so the gloss has to use the base form:

        cats      -> CAT          dogs      -> DOG
        countries -> COUNTRY      children  -> CHILD
        sleeping  -> SLEEP        making    -> MAKE
        sitting   -> SIT          voted     -> VOTE
        made      -> MAKE         went      -> GO

    A candidate is only accepted when it is a real English word (data/wordlist.txt),
    which is what stops rules like "-s -> strip" from producing "news" -> "new".
    An animation is NOT required: a base form with no animation is fingerspelled,
    which is still the correct gloss.

    Comparatives ("-er") are deliberately NOT stripped: agent nouns
    ("director", "member", "teacher") are far more common than "bigger"/"faster"
    and stripping those would produce a different word.

    Returns the gloss to use, or None when nothing matches (-> keep the token).
    """
    if wordlist is None:
        wordlist = load_wordlist()

    def is_word(candidate: str) -> bool:
        return candidate.lower() in wordlist

    # --- irregular forms -------------------------------------------------- #
    if tok in IRREGULAR_PLURAL:
        base = IRREGULAR_PLURAL[tok]
        if base != tok:
            return base.upper()
    if tok in IRREGULAR_VERB:
        return IRREGULAR_VERB[tok].upper()

    # --- plural: "cats" -> "cat" ----------------------------------------- #
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith("ss") \
            and tok not in NON_PLURAL:
        if tok.endswith("ies"):
            for c in (tok[:-3] + "y", tok[:-1]):        # countries -> country
                if is_word(c):
                    return c.upper()
        if tok.endswith("es"):
            for c in (tok[:-2], tok[:-1]):              # boxes -> box, goes -> go
                if is_word(c):
                    return c.upper()
        if is_word(tok[:-1]):                           # cats -> cat
            return tok[:-1].upper()

    # --- progressive: "sleeping" -> "sleep" / "making" -> "make" ---------- #
    if tok.endswith("ing") and len(tok) > 4 and tok not in ING_TRAPS:
        stem = tok[:-3]
        cands = [stem, stem + "e"]
        if len(stem) > 2 and stem[-1] == stem[-2]:       # sitting -> sitt -> sit
            cands.append(stem[:-1])
        for c in cands:
            if is_word(c):
                return c.upper()

    # --- past tense: "voted" -> "vote", "walked" -> "walk" --------------- #
    # len > 4 keeps the four letter look-alikes out (seed -> see, feed -> fee,
    # shed -> she, used -> use); the corpus-trained lexicon covers those.
    if tok.endswith("ed") and len(tok) > 4:
        cands = []
        if tok.endswith("ied"):
            cands.append(tok[:-3] + "y")                 # clarified -> clarify
        cands += [tok[:-1], tok[:-2]]                    # voted -> vote, walked -> walk
        stem = tok[:-2]
        if len(stem) > 2 and stem[-1] == stem[-2]:       # stopped -> stapp -> stop
            cands.append(stem[:-1])
        for c in cands:
            if is_word(c):
                return c.upper()

    return None


def number_steps(token: str, signs: Dict) -> List[Dict]:
    """Animation steps for a numeric token ("15" -> ONE, FIVE).

    Numbers are signed digit by digit in ASL, and the library has a real sign
    for every digit (ZERO..TEN), so a number is *supported*, not fingerspelled.
    """
    table = signs.get("signs", {})
    steps: List[Dict] = []
    for ch in token:
        gloss = DIGIT_GLOSS.get(ch)
        spec = table.get(gloss) if gloss else None
        if spec is None:
            return []                      # not a plain 0-9 digit -> caller decides
        steps.append({"type": "sign", "gloss": ch, "supported": True,
                      "animation": spec, "fingerspell": False,
                      "kind": "number"})
    return steps


def fingerspell_steps(word: str, signs: Dict) -> List[Dict]:
    """
    Build fingerspelling steps for a word.

    Fingerspelling IS authentic ASL - it is exactly what a signer does with a
    word that has no common sign, so this is an honest fallback (the UI also
    shows a clear message).
    """
    steps: List[Dict] = []
    alphabet = signs.get("alphabet", {})
    for ch in word.upper():
        if ch in string.ascii_uppercase and ch in alphabet:
            spec = dict(alphabet[ch])
            spec["gloss"] = ch
            spec["kind"] = "fingerspell"
            steps.append({"type": "sign", "gloss": ch, "supported": True,
                          "animation": spec, "fingerspell": True})
        elif ch.isdigit():
            # A digit inside a word-like token still has a real number sign.
            sub = number_steps(ch, signs)
            if sub:
                steps.extend(sub)
            else:
                steps.append({"type": "unsupported", "gloss": ch,
                              "supported": False,
                              "reason": "no animation for this character"})
        elif ch.isalnum():
            steps.append({"type": "unsupported", "gloss": ch,
                          "supported": False,
                          "reason": "no animation for this character"})
    return steps


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def translate_text(text: str) -> Dict:
    """
    Translate an English sentence into an ASL sign sequence for the avatar.

    Returns
    -------
    {
      "input": str,
      "gloss": "HELLO YOU HOW",           # ASL gloss (sign order)
      "steps": [ ... animation specs ... ],
      "unsupported_words": ["programming"],
      "notes": ["Dropped article 'the'", ...],
      "question": null | "wh" | "yes_no",
      "fully_supported": bool,
      "sign_count": int,
      "fingerspelled_count": int,
    }
    """
    signs = load_signs()
    phrasebook = load_sentences()
    wordlist = load_wordlist()
    lexicon = load_lexicon()

    notes: List[Dict[str, str]] = []
    original = text.strip()
    if not original:
        return {
            "input": "", "gloss": "", "steps": [],
            "unsupported_words": [], "notes": [],
            "question": None, "fully_supported": True,
            "sign_count": 0, "fingerspelled_count": 0,
        }

    norm = normalize(original)

    # ------------------------------------------------------------------ #
    # 1) Whole-sentence phrasebook (authentic ASL order for known sentences)
    # ------------------------------------------------------------------ #
    if norm in phrasebook:
        entry = phrasebook[norm]
        gloss_tokens = entry["gloss"].split()
        notes.append({
            "rule": "phrasebook",
            "detail": entry.get("note", "Matched a known sentence."),
        })
        steps, unsupported = _gloss_to_steps(gloss_tokens, signs, notes)
        return _build_result(original, gloss_tokens, steps, unsupported,
                             notes, entry.get("question"))

    # ------------------------------------------------------------------ #
    # 2) Rule based glossing for arbitrary sentences
    # ------------------------------------------------------------------ #
    raw_tokens = norm.split()
    # Question detection runs on the plain words ("how are you ..." must still
    # be seen as a WH-question even if the phrase has its own sign).
    question = _detect_question(raw_tokens, original)
    # Multi-word expressions that have their own sign ("no one" -> NOBODY).
    tokens = _match_phrases(raw_tokens)

    # 2a. Drop articles and the copula
    kept: List[str] = []
    for tok in tokens:
        if tok in ARTICLES:
            notes.append({"rule": "drop-article",
                          "detail": f"Dropped article '{tok}' (usually not signed in ASL)."})
            continue
        if tok in COPULA:
            notes.append({"rule": "drop-copula",
                          "detail": f"Dropped '{tok}' (ASL usually omits 'to be')."})
            continue
        if tok in AUXILIARY_DROP:
            notes.append({
                "rule": "drop-auxiliary",
                "detail": f"Dropped '{tok}' - ASL builds questions and tenses "
                          "with facial grammar and word order, not with the "
                          "English auxiliary verbs 'do/does/did'.",
            })
            continue
        if tok in FILLERS and tok not in ("here", "there"):
            notes.append({"rule": "drop-filler",
                          "detail": f"Dropped function word '{tok}'."})
            continue
        kept.append(tok)

    # 2b. Move WH word to the end (ASL question structure)
    wh_index = None
    for i, tok in enumerate(kept):
        if tok in WH_WORDS:
            wh_index = i
            break
    if wh_index is not None and wh_index != len(kept) - 1:
        wh = kept.pop(wh_index)
        kept.append(wh)
        notes.append({"rule": "wh-fronting",
                      "detail": f"Moved '{wh.upper()}' to the end of the "
                                "sentence (WH-questions put the question word last in ASL)."})
    elif wh_index is not None:
        notes.append({"rule": "wh-fronting",
                      "detail": "WH-word is already in final position."})

    # 2c. Negation to the end of the clause
    if "not" in kept:
        kept.remove("not")
        if kept and kept[-1] in WH_WORDS:
            # Rule 2b already parked the question word at the very end;
            # ASL keeps it last, so NOT goes directly in front of it.
            kept.insert(len(kept) - 1, "not")
            notes.append({"rule": "negation",
                          "detail": "Placed NOT before the final question "
                                    "word (negation sits at the end of the "
                                    "clause, but the WH-word stays last)."})
        elif kept and kept[-1] != "not":
            kept.append("not")
            notes.append({"rule": "negation",
                          "detail": "Placed NOT at the end of the sentence "
                                    "(ASL commonly negates at the end)."})
        elif not kept:
            kept.append("not")

    # 2d. Numbers, corpus-trained lexicon, pronouns, synonyms, morphology
    gloss_tokens: List[str] = []
    for tok in kept:
        if tok in PRONOUNS:
            gloss_tokens.append(PRONOUNS[tok])
        elif tok in NUMBER_WORDS:
            gloss_tokens.append(NUMBER_WORDS[tok])
        elif tok.isdigit():
            # The gloss keeps the numeral the way ASL notation does ("15",
            # "2008"); the avatar then signs it digit by digit (see number_steps).
            gloss_tokens.append(tok)
        elif lexicon and tok in lexicon:
            mapped = lexicon[tok]
            if mapped != tok.upper():
                notes.append({
                    "rule": "corpus-lexicon",
                    "detail": f"'{tok}' -> {mapped} (the form the ASLG-PC12 "
                              "training corpus actually uses for this word).",
                })
            gloss_tokens.append(mapped)
        elif tok in POSSESSIVES:
            gloss_tokens.append(POSSESSIVES[tok])
        elif tok in SYNONYMS:
            mapped = SYNONYMS[tok]
            if mapped != tok.upper():
                notes.append({"rule": "synonym",
                              "detail": f"'{tok}' -> {mapped}"})
            gloss_tokens.append(mapped)
        else:
            # Unknown word: try English plural / -ing / -ed morphology first,
            # otherwise send it through the fingerspelling path (honest, not fake).
            morph = _morphology_fallback(tok, signs, wordlist)
            if morph:
                notes.append({"rule": "morphology",
                              "detail": f"'{tok}' -> {morph} "
                                        f"(English inflection signed as its base form)."})
                gloss_tokens.append(morph)
            else:
                gloss_tokens.append(tok.upper())

    # ------------------------------------------------------------------ #
    # 3) Gloss -> animation steps (unknown words are fingerspelled)
    #    Two-token signs (GOOD + MORNING) are joined here, not in the gloss,
    #    so the gloss string stays readable and corpus-comparable.
    # ------------------------------------------------------------------ #
    steps, unsupported = _gloss_to_steps(gloss_tokens, signs, notes)

    if unsupported:
        notes.append({
            "rule": "fingerspell",
            "detail": "No animation exists for: "
                      + ", ".join(unsupported)
                      + " -> these are fingerspelled (which is real ASL "
                        "practice) and clearly marked in the interface.",
        })

    if question == "wh":
        notes.append({"rule": "question",
                      "detail": "WH-question: the avatar raises its eyebrows "
                                "and tilts its head while signing."})
    elif question == "yes_no":
        notes.append({"rule": "question",
                      "detail": "Yes/No question: the avatar raises its "
                                "eyebrows at the end of the sentence."})

    return _build_result(original, gloss_tokens, steps, unsupported,
                         notes, question)


# --------------------------------------------------------------------------- #
def _detect_question(tokens: List[str], raw_text: str = "") -> Optional[str]:
    """Classify the sentence as a WH-question, a Yes/No question, or neither.

    Detection order:
      1. any WH word present            -> "wh"  (eyebrows down)
      2. the raw sentence ends with '?' -> "yes_no" (eyebrows up)
      3. the sentence starts with an English auxiliary
         (can/is/are/do/does/did/...)   -> "yes_no"
      4. otherwise                      -> None
    """
    if not tokens:
        return None
    if any(t in WH_WORDS for t in tokens):
        return "wh"
    if raw_text.strip().endswith("?"):
        return "yes_no"
    if tokens[0] in AUXILIARY or tokens[0] in {"can", "may", "is", "are",
                                               "do", "does", "did", "will",
                                               "would", "should", "could"}:
        # Rule 3 without a '?' also catches COMMANDS ("Do not open the
        # door.", "Have a seat.") - those must not get question eyebrows.
        # An auxiliary followed by a subject ("Do you...", "Is John...")
        # still reads as a yes/no question.
        subjects = {"i", "you", "we", "he", "she", "it", "they",
                    "this", "that", "these", "those", "there"}
        if len(tokens) > 1 and tokens[1] in subjects:
            return "yes_no"
        return None
    return None


def _match_phrases(tokens: List[str]) -> List[str]:
    """Join multi-word expressions that have their own entry in SYNONYMS.

    ``SYNONYMS`` contains multi-word keys ("no one" -> NOBODY, "american sign
    language" -> ASL). They were unreachable while the engine only ever looked
    up a single token, so this greedy longest-match (4 -> 2 tokens) fixes that.
    """
    phrases = {k: v for k, v in SYNONYMS.items() if " " in k}
    if not phrases:
        return tokens
    out: List[str] = []
    i = 0
    while i < len(tokens):
        for n in (4, 3, 2):
            span = " ".join(tokens[i:i + n])
            if span in phrases:
                out.append(phrases[span])
                i += n
                break
        else:
            out.append(tokens[i])
            i += 1
    return out


def _gloss_to_steps(gloss_tokens: List[str], signs: Dict,
                    notes: List[Dict]) -> Tuple[List[Dict], List[str]]:
    """Convert gloss tokens into animation steps.

    Returns ``(steps, unsupported)`` where ``unsupported`` lists the gloss
    tokens that have no sign animation of their own (they are fingerspelled
    letter by letter, which is genuine ASL practice - the interface says so
    instead of pretending the sign exists).

    Two gloss tokens are played as a single animation when the library has
    that combined sign (GOOD + MORNING -> the GOOD-MORNING sign).  The gloss
    string keeps them apart, because that is how the corpus writes them.
    """
    steps: List[Dict] = []
    unsupported: List[str] = []
    # Never hide a function word inside a merged sign: the scorer (and a
    # reader of the gloss) must still be able to see it.
    merge_blocked = ({w.upper() for w in ARTICLES}
                     | {w.upper() for w in COPULA}
                     | {w.upper() for w in AUXILIARY}
                     | {w.upper() for w in FILLERS})

    i = 0
    while i < len(gloss_tokens):
        token = gloss_tokens[i]
        if token in {"Q", "?", "."}:
            i += 1
            continue

        # 1. two tokens that exist as one sign in the library
        if i + 1 < len(gloss_tokens):
            nxt = gloss_tokens[i + 1]
            if token not in merge_blocked and nxt not in merge_blocked:
                spec = _find_animation(f"{token}-{nxt}", signs)
                if spec is not None:
                    steps.append({"type": "sign", "gloss": f"{token}-{nxt}",
                                  "supported": True, "animation": spec,
                                  "fingerspell": False, "parts": [token, nxt]})
                    i += 2
                    continue

        # 2. numbers are signed digit by digit, never fingerspelled
        if token.isdigit():
            sub = number_steps(token, signs)
            if sub:
                steps.extend(sub)
                i += 1
                continue

        # 3. a normal sign
        spec = _find_animation(token, signs)
        if spec is not None:
            steps.append({"type": "sign", "gloss": token, "supported": True,
                          "animation": spec, "fingerspell": False})
            i += 1
            continue

        # 4. honest fallback
        sub = fingerspell_steps(token, signs)
        if sub:
            steps.extend(sub)
        else:
            steps.append({"type": "unsupported", "gloss": token,
                          "supported": False,
                          "reason": "no animation available"})
        unsupported.append(token)
        i += 1

    return steps, unsupported


def _build_result(original: str, gloss_tokens: List[str], steps: List[Dict],
                  unsupported: List[str], notes: List[Dict],
                  question: Optional[str]) -> Dict:
    supported_signs = [s for s in steps if s.get("supported")]
    fingerspelled = [s for s in steps if s.get("fingerspell")]
    return {
        "input": original,
        "gloss": " ".join(gloss_tokens),
        "steps": steps,
        "unsupported_words": unsupported,
        "notes": notes,
        "question": question,
        "fully_supported": not unsupported,
        "sign_count": len(supported_signs),
        "fingerspelled_count": len(fingerspelled),
    }


def question_type_of(text: str) -> Optional[str]:
    """Public helper used by the API for the phrasebook path too."""
    tokens = normalize(text).split()
    return _detect_question(tokens, text)
