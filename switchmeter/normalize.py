"""Tokenisation and orthographic normalisation.

Design notes
------------
* Emoji, URLs, @mentions and #hashtags are tokenised explicitly instead of being
  dropped by a bare ``\\b\\w+\\b`` pattern. In the pre-1.0 pipeline they vanished
  from both the numerator and the denominator, which silently distorted the
  percentages of very short reactions.
* Punctuation is not a token. Everything else (including emoji) is, so that
  "NON_LINGUISTIC" is measured rather than implied.
* Arabizi variant generation is bounded: at most ``max_variants`` forms, each
  produced by applying at most two documented phonological rewrites. The old
  unbounded ``str.replace`` cascade could generate dozens of forms per token and
  collide with unrelated lexicon entries.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional

# --- character classes ------------------------------------------------------

_ARABIC_RANGES = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)

_TIFINAGH_RANGES = (
    (0x2D30, 0x2D7F),  # Tifinagh (Amazigh)
)

EMOJI_CLASS = (
    "\U0001F300-\U0001FAFF"
    "\U0001F000-\U0001F2FF"
    "\u2600-\u27BF"
    "\u2B00-\u2BFF"
    "\uFE0F\u200D\u2764"
)

TOKEN_RE = re.compile(
    r"""
    (?P<url>https?://\S+|www\.\S+)
  | (?P<mention>@[\w.\-]+|(?:[ur]/)[\w\-]+)
  | (?P<hashtag>\#[\w\u0600-\u06ff\u2d30-\u2d7f\-]+)
  | (?P<emoji>[""" + EMOJI_CLASS + r"""])
  | (?P<word>[^\W_]+(?:['\u2019\-/.][^\W_]+)*)
  | (?P<punct>[^\s])
    """,
    re.UNICODE | re.VERBOSE,
)

_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_MULTI_REPEAT = re.compile(r"(.)\1{2,}")

# A slash inside a word is usually a compound separator ("pink/blue/green",
# "screamed/jumped"), except in measurements and ratios ("120km/h", "24/7", "1/2").
_MEASUREMENT_SLASH = re.compile(r"^(?:\d+[a-z]*/[a-z]+|\d+/\d+)$", re.IGNORECASE)

# Paralinguistic laughter is a closed morphological pattern in CMC, not a word
# list: any repetition of "ha/he/ho/hi" pairs, or of the standard acronyms.
_LAUGHTER_RE = re.compile(
    r"^(?:ha|he|ho|hi|eh){2,}$"
    r"|^(?:lol|lolol+|lmao+|rofl+|mdr+|ptdr+|xd+|xdd+)$",
    re.IGNORECASE,
)
_ASYMMETRIC_LAUGHTER_RE = re.compile(r"^[ah]{3,}$", re.IGNORECASE)
_FILLER_RE = re.compile(r"^(?:hm+|mm+|ah+|oh+|uh+|eh+|ehh+)$", re.IGNORECASE)


def configure_patterns(syllables=None, acronyms=None, fillers=None) -> None:
    """Rebuild the CMC patterns from configuration (the single hardcoded cell)."""
    global _LAUGHTER_RE, _ASYMMETRIC_LAUGHTER_RE, _FILLER_RE
    if syllables:
        pairs = "|".join(re.escape(item) for item in syllables)
        repeated = rf"^(?:{pairs}){{2,}}$"
        if acronyms:
            stretched = "|".join(re.escape(item) + "+" for item in acronyms)
            _LAUGHTER_RE = re.compile(repeated + rf"|^(?:{stretched})$", re.IGNORECASE)
        else:
            _LAUGHTER_RE = re.compile(repeated, re.IGNORECASE)
        letters = "".join(sorted({char for item in syllables for char in item}))
        _ASYMMETRIC_LAUGHTER_RE = re.compile(rf"^[{re.escape(letters)}]{{3,}}$", re.IGNORECASE)
    if fillers:
        _FILLER_RE = re.compile(
            "^(?:" + "|".join(re.escape(item) + "+" for item in fillers) + ")$",
            re.IGNORECASE,
        )

@dataclass(frozen=True)
class Token:
    """A single surface token with its position in the source text."""

    text: str
    kind: str  # word | emoji | url | mention | hashtag | punct
    start: int
    end: int

    @property
    def is_linguistic_candidate(self) -> bool:
        return self.kind == "word"


def tokenize(text: str, count_emoji: bool = True, count_hashtags: bool = True) -> List[Token]:
    """Split ``text`` into tokens, preserving order and offsets."""
    tokens: List[Token] = []
    for match in TOKEN_RE.finditer(text):
        kind = match.lastgroup or "punct"
        if kind == "punct":
            continue
        if kind == "emoji" and not count_emoji:
            continue
        if kind in ("hashtag", "mention") and not count_hashtags:
            continue
        surface = match.group(0)
        if kind == "word" and "." in surface:
            parts = surface.split(".")
            if len(parts) > 1 and all(len(part) >= 2 for part in parts):
                offset = match.start()
                for part in parts:
                    tokens.append(Token(part, "word", offset, offset + len(part)))
                    offset += len(part) + 1
                continue
        if kind == "word" and "/" in surface and not _MEASUREMENT_SLASH.match(surface):
            # Split a slash compound into its parts, keeping each part's offsets.
            offset = match.start()
            for part in surface.split("/"):
                if part:
                    tokens.append(Token(part, "word", offset, offset + len(part)))
                offset += len(part) + 1
            continue
        tokens.append(Token(surface, kind, match.start(), match.end()))
    return tokens


def has_arabic(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        for low, high in _ARABIC_RANGES:
            if low <= code <= high:
                return True
    return False


def has_tifinagh(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        for low, high in _TIFINAGH_RANGES:
            if low <= code <= high:
                return True
    return False


def script_of(text: str) -> str:
    """Return the script label used throughout the analysis."""
    arabic = has_arabic(text)
    tifinagh = has_tifinagh(text)
    latin = any("a" <= ch.lower() <= "z" for ch in text)
    active = sum((arabic, tifinagh, latin))
    if active > 1:
        return "Mixed"
    if arabic:
        return "Arabic"
    if tifinagh:
        return "Tifinagh"
    if latin:
        return "Latin"
    return "Other"


def is_emoji(text: str) -> bool:
    return bool(text) and bool(re.fullmatch(f"[{EMOJI_CLASS}]+", text))


def fold_latin(text: str) -> str:
    """Lower-case a Latin token and unify apostrophes."""
    return text.replace("\u2019", "'").replace("`", "'").lower()


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def strip_arabic_diacritics(text: str) -> str:
    return _ARABIC_DIACRITICS.sub("", text)


def collapse_elongation(word: str) -> Optional[str]:
    """Return the collapsed form if ``word`` shows expressive lengthening.

    ``helloooo -> hello``, ``goooood -> good``. Returns ``None`` when the token
    has no 3+ character run.
    """
    if not _MULTI_REPEAT.search(word):
        return None
    collapsed = _MULTI_REPEAT.sub(r"\1", word)
    return collapsed if collapsed != word else None


def is_laughter(word: str) -> bool:
    folded = word.lower().strip()
    return bool(_LAUGHTER_RE.match(folded) or _ASYMMETRIC_LAUGHTER_RE.match(folded))


def is_filler(word: str) -> bool:
    return bool(_FILLER_RE.match(word.lower().strip()))


# --- Arabizi normalisation --------------------------------------------------

# Documented, context-free rewrites. Each entry is (pattern, replacement,
# label). Applied at most ``max_depth`` times in sequence so that the number of
# candidate forms stays polynomial.
_ARABIZI_REWRITES = (
    ("ou", "o", "ou>o"),
    ("ou", "u", "ou>u"),
    ("u", "ou", "u>ou"),
    ("x", "ch", "x>ch"),
    ("x", "sh", "x>sh"),
    ("ch", "sh", "ch>sh"),
    ("sh", "ch", "sh>ch"),
    ("ch", "x", "ch>x"),
    ("sh", "x", "sh>x"),
    ("9", "q", "9>q"),
    ("7", "h", "7>h"),
    ("3", "a", "3>a"),
    ("5", "kh", "5>kh"),
    ("2", "a", "2>a"),
    ("e", "i", "e>i"),
    ("i", "e", "i>e"),
    ("yat", "ayat", "yat>ayat"),
    ("y", "i", "y>i"),
    ("w", "ou", "w>ou"),
)


def arabizi_variants(word: str, max_variants: int = 64, max_depth: int = 2) -> List[str]:
    """Bounded candidate spellings of a Darija token.

    The returned list is deterministic and always contains ``word`` itself. Only
    single-substitution and two-substitution forms are produced, capped at
    ``max_variants`` to keep lexicon lookups linear in practice.
    """
    base = word.lower().strip()
    seen = {base}
    frontier = [base]
    for _depth in range(max_depth):
        next_frontier: List[str] = []
        for form in frontier:
            for pattern, repl, _label in _ARABIZI_REWRITES:
                if pattern in form:
                    candidate = form.replace(pattern, repl)
                    if candidate not in seen and candidate:
                        seen.add(candidate)
                        next_frontier.append(candidate)
                        if len(seen) >= max_variants:
                            return sorted(seen)
        frontier = next_frontier
        if not frontier:
            break
    return sorted(seen)


def digit_phoneme_positions(word: str, phoneme_digits: str, excluded: str) -> List[int]:
    """Positions of digits that can plausibly be Arabizi phonemes.

    A digit qualifies only when it is *inside* the token (a letter follows it) and
    is one of the Arabizi phoneme digits. Trailing digits therefore do not count,
    which keeps "ps5", "mp3", "note9" and "gta5" out of the Darija bucket.
    """
    positions: List[int] = []
    lowered = word.lower()
    for index, ch in enumerate(lowered):
        if not ch.isdigit():
            continue
        if ch in excluded or ch not in phoneme_digits:
            continue
        if index + 1 >= len(lowered):
            continue  # trailing digit -> version/product string
        if not lowered[index + 1].isalpha():
            continue
        positions.append(index)
    return positions


def strip_wrapping_punctuation(word: str) -> str:
    return word.strip(".,!?:;\"'()[]{}<>…, -")


# Sound-based skeleton: spelling variants collapse onto one symbol per sound.
#   /ʃ/  written ch, sh, x        -> S
#   /x/  written kh, 5            -> X
#   /ɣ/  written gh               -> G
#   /q/  written q, 9             -> K
#   /ħ/  written 7, h (in 7-position) -> H is NOT merged: h stays h
_SKELETON_MAP = (
    ("ch", "S"), ("sh", "S"),
    ("kh", "X"), ("gh", "G"),
    ("th", "T"), ("dh", "D"),
    ("ou", "u"),
)
_SKELETON_DIGITS = {"5": "X", "9": "K", "3": "E", "7": "H"}
_SKELETON_VOWELS = set("aeiouy")


def darija_skeleton(word: str) -> str:
    """Consonant-sound skeleton for orthographic matching.

    koulchi, koullchi, koulchy, koulechi, kuuuuullleshy -> the same key, and
    chkon, xkon, shkon -> the same key; khalas and 5alas -> the same key.
    """
    candidate = word.lower()
    state = _SKELETON_STATE
    for source, replacement in state["sounds"]:
        candidate = candidate.replace(source, replacement)
    candidate = "".join(state["digits"].get(ch, ch) for ch in candidate)
    candidate = candidate.replace("x", "S")
    candidate = re.sub(r"(.)\1+", r"\1", candidate)
    return "".join(ch for ch in candidate if ch not in state["vowels"])




_SKELETON_STATE = {"sounds": _SKELETON_MAP, "digits": _SKELETON_DIGITS,
                   "vowels": _SKELETON_VOWELS}


def configure_skeleton(sounds=None, digits=None, vowels=None) -> None:
    """Replace the skeleton tables (called once from the analyzer)."""
    if sounds:
        _SKELETON_STATE["sounds"] = tuple((a, b) for a, b in sounds)
    if digits:
        _SKELETON_STATE["digits"] = {str(a): b for a, b in digits}
    if vowels:
        _SKELETON_STATE["vowels"] = set(vowels)
