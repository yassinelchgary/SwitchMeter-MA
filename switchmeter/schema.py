"""Shared vocabulary: evidence records, language and category taxonomies."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

# Languages are the repertoire varieties of the study. "Arabic" is deliberately
# an umbrella: Arabic-script tokens cannot be dialect-attributed without a
# dialect-ID model, so script is tracked separately (see ``Evidence.script``).
LINGUISTIC_LANGUAGES = (
    "English",
    "Moroccan Arabic",
    "Arabic",
    "Amazigh",
    "French",
    "Spanish",
    "Italian",
)

NON_LINGUISTIC_LANGUAGES = ("Non-Linguistic", "Named Entity")

CATEGORIES = (
    "ENGLISH_MATRIX",
    "ENGLISH_SLANG",
    "ENGLISH_TYPO",
    "ENGLISH_CLITIC",
    "FRENCH",
    "SPANISH",
    "ITALIAN",
    "DARIJA_LEXICON",
    "DARIJA_ATTESTED",
    "DARIJA_ARABIZI",
    "DARIJA_MORPHOLOGY",
    "ARABIC_SCRIPT",
    "TIFINAGH_SCRIPT",
    "NAMED_ENTITY",
    "AMBIGUOUS_COGNATE",
    "NON_LINGUISTIC",
    "UNRESOLVED_OOV",
)

# Evidence tiers. These are ordered evidence strengths, not calibrated
# probabilities; ``evaluate.py`` reports empirical accuracy per tier so that the
# calibration claim is measured rather than assumed.
TIERS: Dict[str, float] = {
    "non_linguistic": 1.00,
    "arabic_script": 1.00,
    "tifinagh_script": 1.00,
    "closed_class": 1.00,
    "curated_lexicon": 1.00,
    "named_entity": 0.90,
    "attested": 0.90,
    "slang": 0.85,
    "arabizi": 0.85,
    "wordlist": 0.85,
    "paralinguistic": 0.85,
    "morphology": 0.80,
    "accent_restored": 0.80,
    "weak_frequency": 0.80,
    "lengthening": 0.78,
    "typo": 0.75,
    "context_cognate": 0.72,
    "ambiguous": 0.50,
    "unresolved": 0.00,
}


@dataclass(frozen=True)
class Evidence:
    """One token-level classification decision with its provenance."""

    token: str
    language: str
    category: str
    tier: float
    rule: str
    script: str
    source: str = ""

    @property
    def is_linguistic(self) -> bool:
        return self.language in LINGUISTIC_LANGUAGES

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def merge_language(language: str, script: str) -> str:
    """Variety label used for switch metrics.

    Arabic-script Arabic keeps its own label so that script choice is visible in
    the repertoire; ``merge`` below collapses it with Latin Darija for the
    robustness check reported alongside.
    """
    return language


def collapse_variety(language: str, script: str) -> str:
    """Collapse Arabic-script Arabic and Latin Darija into one vernacular label."""
    if language in ("Moroccan Arabic", "Arabic"):
        return "Darija/Arabic"
    return language
