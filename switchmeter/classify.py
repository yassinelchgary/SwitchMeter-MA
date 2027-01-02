"""Token-level language identification.

The classifier is an ordered evidence pipeline. Each step either decides the
token or passes it on; the first decisive evidence wins, and every decision
carries the tier that produced it. Order is part of the method, so it is
documented here and in docs/METHODOLOGY.md:

 1. non-linguistic technical classes (numbers, currency, units, dates, times)
 2. Arabic script
 3. paralinguistic laughter / fillers
 4. expressive lengthening (re-analysed on the collapsed form)
 5. named entities (spaCy spans + toponym gazetteer), with lexical precedence
 6. English closed-class words (matrix-language prior)
 7. Romance closed-class words
 8. CMC slang / abbreviations (sanitised lexicons)
 9. European open-class frequency, on one per-million scale
11. Arabizi orthography (a property of the token, checked before lexicon lookups)
12. curated Darija lexicons (exact, then bounded orthographic variants)
13. Darija corpus attestation (DODa sentence corpus)
14. Maghrebi agglutinative morphology, gated on stem attestation
15. English clitics and contraction forms
16. regular English inflections
17. NLTK English word list
18. accent-restored Romance forms (unaccented Spanish/Italian/French)
19. multilingual typo normalisation
20. honest out-of-vocabulary

Two decisions are deliberately *not* made here: script is recorded separately
from language, and ambiguity is preserved as AMBIGUOUS_COGNATE rather than being
resolved by a coin flip.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from spellchecker import SpellChecker

from .config import Settings
from .lexicons import LexiconBundle, load_lexicons
from .ner import NerEngine, span_at
from .normalize import (
    Token,
    arabizi_variants,
    collapse_elongation,
    digit_phoneme_positions,
    fold_latin,
    has_arabic,
    is_filler,
    is_laughter,
    script_of,
    strip_accents,
    strip_arabic_diacritics,
    strip_wrapping_punctuation,
    tokenize,
)
from .schema import Evidence, LINGUISTIC_LANGUAGES, TIERS

# --- technical / non-linguistic patterns (closed ISO / platform classes) ----
RE_PURE_NUM = re.compile(r"^\d+(?:[.,]\d+)?$")
RE_CURRENCY = re.compile(
    r"^(?:[$€£¥₹₽₩]\d+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?(?:dh|dhs|eur|usd|mad|gbp|€|\$|£))$",
    re.IGNORECASE,
)
RE_MEASUREMENT = re.compile(
    r"^\d+(?:[.,]\d+)?(?:km|m|cm|mm|kg|g|mg|lbs?|gb|mb|kb|tb|mph|km/h|yo|y/o|yrs?|hrs?|min|°?[cf]|%)$",
    re.IGNORECASE,
)
RE_DATE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}$")
RE_TIME = re.compile(r"^\d{1,2}(?::\d{2})?(?:am|pm|h)$", re.IGNORECASE)
RE_ORDINAL = re.compile(r"^\d+(?:st|nd|rd|th)$", re.IGNORECASE)
RE_ERA = re.compile(r"^\d{1,4}(?:ad|bc|bce|ce)$", re.IGNORECASE)
RE_ARABIC = re.compile(r"[\u0600-\u06ff]")
RE_TIFINAGH = re.compile(r"[\u2d30-\u2d7f]")
RE_REPEAT_PAIR = re.compile(r"(.)\1{2,}")

_WORDLIST_SUFFIXES = ("re", "ve", "ll", "s", "t", "d", "m")

# Regular English inflections: (suffix, replacement for the suffix)
_INFLECTIONS = (
    ("ies", "y"),
    ("ing", ""),
    ("ing", "e"),
    ("es", ""),
    ("es", "e"),
    ("ed", ""),
    ("ed", "e"),
    ("ly", ""),
    ("er", ""),
    ("est", ""),
    ("s", ""),
)

# Productive English derivational suffixes, used to explain capitalised brand
# derivatives ("Facebookified") as words rather than entities.
_DERIVATIONS = (
    ("ification", "ify"),
    ("ified", "ify"),
    ("ifies", "ify"),
    ("ifying", "ify"),
    ("ization", "ize"),
    ("isation", "ise"),
    ("ised", "ise"),
    ("ising", "ise"),
    ("ness", ""),
    ("ism", ""),
    ("ish", ""),
    ("like", ""),
    ("based", ""),
    ("driven", ""),
)

_LANGUAGE_TO_CATEGORY = {
    "English": "ENGLISH_MATRIX",
    "Moroccan Arabic": "DARIJA_LEXICON",
    "Arabic": "ARABIC_SCRIPT",
    "Amazigh": "TIFINAGH_SCRIPT",
    "French": "FRENCH",
    "Spanish": "SPANISH",
    "Italian": "ITALIAN",
}

_QUANTITY_ENGLISH = re.compile(r"^(?:\d{1,4}(?:[-\u2013]\d{1,4})?)-?([a-z]+)$")

_EN_CLITICS = frozenset({"s", "t", "re", "ve", "ll", "d", "m"})

_STOPWORD_LANG = {"fr": "French", "es": "Spanish", "it": "Italian"}
_LANG_CODE = {"English": "en", "French": "fr", "Spanish": "es", "Italian": "it"}

# French elided articles/pronouns. The apostrophe is inside the token, so these
# would otherwise be OOV ("l'immigration", "qu'il").
_FRENCH_ELISION = re.compile(
    r"^(?:l|d|n|j|m|t|s|c|qu|jusqu|lorsqu|puisqu)['\u2019]", re.IGNORECASE
)

# Productive English prefixes that form hyphenated compounds in this corpus.
_EN_PREFIXES = frozenset({
    "anti", "non", "semi", "multi", "self", "pro", "pre", "post", "un", "re",
    "co", "inter", "intra", "sub", "super", "hyper", "micro", "macro", "ultra",
    "auto", "bio", "eco", "geo", "neo", "pan", "trans", "over", "under", "mid",
    "high", "low", "long", "short", "well", "ill", "socio", "psycho", "techno",
})

# British -> American spelling, checked against the reference lists.
# Romance derivational suffixes, mapped to the languages they identify. Ordered so
# that longer endings are tested before shorter ones.
_ROMANCE_SUFFIXES = (
    ("ciones", ("es",)), ("ismos", ("es", "it")), ("istas", ("es", "it")),
    ("dades", ("es",)), ("zione", ("it",)), ("zioni", ("it",)),
    ("cion", ("es",)), ("ismo", ("es", "it")), ("ista", ("es", "it")),
    ("dad", ("es",)), ("ita", ("it",)), ("ment", ("fr",)), ("tion", ("fr",)),
    ("ance", ("fr",)), ("ence", ("fr",)), ("ité", ("fr",)),
)
_UK_TO_US = (
    ("isation", "ization"), ("ising", "izing"), ("ised", "ized"), ("ise", "ize"),
    ("ysed", "yzed"), ("yse", "yze"), ("ouring", "oring"), ("oured", "ored"),
    ("our", "or"), ("lled", "led"), ("lling", "ling"),
)


@dataclass(frozen=True)
class Decision:
    """A context-free classification outcome."""

    kind: str  # "evidence" | "cognate"
    language: str = ""
    category: str = ""
    tier: float = 0.0
    rule: str = ""
    source: str = ""
    candidates: Tuple[str, ...] = ()


class Analyzer:
    """Evidence-scored token classifier and post analyser."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        lexicons: Optional[LexiconBundle] = None,
        ner: Optional[NerEngine] = None,
        load_lexicons_now: bool = True,
    ) -> None:
        self.settings = settings or Settings()
        if lexicons is None and load_lexicons_now:
            lexicons = load_lexicons(self.settings)
        if lexicons is None:
            raise ValueError("An Analyzer needs a LexiconBundle")
        self.lex = lexicons
        self.ner = ner if ner is not None else NerEngine(self.settings)
        self.warnings: List[str] = list(self.lex.warnings) + list(self.ner.warnings)

        # thresholds
        self.strong = float(self.settings.get("frequency.min_pm_strong", 2.0))
        self.weak = float(self.settings.get("frequency.min_pm_weak", 0.02))
        self.cognate_ratio = float(self.settings.get("frequency.cognate_ratio", 0.5))
        self.cognate_span = float(self.settings.get("frequency.cognate_span", 10.0))
        hard_cfg = self.settings.section("hardcoded")
        self.article_letters = frozenset(hard_cfg.get("article_letters", ("l", "b", "f", "d")))
        self.final_letters = frozenset(hard_cfg.get("sentence_final_letters", ("l", "b", "d", "f", "w")))
        self.clitic_tails = frozenset(hard_cfg.get("clitic_tails", ("s", "t", "re", "ve", "ll", "d", "m")))
        self.phonograms = {a: b for a, b in hard_cfg.get("cmc_phonograms", (("u", "you"), ("r", "are")))}
        self.darija_conjunctions = frozenset(
            str(item).lower() for item in (self.settings.get("darija.conjunctions") or ())
        )
        from .normalize import configure_skeleton as _configure_skeleton
        _configure_skeleton(
            sounds=hard_cfg.get("skeleton_sounds"),
            digits=hard_cfg.get("skeleton_digits"),
            vowels=hard_cfg.get("skeleton_vowels"),
        )
        # Two languages must both be well attested before a token is called a
        # homograph; a marginal second hit (2.3/M for Spanish "hi") is noise.
        self.homograph_min = self.strong * 2.0
        self.single_char_max = int(self.settings.get("frequency.single_char_max_len", 1))
        self.min_english_share = float(self.settings.get("ner.min_english_token_share", 0.5))

        # Darija resources
        self.min_attest = int(self.settings.get("darija.min_attest_count", 2))
        self.min_stem = int(self.settings.get("darija.min_stem_count", 3))
        self.darija_cognate_min = int(self.settings.get("darija.cognate_min_attest", 3))
        self.gazetteer_min_attest = int(self.settings.get("darija.gazetteer_min_attest", 5))
        self.slang_min_attest = int(self.settings.get("darija.slang_min_attest", 5))
        self.wordlist_darija_min = int(self.settings.get("darija.wordlist_min_attest", 5))
        morph = self.settings.section("morphology")
        self.morph = morph
        self.max_variants = 64

        # arabizi
        self.phoneme_digits = str(self.settings.get("arabizi.phoneme_digits", "379528"))
        self.excluded_digits = str(self.settings.get("arabizi.excluded_digits", "0146"))
        self.arabizi_min_letters = int(self.settings.get("arabizi.min_letters", 2))

        # tokenizer options
        self.count_emoji = bool(self.settings.get("tokenizer.count_emoji", True))
        self.count_hashtags = bool(self.settings.get("tokenizer.count_hashtags", True))

        # stopwords
        self.stopwords: Dict[str, frozenset] = {}
        self._load_stopwords()
        self.en_contractions = {
            sw.replace("'", ""): sw for sw in self.stopwords.get("en", ()) if "'" in sw
        }
        # Distinctive function words carry language information; shared ones ("li",
        # "la", "si", "e", "di") are also Darija vocabulary and say nothing.
        self.distinctive_stopwords: Dict[str, frozenset] = self._build_distinctive_stopwords()
        self.prior_dominance = float(self.settings.get("prior.dominance_threshold", 0.6))
        self.prior_margin = float(self.settings.get("prior.margin", 3.0))
        self.prior_context_margin = float(self.settings.get("prior.context_margin", 1.5))

        # Lexical hardcoding comes from config (one visible block), not code.
        hard = self.settings.section("hardcoded")
        self.en_prefixes = frozenset(hard.get("english_prefixes", _EN_PREFIXES))
        self.uk_to_us = tuple(tuple(pair) for pair in hard.get("uk_to_us", _UK_TO_US))
        self.inflections = tuple(tuple(pair) for pair in hard.get("inflections", _INFLECTIONS))
        self.derivations = tuple(hard.get("derivations", [s for s, _ in _DERIVATIONS]))
        self.romance_suffixes = tuple(
            (suffix, tuple(langs)) for suffix, langs in hard.get("romance_suffixes", _ROMANCE_SUFFIXES)
        )
        elision = hard.get("french_elision") or [p for p in _FRENCH_ELISION.pattern.split("|") if p]
        self.french_elision_re = re.compile(
            "^(?:" + "|".join(re.escape(p.strip("^()[]")) for p in elision) + ")['\u2019]",
            re.IGNORECASE,
        )
        from . import normalize as _normalize
        _normalize.configure_patterns(
            syllables=hard.get("laughter_syllables"),
            acronyms=hard.get("laughter_acronyms"),
            fillers=hard.get("fillers"),
        )

        from .normalize import darija_skeleton as _skeleton

        self._skeleton = _skeleton
        self._darija_skeletons: Dict[str, List[str]] = {}
        dropped_tokens = {str(item).lower() for item in self.lex.overrides.get("drop", [])}
        self.corpus_types: Dict[str, int] = {}
        _types_path = self.settings.root / "data" / "darija_corpus_types.csv"
        if _types_path.exists():
            import csv as _csv

            with open(_types_path, encoding="utf-8-sig", newline="") as _handle:
                for _row in _csv.DictReader(_handle):
                    _token = str(_row.get("token", "")).strip().lower()
                    if len(_token) >= 3 and _token not in dropped_tokens:
                        self.corpus_types[_token] = int(_row.get("sentences") or 0)
        for _word in list(self.lex.darija) + list(self.corpus_types):
            _key = _skeleton(_word)
            if len(_key) >= 3:
                self._darija_skeletons.setdefault(_key, []).append(_word)

        self._sp_en = SpellChecker(language="en")
        self._sp_romance: Dict[str, SpellChecker] = {}
        self._base_cached = functools.lru_cache(maxsize=500_000)(self._base_decision)
        self.stats = {"classifications": 0, "cache_hits": 0}

    # ------------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------------
    def _load_stopwords(self) -> None:
        try:
            from nltk.corpus import stopwords as nltk_stopwords

            # NLTK's English stopword list includes apostrophe-stripped clitic
            # fragments ("d", "m", "s", "t", "o", "y", "ll", "ve", "re", "ma")
            # that are not standalone English words and collide with Moroccan
            # Arabic particles ("d", "o") and French ("ma", "y").
            en_clitic_fragments = {"d", "m", "s", "t", "o", "y", "ll", "ve", "re", "ma"}
            mapping = {"en": "english", "fr": "french", "es": "spanish", "it": "italian"}
            for lang, name in mapping.items():
                try:
                    words = set(nltk_stopwords.words(name))
                    if lang == "en":
                        words -= en_clitic_fragments
                    self.stopwords[lang] = frozenset(words)
                except LookupError:
                    self.stopwords[lang] = frozenset()
                    self.warnings.append(f"NLTK stopwords '{name}' unavailable.")
        except Exception as exc:  # pragma: no cover
            self.stopwords = {}
            self.warnings.append(f"NLTK stopwords unavailable: {exc}")

    def _build_distinctive_stopwords(self) -> Dict[str, frozenset]:
        """Function words that actually indicate one language.

        A closed-class word shared with another reference language, or attested in
        the Darija corpus, is excluded: it cannot tell us which language the token
        is in, and using it as evidence is what made Italian absorb Darija function
        words ("li", "la", "si", "e", "di") in 1.0-ds.
        """
        codes = ("en", "fr", "es", "it")
        distinctive: Dict[str, frozenset] = {}
        for code in codes:
            others: set = set()
            for other in codes:
                if other != code:
                    others |= set(self.stopwords.get(other, ()))
            distinctive[code] = frozenset(
                word
                for word in self.stopwords.get(code, ())
                if word not in others and self._attest(word) < self.min_attest
            )
        return distinctive

    # ------------------------------------------------------------------
    # frequency helpers
    # ------------------------------------------------------------------
    def _pm(self, word: str, lang: str) -> float:
        """Per-million frequency.

        Single-character tokens are *not* attributed by frequency: "w" and "f" have
        non-zero counts in every reference dictionary because they are letters, but
        in Darija they are the prepositions "and" and "in". Closed-class single
        characters ("a", "I") are caught earlier by the stopword rule.
        """
        if len(word) <= self.single_char_max:
            return 0.0
        return self.lex.frequencies.pm(word, lang)

    def _scores(self, word: str) -> Dict[str, float]:
        langs = self.lex.frequencies.languages
        return {lang: self._pm(word, lang) for lang in langs}

    def _variants(self, word: str) -> List[str]:
        return arabizi_variants(word, max_variants=self.max_variants)

    def _darija_lookup(self, word: str) -> Optional[Tuple[str, str, float]]:
        """Return ``(matched_form, source, tier)`` for a Darija lexicon hit."""
        # Exact curated entries always win; spelling variants do not, when the token
        # is already an English word (muslim ~ moslim, cafe ~ cafe).
        if word not in self.lex.darija and self._pm(word, "en") >= self.weak:
            return None
        # An explicit slang entry is stronger evidence than a spelling variant.
        if word in self.lex.slang:
            return None
        if word in self.lex.darija:
            return word, self.lex.darija[word], TIERS["curated_lexicon"]
        for variant in self._variants(word):
            if variant != word and variant in self.lex.darija:
                return variant, self.lex.darija[variant], 0.95
        # Expressive elongation: bazzzz -> baz, baooooz -> baz.
        collapsed = collapse_elongation(word) or word
        if collapsed != word:
            if collapsed in self.lex.darija:
                return collapsed, self.lex.darija[collapsed], 0.9
            for variant in self._variants(collapsed):
                if variant in self.lex.darija:
                    return variant, self.lex.darija[variant], 0.9
        return None

    def _attest(self, word: str) -> int:
        return self.lex.attestation_count(word)

    def _is_darija(self, word: str) -> bool:
        return self._darija_lookup(word) is not None or self._attest(word) >= self.min_attest

    def _stem_attested(self, stem: str) -> bool:
        if len(stem) < int(self.morph.get("min_stem_len", 3)):
            return False
        if stem in self.lex.darija:
            return True
        if self._attest(stem) >= self.min_stem:
            return True
        return any(variant in self.lex.darija for variant in self._variants(stem))

    def _is_common_vocabulary(self, word: str) -> bool:
        """Common open/closed-class vocabulary, used for entity immunity.

        Deliberately excludes the NLTK word list: proper nouns such as "Tangier"
        appear there, and excluding them from entity status would be wrong.
        """
        if any(word in words for words in self.stopwords.values()):
            return True
        if max(self._scores(word).values(), default=0.0) >= self.strong:
            return True
        if self._is_darija(word):
            return True
        return word in self.lex.slang

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def classify(
        self,
        token_text: str,
        entity_label: str = "",
        context: Sequence[str] = (),
        prior: str = "",
        entity_count: int = 0,
    ) -> Evidence:
        """Classify one word token, resolving cognates with its context window.

        ``prior`` is the comment's dominant variety from the first pass; it only
        breaks ties and constrains weak evidence, it never overrides a decisive
        rule. See docs/METHODOLOGY.md §3.1.
        """
        self.stats["classifications"] += 1
        word = fold_latin(token_text)
        capitalized = bool(token_text) and token_text[0].isupper()
        is_upper = token_text.isupper() and any(ch.isalpha() for ch in token_text)
        decision = self._base_cached(word, entity_label, capitalized, prior, is_upper, entity_count)
        if decision.kind == "cognate":
            return self._resolve_cognate(token_text, word, decision.candidates, context, prior)
        if (
            decision.category == "NON_LINGUISTIC"
            and decision.rule == "Lone character (chat noise)"
            and word in self.final_letters
            and context
            and self._has_local_darija_context(context)
        ):
            return Evidence(
                token=token_text,
                language="Moroccan Arabic",
                category="DARIJA_LEXICON",
                tier=0.80,
                rule=f"Darija particle '{word}' in local Darija context",
                script=script_of(token_text),
                source="context",
            )
        if decision.category == "UNRESOLVED_OOV" and context:
            romance_typo = self._romance_typo_decision(token_text, word, context, prior)
            if romance_typo is not None:
                return romance_typo
        return Evidence(
            token=token_text,
            language=decision.language,
            category=decision.category,
            tier=decision.tier,
            rule=decision.rule,
            script=script_of(token_text),
            source=decision.source,
        )

    def classify_token(self, token_text: str) -> Evidence:
        """Context-free convenience wrapper (used by tests and the CLI)."""
        return self.classify(token_text, "", ())

    # ------------------------------------------------------------------
    # context-free decision
    # ------------------------------------------------------------------
    def _base_decision(
        self,
        word: str,
        entity_label: str = "",
        capitalized: bool = False,
        prior: str = "",
        is_upper: bool = False,
        entity_count: int = 0,
        allow_lengthening: bool = True,
    ) -> Decision:
        if not word:
            return self._unresolved()

        # 1. technical classes
        if (
            RE_PURE_NUM.match(word)
            or RE_CURRENCY.match(word)
            or RE_MEASUREMENT.match(word)
            or RE_DATE.match(word)
            or RE_TIME.match(word)
            or RE_ORDINAL.match(word)
            or RE_ERA.match(word)
        ):
            return Decision(
                "evidence", "Non-Linguistic", "NON_LINGUISTIC", TIERS["non_linguistic"],
                "Numeric / ISO measurement", "regex",
            )

        # 2. Arabic script
        if RE_ARABIC.search(word):
            return Decision(
                "evidence", "Arabic", "ARABIC_SCRIPT", TIERS["arabic_script"],
                "Unicode Arabic script", "unicode",
            )

        # 2b. Tifinagh script (Amazigh)
        if RE_TIFINAGH.search(word):
            return Decision(
                "evidence", "Amazigh", "TIFINAGH_SCRIPT", TIERS["tifinagh_script"],
                "Unicode Tifinagh script", "unicode",
            )

        # 3. paralinguistic laughter / fillers. Lexicalised CMC acronyms (lol, rofl,
        # omg) are handled as English slang further down, because they are words with
        # an English origin rather than pure paralanguage.
        if (is_laughter(word) or is_filler(word)) and word not in self.lex.slang:
            return Decision(
                "evidence", "Non-Linguistic", "NON_LINGUISTIC", TIERS["paralinguistic"],
                "CMC laughter / filler", "pattern",
            )

        # 4. expressive lengthening
        if allow_lengthening:
            collapsed = collapse_elongation(word) or word
            if collapsed and collapsed != word:
                inner = self._base_decision(collapsed, entity_label, capitalized, prior, is_upper, entity_count, False)
                darija_inner = inner.category.startswith("DARIJA")
                curated_inner = inner.source in ("darija_lexicon", "skeleton")
                if (
                    inner.kind == "evidence"
                    and inner.category not in ("UNRESOLVED_OOV", "NAMED_ENTITY")
                    and not (darija_inner and not curated_inner and prior != "Moroccan Arabic")
                ):
                    return Decision(
                        "evidence", inner.language, inner.category,
                        min(inner.tier, TIERS["lengthening"]),
                        f"Expressive lengthening of '{collapsed}' ({inner.rule})",
                        "lengthening",
                    )

        # 4b. Reviewed proper nouns (platforms, country acronyms, place aliases).
        # Lexical facts, not language evidence: they beat frequency, attestation and
        # the gazetteer. This is what stops "usa" being Italian ("usa" = he uses,
        # 61.8/M) and "instagram" being Darija (the DODa corpus mentions it).
        # Curated entries apply everywhere; dataset entries only to capitalised
        # tokens, so "turkey" the bird stays English while "Turkey" is a country.
        # Dataset names apply regardless of capitalisation (users rarely capitalise
        # cities or brands), but never over a word that has its own lexical evidence.
        if word in self.lex.proper_nouns and (
            word in self.lex.curated_proper_nouns
            or (
                self._attest(word) < self.min_attest
                and self._pm(word, "en") < self.strong
            )
        ):
            label = self.lex.proper_nouns[word]
            return Decision(
                "evidence", "Named Entity", "NAMED_ENTITY", TIERS["named_entity"],
                f"Known proper noun ({label})", "proper_noun",
            )

        # 5. named entities (lexical precedence applies)
        if entity_label:
            darija_word = self._is_darija(word)
            if word in self.lex.toponyms and not darija_word and self._attest(word) < self.gazetteer_min_attest:
                return self._entity(entity_label, "Toponym gazetteer")
            # Corroboration: a single uncorroborated span is not an entity.
            corroborated = (
                word in self.lex.curated_proper_nouns
                or entity_count >= 2
                or (is_upper and 2 <= len(word) <= 5)
            )
            if entity_label in ("PERSON", "ORG"):
                # Personal names and organisations need a resource or repetition.
                corroborated = word in self.lex.curated_proper_nouns or entity_count >= 2
            explainable = self._looks_like_english(word)
            if corroborated and not darija_word and not explainable and not self._is_common_vocabulary(word):
                return self._entity(entity_label, "spaCy entity span")

        if (
            word in self.lex.toponyms
            and not self._is_common_vocabulary(word)
            and self._attest(word) < self.gazetteer_min_attest
        ):
            return self._entity("GPE", "Toponym gazetteer (no NER span)")

        # 5c. Misspelt proper nouns ("morroco", "portugual", "casablanka").
        # Two-edit distance is too expensive against 160k English words, but cheap
        # against the ~160 known proper nouns, and these are the misspellings that
        # actually occur in the corpus.
        variant = self._proper_noun_variant(word)
        if variant is not None:
            return variant

        # 5d. All-caps tokens are acronyms, not Romance function words.
        if (
            is_upper
            and 2 <= len(word) <= 5
            and not any(ch.isdigit() for ch in word)
            and word not in self.lex.darija
            and self._attest(word) < self.min_attest
        ):
            if word in self.lex.proper_nouns:
                return self._entity(self.lex.proper_nouns[word], "Known acronym")
            if prior in ("", "English"):
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", 0.75,
                    "Acronym (all caps)", "acronym",
                )

        # 5d2. Expressive elongation of a known Darija form (bazzzz -> baz)
        collapsed = collapse_elongation(word)
        if collapsed and collapsed != word:
            if collapsed in self.lex.darija:
                return Decision(
                    "evidence", "Moroccan Arabic", "DARIJA_LEXICON", 0.9,
                    f"Expressive elongation of '{collapsed}'", "elongation",
                )
            if self._attest(collapsed) >= self.min_attest or collapsed in self.corpus_types:
                return Decision(
                    "evidence", "Moroccan Arabic", self._darija_category(collapsed), 0.8,
                    f"Expressive elongation of '{collapsed}' (attested)", "elongation",
                )

        # 5e. Darija conjunctions: "o" / "w" = and, never English letters.
        if word in self.darija_conjunctions:
            return Decision(
                "evidence", "Moroccan Arabic", "DARIJA_LEXICON", 0.8,
                f"Darija conjunction '{word}'", "darija_conjunction",
            )

        # 6. English closed-class (symmetric with Step 7: shared stopwords route
        # to context resolution outside English-matrix comments).
        if word in self.stopwords.get("en", ()):
            if word in self.distinctive_stopwords.get("en", ()) and len(word) >= 2:
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", TIERS["closed_class"],
                    "English closed-class word", "stopwords",
                )
            if prior == "English":
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", TIERS["closed_class"],
                    "English closed-class word", "stopwords",
                )
            shared_langs = {
                _STOPWORD_LANG[code]
                for code in _STOPWORD_LANG
                if word in self.stopwords.get(code, ())
                or (len(word) == 1 and any(strip_accents(sw) == word for sw in self.stopwords.get(code, ())))
            }
            darija_shared = len(word) >= 2 and (
                self._attest(word) >= 20
                or (word in self.lex.darija and self._attest(word) >= self.darija_cognate_min)
            )
            if shared_langs or darija_shared:
                candidates = {"English"} | shared_langs
                if darija_shared:
                    candidates.add("Moroccan Arabic")
                return Decision("cognate", candidates=tuple(sorted(candidates)))
            return Decision(
                "evidence", "English", "ENGLISH_MATRIX", TIERS["closed_class"],
                "English closed-class word", "stopwords",
            )

        # 7. Romance closed-class words.
        # Only *distinctive* function words decide. A word shared by several Romance
        # languages, or one the Darija corpus also attests ("li", "la", "si", "e",
        # "di"), is routed to context resolution instead.
        romance_hits = [code for code in _STOPWORD_LANG if word in self.stopwords.get(code, ())]
        if romance_hits:
            distinctive = [
                code for code in romance_hits
                if word in self.distinctive_stopwords.get(code, ())
            ]
            if len(romance_hits) == 1 and len(distinctive) == 1:
                code = romance_hits[0]
                # "come", "male", "fine": Italian closed-class *and* frequent English.
                if (
                    len(word) >= 4
                    and self._pm(word, "en") >= self.strong
                    and self.lex.is_english_wordlist(word)
                ):
                    return Decision("cognate", candidates=(self._lang_name(code), "English"))
                return Decision(
                    "evidence", _STOPWORD_LANG[code], _LANGUAGE_TO_CATEGORY[_STOPWORD_LANG[code]],
                    TIERS["closed_class"], f"{code.upper()} closed-class word", "stopwords",
                )
            candidates = {_STOPWORD_LANG[code] for code in romance_hits}
            if self._attest(word) >= self.min_attest:
                candidates.add("Moroccan Arabic")
            if prior in candidates:
                candidates.update({prior})
            if len(candidates) == 1:
                only = next(iter(candidates))
                return Decision(
                    "evidence", only, _LANGUAGE_TO_CATEGORY.get(only, "AMBIGUOUS_COGNATE"),
                    0.80, f"Non-distinctive closed-class word ({only})", "stopwords",
                )
            return Decision("cognate", candidates=tuple(sorted(candidates)))

        # 7b. French elision: l'immigration, n'ai, qu'il, j'ai, d'accord.
        # The apostrophe is part of the token, so without this rule every elided
        # French form is OOV. English contractions are handled next and have
        # different prefixes (don't, it's, we're), so the two rules do not collide.
        if self.french_elision_re.match(word) and len(word) > 3:
            return Decision(
                "evidence", "French", "FRENCH", 0.90,
                "French elision (l', d', n', j', qu' ...)", "elision",
            )

        # 7c. English contractions written without the apostrophe ("dont", "ive").
        # Only in an English-dominant comment: French "dont" (433/M) is a real word in
        # the very sentence that supplies it ("la femme dont je parle").
        if (
            word in self.en_contractions
            and prior in ("", "English")
            and self._pm(word, "en") < self.strong
        ):
            return Decision(
                "evidence", "English", "ENGLISH_CLITIC", 0.95,
                f"English contraction stem '{self.en_contractions[word]}'", "clitic",
            )

        # 7c. Single characters that are NOT a closed-class word in any language
        # ("w", "f", "u", "r") are only meaningful inside a Darija/Arabic comment,
        # where "w"/"f" are the prepositions "and"/"in". In an English comment they
        # are noise, and "u"/"r" are chat spellings rather than words.
        # The closed-class steps above already claimed "a", "i", "y", "e", "à".
        if len(word) == 1 and prior not in ("Moroccan Arabic", "Arabic"):
            if word in self.phonograms:
                return Decision(
                    "evidence", "English", "ENGLISH_SLANG", 0.80,
                    f"CMC phonogram '{word}' = {'you' if word == 'u' else 'are'}",
                    "slang",
                )
            return Decision(
                "evidence", "Non-Linguistic", "NON_LINGUISTIC", 0.90,
                "Lone character (chat noise)", "non_linguistic",
            )

        # 8. slang / abbreviations. Demoted: only reached when no lexical evidence
        # claims the token (see step 18f).
        if False:
            meaning = self.lex.slang[word]
            return Decision(
                "evidence", "English", "ENGLISH_SLANG", TIERS["slang"],
                f"CMC slang / abbreviation ({meaning})", "slang",
            )

        # 9. European open-class frequency on one comparable scale
        scores = {lang: self._scores(word)[lang] for lang in ("en", "fr", "es", "it")}
        positive = {lang: value for lang, value in scores.items() if value >= self.weak}
        weak_decision: Optional[Decision] = None
        if positive:
            ranked = sorted(positive.items(), key=lambda item: item[1], reverse=True)
            best_lang, best_score = ranked[0]
            runner = ranked[1][1] if len(ranked) > 1 else 0.0
            # Attested in two or more languages: co-text decides, not frequency.
            ceiling = max(positive.values())
            span = min(self.cognate_span, 4.0) if len(word) <= 3 else self.cognate_span
            contenders = tuple(sorted({
                self._lang_name(lang)
                for lang, value in positive.items()
                if value * span >= ceiling
            }))
            # Weak-vs-weak pairs go to the deferred branch (English inflection,
            # then the prior); co-text needs at least one strong contender.
            if ceiling >= self.strong and len(contenders) >= 2:
                candidates = set(contenders)
                if self._attest(word) >= self.min_attest:
                    candidates.add("Moroccan Arabic")
                if len(candidates) >= 2:
                    return Decision("cognate", candidates=tuple(sorted(candidates)))
            if best_score >= self.strong:
                if best_lang != "en":
                    british = self._uk_spelling_decision(word)
                    if british is not None:
                        return british
                # Strong attestation in two languages is a homograph, whatever the
                # ratio: the reference corpora are not equal in scale, so "which
                # list has more counts" is not linguistic evidence.
                strong_hits = [
                    lang for lang, value in ranked if value >= self.homograph_min
                ]
                prior_code = _LANG_CODE.get(prior, "")
                if (
                    prior_code
                    and scores.get(prior_code, 0.0) >= self.weak
                    and prior_code not in strong_hits
                ):
                    strong_hits.append(prior_code)
                if len(strong_hits) > 1:
                    return Decision(
                        "cognate",
                        candidates=tuple(self._lang_name(lang) for lang in strong_hits),
                    )
                if runner >= best_score * self.cognate_ratio:
                    contenders = tuple(
                        self._lang_name(lang)
                        for lang, value in ranked
                        if value >= best_score * self.cognate_ratio
                    )
                    return Decision("cognate", candidates=contenders)
                # A curated or strongly corpus-attested Darija word that also
                # scores high in a European language ("dar" = house vs Spanish,
                # "dir" = do vs Italian, "ana" = I vs Spanish, "hit" inside
                # Darija) is a cross-lingual homograph resolved by context.
                darija_homograph = (
                    (bool(self._darija_lookup(word)) and self._attest(word) >= self.darija_cognate_min)
                    or self._attest(word) >= 20
                )
                if (
                    darija_homograph
                    and (
                        best_lang != "en"
                        or (prior in ("Moroccan Arabic", "Non-English") and self._attest(word) >= 20)
                    )
                ):
                    return Decision(
                        "cognate",
                        candidates=(self._lang_name(best_lang), "Moroccan Arabic"),
                    )
                # Matrix-language prior: a token whose prior-language score is
                # within a factor of `prior_margin` of the winner is attributed to
                # the language the comment is actually written in. This is what
                # stops Italian winning "regime" (6.2/M) in an English sentence
                # where English also attests it (2.6/M).
                if (
                    prior_code
                    and prior_code in scores
                    and scores[prior_code] >= self.weak
                    and prior_code != best_lang
                    and scores[prior_code] * self.prior_margin >= best_score
                ):
                    name = self._lang_name(prior_code)
                    return Decision(
                        "evidence", name, _LANGUAGE_TO_CATEGORY[name], 0.85,
                        f"Matrix-language prior ({prior}) over {best_score:.2f}/M ({best_lang})",
                        "prior",
                    )
                return Decision(
                    "evidence",
                    self._lang_name(best_lang),
                    _LANGUAGE_TO_CATEGORY[self._lang_name(best_lang)],
                    TIERS["closed_class"],
                    f"Reference frequency {best_score:.2f}/M ({best_lang})",
                    "frequency",
                )
            # Weak evidence in several languages: the comment's own language wins,
            # unless the word is strongly attested in Moroccan Arabic and not an
            # English word-list item (stops weak 0.19/M English "rah" stealing
            # Moroccan Arabic "rah" inside a mixed comment).
            prior_code_weak = _LANG_CODE.get(prior, "")
            strong_darija_over_weak = (
                (word in self.lex.darija or self._attest(word) >= 20)
                and best_score < 1.0
            )
            if (
                prior_code_weak
                and prior_code_weak in scores
                and scores[prior_code_weak] >= self.weak
                and not strong_darija_over_weak
            ):
                name = self._lang_name(prior_code_weak)
                return Decision(
                    "evidence", name, _LANGUAGE_TO_CATEGORY[name], 0.80,
                    f"Matrix-language prior ({prior}) over weak {best_score:.2f}/M ({best_lang})",
                    "prior",
                )

            # weak-only evidence is kept aside: attested Darija outranks it.
            # Inside a non-English comment, ignore ultra-weak (< 1.0/M) English
            # noise (e.g. "ms" 0.03/M, "db" 0.03/M, "hiya" 0.08/M).
            picks = [
                self._lang_name(lang)
                for lang, value in ranked
                if value >= best_score * self.cognate_ratio
            ]
            if (
                len(picks) == 1
                and best_lang == "en"
                and best_score < 1.0
                and prior in ("Non-English", "Moroccan Arabic", "French", "Spanish", "Italian", "Arabic")
            ):
                weak_decision = None
            elif len(picks) > 1:
                weak_decision = Decision("cognate", candidates=tuple(picks))
            else:
                weak_decision = Decision(
                    "evidence",
                    self._lang_name(best_lang),
                    _LANGUAGE_TO_CATEGORY[self._lang_name(best_lang)],
                    TIERS["weak_frequency"],
                    f"Low reference frequency {best_score:.3f}/M ({best_lang})",
                    "frequency",
                )

        # 7d. approved OOV-triage entries (human decisions win over evidence).
        user_entry = word if word in self.lex.supplemental else word.replace("'", "")
        if user_entry in self.lex.supplemental:
            language, category = self.lex.supplemental[user_entry]
            return Decision(
                "evidence", language, category, 0.90,
                "Approved OOV triage entry", "supplemental",
            )

        # 10. Arabizi orthography is checked BEFORE the generic numeric-ratio
        # rule so short 4-char Arabizi forms with two consonant digits ("3y9o",
        # "l3r9") are not misclassified as numeric expressions.
        quantity = _QUANTITY_ENGLISH.match(word)
        if quantity and len(quantity.group(1)) >= 4 and (
            self._pm(quantity.group(1), "en") >= self.strong
        ):
            return Decision(
                "evidence", "English", "ENGLISH_MATRIX", 0.85,
                f"Quantity + English unit '{quantity.group(1)}'", "compound",
            )

        if word not in self.lex.english_wordlist and self._is_arabizi(word):
            return Decision(
                "evidence", "Moroccan Arabic", "DARIJA_ARABIZI", TIERS["arabizi"],
                "Arabizi consonant digit inside token", "arabizi",
            )

        # 10b. numeric expressions (90s, 4k, 9-10, 24/7, 300-400EUR).
        digits = sum(1 for ch in word if ch.isdigit())
        known_darija = (
            word in self.lex.darija
            or word in self.corpus_types
            or self._attest(word) >= self.min_attest
        )
        if digits and digits / max(len(word), 1) >= 0.5 and not known_darija:
            return Decision(
                "evidence", "Non-Linguistic", "NON_LINGUISTIC", 0.95,
                "Numeric expression", "non_linguistic",
            )

        # 11. curated Darija lexicon.
        # Being listed in an English word list does not disqualify a Darija word
        # ("safi", "kora" are both), but such an entry must be corpus-attested
        # before it outranks the English reading.
        in_wordlist = word in self.lex.english_wordlist
        attestation_count = self._attest(word)
        strong_darija = attestation_count >= self.wordlist_darija_min
        if (not in_wordlist) or strong_darija:
            hit = self._darija_lookup(word)
            if hit:
                matched, source, tier = hit
                if matched != word and self._pm(word, "en") >= self.weak:
                    hit = None
                suffix = "" if matched == word else f" via variant '{matched}'"
                category = self._darija_category(matched)
                return Decision(
                    "evidence", "Moroccan Arabic", category, tier,
                    f"Curated Darija lexicon ({source}){suffix}", "darija_lexicon",
                )

            # 12. Darija attestation
            # An English-frequent form is only claimed by presence evidence inside a
            # Darija-dominant comment ("cafe" is a loan, but "cafe" in English text is
            # English/French, not Darija).
            english_frequent = self._pm(word, "en") >= self.weak
            # A strong English word is English in Darija text too: "post", "phone".
            # Occurrence in a Darija sentence is code-mixing, not a Darija word.
            strong_english = in_wordlist and self._pm(word, "en") >= self.strong
            if (
                attestation_count >= self.min_attest
                and not strong_english
            ):
                if english_frequent and prior not in ("", "Moroccan Arabic"):
                    if attestation_count >= 20 and self._pm(word, "en") < 1.0:
                        return Decision("cognate", candidates=("English", "Moroccan Arabic"))
                else:
                    return Decision(
                        "evidence", "Moroccan Arabic", self._darija_category(word),
                        TIERS["attested"],
                        "Listed in the DODa sentence corpus (presence evidence)", "attestation",
                    )

            # 12b. English inflection beats Darija agglutination: "bashing" is
            # bash+ing, not b- + "ashing".
            restored = self._accent_restored(word)
            if restored is not None and self._pm(word, "en") < self.strong:
                return restored
            english_inflection = self._inflection_decision(word)
            if english_inflection is not None:
                return english_inflection

            # 13. agglutinative morphology
            morph = self._morphology_decision(word)
            if morph is not None:
                return morph

        # 13c. corpus types: forms observed in DODa sentences, below morphology.
        if word in self.corpus_types:
            return Decision(
                "evidence", "Moroccan Arabic", "DARIJA_LEXICON", 0.62,
                "Type extracted from DODa Darija sentences", "corpus_type",
            )

        # 14. English clitics and inflections of attested bases, *before* any
        # Romance analysis. The Romance reference lists are lemma-oriented and will
        # happily turn an English plural into an Italian or French word
        # ("territories" -> "territori", "exceptions" -> "exception"), which is how
        # 1.0-ds labelled English tokens as Italian and French.
        clitic = self._clitic_decision(word)
        if clitic is not None:
            return clitic
        inflection = self._inflection_decision(word)
        if inflection is not None:
            return inflection

        # 15. deferred weak European evidence (may be a cognate; context decides)
        if weak_decision is not None:
            if (
                prior == "English"
                and word in self.lex.slang
                and len(word) >= 3
                and not any(ch.isdigit() for ch in word)
                and self._pm(word, "en") < self.weak
            ):
                return Decision(
                    "evidence", "English", "ENGLISH_SLANG", TIERS["slang"],
                    f"CMC slang / abbreviation ({self.lex.slang[word]}) over weak foreign frequency",
                    "slang",
                )
            return weak_decision

        # 16. Romance inflection stripping (gracias -> gracia, ragioni -> ragione)
        romance = self._romance_inflection(word)
        if romance is not None:
            return romance

        # 17. NLTK English word list
        if len(word) >= 4 and self.lex.is_english_wordlist(word):
            return Decision(
                "evidence", "English", "ENGLISH_MATRIX", TIERS["wordlist"],
                "Attested in English word list", "wordlist",
            )

        # 18. accent-restored Romance forms
        restored = self._accent_restored(word)
        if restored is not None:
            return restored

        # 18b. British spellings of an attested American form
        british = self._uk_spelling_decision(word)
        if british is not None:
            return british

        # 18c. hyphenated English compounds ("rent-seeking", "non-Muslim", "self-scam")
        hyphenated = self._hyphen_composite(word)
        if hyphenated is not None:
            return hyphenated

        # 18d. Romance derivational suffix (racismo, -zione, -ité)
        romance_suffix = self._romance_suffix_decision(word, prior)
        if romance_suffix is not None:
            return romance_suffix

        # 18e. Arabic-origin loanwords in English usage (hijab, quran, hadith).
        loan_word = word.replace("'", "")
        loan_base = loan_word[:-1] if loan_word.endswith("s") else ""
        if (
            word in self.lex.arabic_loans
            or loan_word in self.lex.arabic_loans
            or loan_base in self.lex.arabic_loans
        ):
            return Decision(
                "evidence", "English", "ARABIC_LOAN", 0.80,
                "Arabic loanword in English usage", "loanword",
            )

        # 18f. CMC slang / abbreviations as a fallback: no digits, at least three
        # characters, and nothing else has claimed the token.
        if (
            word in self.lex.slang
            and len(word) >= 3
            and not any(ch.isdigit() for ch in word)
            and not self.lex.is_english_wordlist(word)
            and self._pm(word, "en") < self.weak
        ):
            return Decision(
                "evidence", "English", "ENGLISH_SLANG", TIERS["slang"],
                f"CMC slang / abbreviation ({self.lex.slang[word]})", "slang",
            )

        # 19. English typo normalisation, compounds, and derivations only run
        # when the comment is English-dominant or short/unassigned (never inside
        # a non-English comment such as French + Moroccan Arabic).
        if prior in ("", "English"):
            typo = self._typo_decision(word)
            if typo is not None:
                return typo

            # 19b. productive English compounds ("soulmate", "warcrime")
            compound = self._english_compound(word)
            if compound is not None:
                return compound

            # 19c. English derivations of known stems ("Facebookified")
            derivation = self._derivation_decision(word)
            if derivation is not None:
                return derivation

        # 19d. CMC slang / abbreviations as a final fallback.
        if (
            word in self.lex.slang
            and len(word) >= 2
            and not any(ch.isdigit() for ch in word)
            and self._pm(word, "en") < self.weak
        ):
            return Decision(
                "evidence", "English", "ENGLISH_SLANG", TIERS["slang"],
                f"CMC slang / abbreviation ({self.lex.slang[word]})", "slang",
            )

        # 19e. orthographic skeleton (Darija only, after typos).
        if not any(ch.isdigit() for ch in word) and self._pm(word, "en") < self.weak:
            skeleton = self._skeleton(word)
            candidates = self._darija_skeletons.get(skeleton) if len(skeleton) >= 3 else None
            if candidates:
                best = min(candidates, key=lambda entry: abs(len(entry) - len(word)))
                limit = 2 if len(skeleton) == 3 else 3
                if _bounded_edit_distance(word, best, limit) is not None:
                    return Decision(
                        "evidence", "Moroccan Arabic",
                        self._darija_category(best), 0.60,
                        f"Orthographic skeleton match '{best}'", "darija_lexicon",
                    )

        # 20. honest OOV
        return self._unresolved()

    # ------------------------------------------------------------------
    # individual rules
    # ------------------------------------------------------------------
    @staticmethod
    def _lang_name(code: str) -> str:
        return {"en": "English", "fr": "French", "es": "Spanish", "it": "Italian"}.get(code, "English")

    @staticmethod
    def _entity(label: str, how: str) -> Decision:
        return Decision(
            "evidence", "Named Entity", "NAMED_ENTITY", TIERS["named_entity"],
            f"{how} ({label})", "ner",
        )

    @staticmethod
    def _unresolved() -> Decision:
        return Decision(
            "evidence", "Unresolved", "UNRESOLVED_OOV", TIERS["unresolved"],
            "Unresolved out-of-vocabulary (abstained)", "oov",
        )

    def _is_arabizi(self, word: str) -> bool:
        letters = [ch for ch in word if ch.isalpha()]
        if len(letters) < self.arabizi_min_letters:
            return False
        if not any(ch.isdigit() for ch in word):
            return False
        if digit_phoneme_positions(word, self.phoneme_digits, self.excluded_digits):
            return True
        # Trailing/leading phoneme digits are Arabizi when the word is long enough:
        # Moqata3 yes, product names like ps5 / note9 no.
        if "-" in word or "/" in word:
            return False
        digits_in_word = [ch for ch in word if ch.isdigit()]
        letters_only = "".join(letters)
        if self.lex.is_english_wordlist(letters_only) or self._pm(letters_only, "en") >= self.weak:
            return False
        return (
            len(letters) >= 4
            and bool(digits_in_word)
            and all(ch in self.phoneme_digits for ch in digits_in_word)
        )

    def _darija_category(self, word: str, default: str = "DARIJA_LEXICON") -> str:
        """Orthographic label for a Darija token.

        A token that is otherwise known to be Darija but contains a consonant digit
        ("sme7", "tri9") is Arabizi; the currency of the digit as orthography does
        not depend on how the token was recognised.
        """
        if any(ch.isdigit() for ch in word) and any(ch.isalpha() for ch in word):
            if any(ch in self.phoneme_digits for ch in word):
                return "DARIJA_ARABIZI"
        return default

    def _romance_inflection(self, word: str) -> Optional[Decision]:
        """Recognise inflected Spanish/Italian/French forms of an attested lemma."""
        if len(word) < 4:
            return None
        for suffix, replacement in (("ces", "z"), ("es", ""), ("s", ""), ("i", "o"), ("i", "e")):
            if not word.endswith(suffix):
                continue
            stem = word[: -len(suffix)] + replacement
            if len(stem) < 3:
                continue
            for code in ("es", "it", "fr"):
                if self._pm(stem, code) >= self.strong:
                    name = self._lang_name(code)
                    return Decision(
                        "evidence", name, _LANGUAGE_TO_CATEGORY[name], TIERS["wordlist"],
                        f"Inflected {code.upper()} form of '{stem}'", "inflection_romance",
                    )
        return None

    def _morphology_decision(self, word: str) -> Optional[Decision]:
        # An explicit slang entry outranks agglutination: "bruh" is not b- + ruh.
        if word in self.lex.slang:
            return None
        """Decompose a token into attested Darija affixes + attested stem."""
        min_token = int(self.morph.get("min_token_len", 4))
        if len(word) < min_token:
            return None
        if word in self.lex.english_wordlist:
            # precision guard: "trad" is an English word, "t- + rad" is not Darija
            return None

        candidates: List[Tuple[str, str]] = []
        for article in self.morph.get("definite_articles", []):
            if word.startswith(article) and len(word) - len(article) >= int(self.morph.get("min_stem_len", 3)):
                candidates.append((word[len(article):], f"{article}- (definite article)"))
                break
        for preposition in self.morph.get("prepositions", []):
            if word.startswith(preposition) and len(word) > len(preposition) + 2:
                candidates.append((word[len(preposition):], f"{preposition}- (prepositional proclitic)"))
        for comitative in self.morph.get("comitative", []):
            if word.startswith(comitative) and len(word) > len(comitative) + 2:
                candidates.append((word[len(comitative):], f"{comitative}- (comitative proclitic)"))
        for prefix in self.morph.get("aspect_prefixes", []):
            if word.startswith(prefix) and len(word) > len(prefix) + 2:
                candidates.append((word[len(prefix):], f"{prefix}- (aspectual prefix)"))
        for prefix in self.morph.get("person_prefixes", []):
            if word.startswith(prefix) and len(word) > len(prefix) + 2:
                candidates.append((word[len(prefix):], f"{prefix}- (imperfective prefix)"))
        negation = self.morph.get("negation", ["ma", "ch"])
        if len(negation) >= 2 and word.startswith(negation[0]) and word.endswith(negation[1]):
            stem = word[len(negation[0]): -len(negation[1])]
            if len(stem) >= int(self.morph.get("min_stem_len", 3)):
                candidates.append((stem, f"{negation[0]}-...-{negation[1]} (circumfix negation)"))
        for suffix in self.morph.get("plural_suffixes", []):
            if word.endswith(suffix):
                candidates.append((word[: -len(suffix)], f"-{suffix} (plural suffix)"))
        for suffix in self.morph.get("collective_suffixes", []):
            if word.endswith(suffix):
                candidates.append((word[: -len(suffix)], f"-{suffix} (collective suffix)"))
        for suffix in self.morph.get("enclitics", []):
            if word.endswith(suffix):
                candidates.append((word[: -len(suffix)], f"-{suffix} (pronominal enclitic)"))

        # combined article + enclitic (e.g. l-hyat-ka)
        for article in self.morph.get("definite_articles", []):
            for suffix in self.morph.get("enclitics", []):
                if word.startswith(article) and word.endswith(suffix):
                    stem = word[len(article): -len(suffix)]
                    if len(stem) >= int(self.morph.get("min_stem_len", 3)):
                        candidates.append((stem, f"{article}-...-{suffix} (circumfix clitic)"))

        for stem, description in candidates:
            if self._stem_attested(stem):
                return Decision(
                    "evidence", "Moroccan Arabic", "DARIJA_MORPHOLOGY", TIERS["morphology"],
                    f"Inferred Maghrebi morphology ({description} on '{stem}')", "morphology",
                )
            # l-/f-/b- + attested European loanword (e.g. lproblem, lbureau)
            if description.startswith(("l-", "el-", "al-", "f-", "b-")) and len(stem) >= 4:
                scores = self._scores(stem)
                best = max(scores.values(), default=0.0)
                if best >= self.strong:
                    stem_lang = self._lang_name(max(scores, key=scores.get))
                    # The matrix language is Darija: the article is Darija, and the
                    # noun is integrated into the Darija noun phrase. The donor
                    # language is recorded in the rule, not used as the label
                    # (Heath 1989; Bentahila & Davies 1983).
                    return Decision(
                        "evidence", "Moroccan Arabic", "DARIJA_MORPHOLOGY", TIERS["lengthening"],
                        f"Darija article '{word[: len(word) - len(stem)]}-' + {stem_lang} "
                        f"loanword '{stem}'", "morphology_loan",
                    )
        return None

    def _clitic_decision(self, word: str) -> Optional[Decision]:
        """English contractions and clitics written without the apostrophe."""
        if word in self.en_contractions:
            return Decision(
                "evidence", "English", "ENGLISH_CLITIC", 0.95,
                f"English contraction stem '{self.en_contractions[word]}'", "clitic",
            )
        if "'" in word:
            if word.count("'") == 1:
                head, _, tail = word.partition("'")
                if tail in self.clitic_tails and (
                    head in self.stopwords.get("en", ()) or self._pm(head, "en") >= self.weak
                ):
                    return Decision(
                        "evidence", "English", "ENGLISH_CLITIC", 0.95,
                        f"English clitic '{tail}'", "clitic",
                    )
            else:
                # Two or more apostrophes: loandwords such as In'sha'ALLAH.
                stripped = word.replace("'", "")
                hit = self._darija_lookup(stripped)
                if hit is not None:
                    matched, source, tier = hit
                    return Decision(
                        "evidence", "Moroccan Arabic", "DARIJA_LEXICON", tier,
                        f"Apostrophe-stripped Darija form '{matched}' ({source})", "darija_lexicon",
                    )
                if self._attest(stripped) >= self.min_attest:
                    return Decision(
                        "evidence", "Moroccan Arabic", "DARIJA_ATTESTED", TIERS["attested"],
                        f"Apostrophe-stripped attestation '{stripped}'", "attestation",
                    )
        for suffix in _WORDLIST_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 1:
                stem = word[: -len(suffix)]
                if stem in self.stopwords.get("en", ()):
                    return Decision(
                        "evidence", "English", "ENGLISH_CLITIC", 0.90,
                        f"English clitic form of '{stem}'", "clitic",
                    )
                if len(stem) >= 3 and self._pm(stem, "en") >= self.strong:
                    return Decision(
                        "evidence", "English", "ENGLISH_CLITIC", 0.88,
                        f"English inflection of '{stem}'", "clitic",
                    )
        return None

    def _inflection_decision(self, word: str) -> Optional[Decision]:
        """Recognise regular English inflections of an attested base form.

        The reference frequency list has no entry for many inflected forms
        ("behaviours", "normalized"), which is why the pre-1.0 engine dumped them
        into unresolved OOV.
        """
        for suffix, replacement in self.inflections:
            if not word.endswith(suffix):
                continue
            stem = word[: -len(suffix)] + replacement
            if len(stem) < 4:
                continue
            if self.lex.is_english_wordlist(stem) or self._pm(stem, "en") >= self.weak:
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", 0.82,
                    f"English inflection of '{stem}'", "inflection",
                )
        return None

    def _english_compound(self, word: str) -> Optional[Decision]:
        """Split a closed English compound into two attested words.

        Both halves must be in the English word list *and* frequent enough to be
        real words, which keeps Darija strings from being split by accident.
        """
        if len(word) < 6 or self._is_darija(word):
            return None
        for cut in range(2, len(word) - 2):
            left, right = word[:cut], word[cut:]
            if len(right) < 3:
                continue
            left_ok = (
                self.lex.is_english_wordlist(left)
                or left in self.stopwords.get("en", ())
                or self._pm(left, "en") >= self.weak
            )
            right_ok = self.lex.is_english_wordlist(right) or self._pm(right, "en") >= self.weak
            if left_ok and right_ok:
                if self._pm(left, "en") >= self.weak or self._pm(right, "en") >= self.weak:
                    return Decision(
                        "evidence", "English", "ENGLISH_MATRIX", 0.78,
                        f"English compound of '{left}' + '{right}'", "compound",
                    )
        return None

    def _romance_suffix_decision(self, word: str, prior: str = "") -> Optional[Decision]:
        """Romance derivational suffix as a language signal.

        "racismo" is Spanish, but it is one edit from "racism", so the typo rule
        claimed it as English. A productive suffix (-ismo, -ción, -zione, -ité)
        identifies the language without the inflected form being in a reference list.
        """
        if len(word) < 6 or any(ch.isdigit() for ch in word):
            return None
        if self.lex.is_english_wordlist(word) or self._pm(word, "en") >= self.strong:
            return None
        for suffix, languages in self.romance_suffixes:
            if not word.endswith(suffix):
                continue
            prior_code = _LANG_CODE.get(prior, "")
            chosen = prior_code if prior_code in languages else languages[0]
            name = self._lang_name(chosen)
            return Decision(
                "evidence", name, _LANGUAGE_TO_CATEGORY[name], 0.78,
                f"Romance derivational suffix -{suffix}", "romance_suffix",
            )
        return None

    def _uk_spelling_decision(self, word: str) -> Optional[Decision]:
        """British spelling of an attested American form (neighbourhoods, vandalising)."""
        for suffix, replacement in self.uk_to_us:
            if not word.endswith(suffix) or len(word) <= len(suffix) + 2:
                continue
            candidate = word[: -len(suffix)] + replacement
            if self.lex.is_english_wordlist(candidate) or self._pm(candidate, "en") >= self.weak:
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", 0.85,
                    f"British spelling of '{candidate}'", "uk_spelling",
                )
        # Internal "our" (neighbourhoods -> neighborhoods) is not a suffix.
        if "our" in word and len(word) >= 7:
            candidate = word.replace("our", "or")
            if self.lex.is_english_wordlist(candidate) or self._pm(candidate, "en") >= self.weak:
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", 0.85,
                    f"British spelling of '{candidate}'", "uk_spelling",
                )
        return None

    def _hyphen_composite(self, word: str) -> Optional[Decision]:
        """Hyphenated English compounds, prefixes and de-hyphenated forms.

        Tries, in order: the de-hyphenated word ("socioeconomic"), a productive
        prefix + attested stem ("anti-muslim", "non-black"), and all-parts-English
        ("rent-seeking").
        """
        if "-" not in word:
            return None
        parts = [part for part in word.split("-") if part]
        if not parts:
            return None
        joined = "".join(parts)
        if self.lex.is_english_wordlist(joined) or self._pm(joined, "en") >= self.strong:
            return Decision(
                "evidence", "English", "ENGLISH_MATRIX", 0.85,
                f"De-hyphenated English word '{joined}'", "compound",
            )
        if len(parts) >= 2 and parts[0].lower() in self.en_prefixes:
            stem = "".join(parts[1:])
            if len(stem) >= 3 and (
                self.lex.is_english_wordlist(stem) or self._pm(stem, "en") >= self.weak
            ):
                return Decision(
                    "evidence", "English", "ENGLISH_MATRIX", 0.82,
                    f"English prefix '{parts[0]}-' + '{stem}'", "compound",
                )
        english_parts = [
            part for part in parts
            if len(part) >= 3
            and (self.lex.is_english_wordlist(part) or self._pm(part, "en") >= self.weak)
        ]
        if len(english_parts) == len(parts):
            return Decision(
                "evidence", "English", "ENGLISH_MATRIX", 0.82,
                "English hyphenated compound", "compound",
            )
        return None

    def _proper_noun_variant(self, word: str) -> Optional[Decision]:
        """Recognise a misspelt proper noun by bounded edit distance.

        Two guards keep this from eating ordinary words, which the first version did
        ("truth" -> "south", "power" -> "tower", "situation" -> "station"):

        * the token itself must have no dictionary evidence (not an English word, not
          a frequent English word);
        * a gazetteer candidate only counts when it is not itself a common English
          word, DODa's place glosses include common nouns ("south", "station").
        """
        if len(word) < 5 or any(ch.isdigit() for ch in word):
            return None
        if word in self.lex.proper_nouns or word in self.lex.toponyms:
            return None
        # Lexical precedence: an attested Darija token is never a misspelt name.
        if word in self.lex.darija:
            return None
        # Attested Darija vocabulary is never a misspelt name (shokran ~ choara).
        if self._attest(word) >= self.min_attest or word in self.corpus_types:
            return None
        if self.lex.is_english_wordlist(word) or self._pm(word, "en") >= self.weak:
            return None
        if (
            self._uk_spelling_decision(word) is not None
            or self._english_compound(word) is not None
            or self._inflection_decision(word) is not None
            or self._accent_restored(word) is not None
        ):
            return None
        best: Optional[tuple] = None
        limit = 1 if len(word) < 7 else 2
        # Only reviewed names and the gazetteer: the full dataset (thousands of
        # district and country spellings) produced ghadi->ghana, kinga->kenya.
        pool = {
            name: self.lex.proper_nouns[name]
            for name in self.lex.curated_proper_nouns
            if name in self.lex.proper_nouns
        }
        pool.update({name: "GPE" for name in self.lex.toponyms})
        # Place names are trusted at one edit: "tafraout" vs "tafraoute".
        place_pool = set()
        for name in self.lex.place_dump_names:
            if len(name) >= 6 and self._pm(name, "en") < self.weak:
                pool.setdefault(name, "GPE")
                place_pool.add(name)
        forms = [word] + [item for item in self._variants(word) if item != word]
        for form in forms:
            for candidate in pool:
                if len(candidate) < 5 or abs(len(candidate) - len(form)) > limit:
                    continue
                distance = _bounded_edit_distance(form, candidate, limit)
                if distance is None:
                    continue
                rank = (distance, -self._pm(candidate, "en"), len(candidate))
                if best is None or rank < best[0]:
                    best = (rank, candidate)
        if best is not None:
            return Decision(
                "evidence", "Named Entity", "NAMED_ENTITY", TIERS["named_entity"],
                f"Spelling variant of known proper noun '{best[1]}'", "ner",
            )
        for candidate in pool:
            if len(candidate) < 5 or abs(len(candidate) - len(word)) > limit:
                continue
            if candidate[0] != word[0] or word.startswith(candidate):
                continue
            # Place names only through insertion/deletion: same-length substitutions
            # turned "tanmirt" into a place name.
            if candidate in place_pool and abs(len(candidate) - len(word)) != 1:
                continue
            distance = _bounded_edit_distance(word, candidate, limit)
            if distance is None:
                continue
            rank = (distance, -self._pm(candidate, "en"), len(candidate))
            if best is None or rank < best[0]:
                best = (rank, candidate)
        if best is None:
            return None
        return Decision(
            "evidence", "Named Entity", "NAMED_ENTITY", 0.80,
            f"Spelling variant of known proper noun '{best[1]}'", "proper_noun_variant",
        )

    def _accent_restored(self, word: str) -> Optional[Decision]:
        """Match accent-stripped Romance spellings (educacion -> educación)."""
        if len(word) < 5 or any(ch.isdigit() for ch in word):
            return None
        variants = _accent_variants(word)
        for variant in variants:
            for lang in ("es", "it", "fr"):
                if self._pm(variant, lang) >= self.weak:
                    name = self._lang_name(lang)
                    return Decision(
                        "evidence", name, _LANGUAGE_TO_CATEGORY[name], TIERS["accent_restored"],
                        f"Accent-restored {lang.upper()} form '{variant}'", "accent",
                    )
        return None

    def _looks_like_english(self, word: str) -> bool:
        """True when a capitalised unknown token is better explained as a word.

        Used as an entity veto: spaCy tags capitalised OOV tokens as PERSON/ORG, and
        "Litterally" (typo), "protests" (inflection) or "Facebookified" (derivation)
        are words, not entities.
        """
        if len(word) < 5 or any(ch.isdigit() for ch in word):
            return False
        return any(
            checker(word) is not None
            for checker in (
                self._typo_decision,
                self._inflection_decision,
                self._derivation_decision,
                self._english_compound,
            )
        )

    def _derivation_decision(self, word: str) -> Optional[Decision]:
        """English derivations of known stems: Facebookified, tiktokification."""
        for suffix in self.derivations:
            if not word.endswith(suffix):
                continue
            base = word[: -len(suffix)]
            for stem in (base, base + "y", base + "e"):
                if len(stem) < 3:
                    continue
                if (
                    stem in self.lex.proper_nouns
                    or self.lex.is_english_wordlist(stem)
                    or self._pm(stem, "en") >= self.weak
                ):
                    return Decision(
                        "evidence", "English", "ENGLISH_MATRIX", 0.80,
                        f"English derivation of '{stem}' (-{suffix})", "derivation",
                    )
        return None

    def _typo_decision(self, word: str) -> Optional[Decision]:
        length = len(word)
        if length < 5 or any(ch.isdigit() for ch in word):
            return None
        if self._attest(word) or self._is_darija(word):
            return None
        if max(self._pm(word, "fr"), self._pm(word, "es"), self._pm(word, "it")) >= self.weak:
            return None
        candidates = []
        # pyspellchecker's one-edit generator does not insert at every position, so
        # "morroco" never reached "morocco" and "morrocans" never reached
        # "moroccans". Generate the missing single-letter insertions explicitly.
        neighbours = set(self._sp_en.edit_distance_1(word))
        collapsed = re.sub(r"(.)\1+", r"\1", word)
        if collapsed != word and len(collapsed) >= 4:
            neighbours.add(collapsed)
            neighbours.update(self._sp_en.edit_distance_1(collapsed))
        if len(word) <= 12:
            for base in ({word, collapsed} if collapsed != word and len(collapsed) >= 4 else {word}):
                for position in range(len(base) + 1):
                    for letter in "abcdefghijklmnopqrstuvwxyz":
                        neighbours.add(base[:position] + letter + base[position:])
        for candidate in neighbours:
            if candidate[:1] != word[:1] or abs(len(candidate) - len(word)) > 1:
                continue
            if candidate[-1:] != word[-1:] and len(candidate) != len(word):
                continue
            frequency = self._pm(candidate, "en")
            known_name = (
                candidate in self.lex.proper_nouns
                or candidate in self.lex.toponyms
                or self.lex.is_english_wordlist(candidate)
            )
            # Frequency alone is not enough: proper nouns and demonyms sit below
            # 1.0/M ("morocco", "moroccan"), so a word-list or gazetteer hit with
            # attested frequency (>= weak) counts as evidence too.
            if frequency >= max(self.strong, 1.0) or (known_name and frequency >= self.weak):
                candidates.append(candidate)
        if candidates:
            best = max(
                candidates,
                key=lambda candidate: (
                    self._pm(candidate, "en"),
                    candidate in self.lex.toponyms or candidate in self.lex.proper_nouns,
                ),
            )
            return Decision(
                "evidence", "English", "ENGLISH_TYPO", TIERS["typo"],
                f"Typo normalisation for '{best}'", "typo",
            )
        # Two-edit typos ("definetly" -> "definitely") need a distance-2 search,
        # which is quadratic over the 160k-word dictionary and dominated runtime on
        # a 90k-token corpus. They are left as OOV and are visible in the OOV audit
        # table, which is the honest option for a research pipeline.
        return None

    def _has_local_darija_context(self, context: Sequence[str]) -> bool:
        """True when neighbouring tokens in the clause contain Moroccan Arabic."""
        for item in context:
            folded = fold_latin(item)
            if len(folded) < 2:
                continue
            if (
                self._is_arabizi(folded)
                or folded in self.lex.darija
                or folded in self.corpus_types
                or (self._attest(folded) >= self.min_attest and self._pm(folded, "en") < self.strong)
            ):
                return True
        return False

    def _romance_typo_decision(
        self,
        token_text: str,
        word: str,
        context: Sequence[str],
        prior: str = "",
    ) -> Optional[Evidence]:
        """Conservative 1-edit Romance typo normalisation guided by local context."""
        if len(word) < 5 or any(ch.isdigit() for ch in word) or "'" in word:
            return None
        if self._attest(word) or self._is_darija(word):
            return None
        # Only try Romance languages supported by the comment prior or local clause.
        active_langs: List[str] = []
        prior_code = _LANG_CODE.get(prior, "")
        if prior_code in ("fr", "es", "it"):
            active_langs.append(prior_code)
        for code in ("fr", "es", "it"):
            if code in active_langs:
                continue
            if any(
                fold_latin(nb) in self.distinctive_stopwords.get(code, ())
                or (
                    self._pm(fold_latin(nb), code) >= self.strong
                    and self._pm(fold_latin(nb), "en") < self.weak
                    and not self._is_darija(fold_latin(nb))
                )
                for nb in context
            ):
                active_langs.append(code)
        if not active_langs:
            return None

        for code in active_langs:
            sp = self._sp_romance.get(code)
            if sp is None:
                sp = SpellChecker(language=code)
                self._sp_romance[code] = sp
            neighbours = sp.edit_distance_1(word)
            candidates = [
                cand for cand in neighbours
                if cand[:1] == word[:1]
                and abs(len(cand) - len(word)) <= 1
                and self._pm(cand, code) >= 5.0
            ]
            if candidates:
                best = max(candidates, key=lambda c: self._pm(c, code))
                lang_name = self._lang_name(code)
                return Evidence(
                    token=token_text,
                    language=lang_name,
                    category=_LANGUAGE_TO_CATEGORY[lang_name],
                    tier=TIERS["typo"],
                    rule=f"Typo normalisation for '{best}' ({code})",
                    script=script_of(token_text),
                    source="typo",
                )
        return None

    # ------------------------------------------------------------------
    # context resolution
    # ------------------------------------------------------------------
    def _resolve_cognate(
        self,
        token_text: str,
        word: str,
        candidates: Sequence[str],
        context: Sequence[str],
        prior: str = "",
    ) -> Evidence:
        """Resolve an ambiguous cognate with a ±2 token clause context.

        Only *distinctive* evidence counts: a function word shared by several
        candidate languages, or one that is also Darija vocabulary, contributes
        nothing. When the comment has a dominant variety, a near-tie is resolved in
        its favour rather than against it.
        """
        # English inside Darija is code-mixing, not Darija vocabulary: "post" is
        # an English word even though the DODa sentences contain it. The rule is
        # restricted to Darija/mixed documents so a French "national" stays French.
        if "English" in candidates and prior in ("", "Moroccan Arabic"):
            is_core_darija = self._attest(word) >= 20
            is_romance_stop = any(
                word in self.stopwords.get(code, ())
                or (len(word) == 1 and any(strip_accents(sw) == word for sw in self.stopwords.get(code, ())))
                for code in ("fr", "es", "it")
            )
            if (
                not is_core_darija
                and not is_romance_stop
                and self.lex.is_english_wordlist(word)
                and self._pm(word, "en") >= self.strong
                and all(
                    self._pm(word, code) < self._pm(word, "en")
                    for code in ("fr", "es", "it")
                )
            ):
                return Evidence(
                    token_text, "English", "ENGLISH_MATRIX", TIERS["closed_class"],
                    "English word inside Darija/mixed text (code-mixing)",
                    script_of(token_text), "frequency",
                )
        if not context:
            return Evidence(
                token_text, "Ambiguous Cognate", "AMBIGUOUS_COGNATE", TIERS["ambiguous"],
                "Cross-lingual homograph (no context)", script_of(token_text), "cognate",
            )
        scores = {language: 0.0 for language in candidates}
        european = [language for language in candidates if language in _LANG_CODE]
        for item in context:
            folded = fold_latin(item)
            if "Moroccan Arabic" in candidates and self._is_darija(folded):
                scores["Moroccan Arabic"] += 1.0
            stopword_hits = [
                language for language in european
                if folded in self.distinctive_stopwords.get(_LANG_CODE[language], ())
            ]
            if stopword_hits:
                for language in stopword_hits:
                    scores[language] += 3.0
                continue
            core = folded.split("'")[-1] if "'" in folded else folded
            content_hits = [
                language for language in european
                if self._pm(folded, _LANG_CODE[language]) >= self.homograph_min
                or self._pm(core, _LANG_CODE[language]) >= self.homograph_min
            ]
            if content_hits:
                weight = 1.0 / len(content_hits)
                for language in content_hits:
                    scores[language] += weight
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_language, top_score = ranked[0]
        runner = ranked[1][1] if len(ranked) > 1 else 0.0
        # Prior tie-break: a near-tie is resolved *for* the language the comment is
        # written in, rather than being reported as ambiguous. A tie at exactly equal
        # scores is the common case ("respect" in a French sentence), so this returns
        # directly instead of reordering the ranking.
        if (
            prior in scores
            and scores[prior] > 0
            and top_language != prior
            and top_score <= scores[prior] * self.prior_context_margin
        ):
            category = _LANGUAGE_TO_CATEGORY.get(prior, "AMBIGUOUS_COGNATE")
            return Evidence(
                token_text, prior, category, TIERS["context_cognate"],
                f"Matrix-language prior tie-break ({prior}: {scores[prior]:.2f} vs {top_score:.2f})",
                script_of(token_text), "context",
            )
        if top_score > runner and top_score > 0:
            category = _LANGUAGE_TO_CATEGORY.get(top_language, "AMBIGUOUS_COGNATE")
            return Evidence(
                token_text, top_language, category, TIERS["context_cognate"],
                f"Context-resolved cognate ({top_language}: {top_score:.2f} vs {runner:.2f})",
                script_of(token_text), "context",
            )
        return Evidence(
            token_text, "Ambiguous Cognate", "AMBIGUOUS_COGNATE", TIERS["ambiguous"],
            f"Cross-lingual homograph (tied context {top_score:.2f} vs {runner:.2f})",
            script_of(token_text), "cognate",
        )

    # ------------------------------------------------------------------
    # post analysis
    # ------------------------------------------------------------------
    def analyze_post(self, text: str):
        """Analyse one post/comment in two passes.

        Pass 1 classifies without a prior and without entity spans. From it we
        derive the comment's dominant variety. Pass 2 re-classifies with that prior
        (ties go to the matrix language, weak evidence is constrained) and, when the
        comment is English-dominant, with spaCy entity spans.

        Named entities are only trusted in English-dominant documents: an English
        NER model applied to French or Darija invents entities out of capitalised
        words ("marocaine" was labelled ORG in zero9). The toponym gazetteer is
        language-independent and always applies.
        """
        from .metrics import PostMetrics

        tokens = tokenize(
            text, count_emoji=self.count_emoji, count_hashtags=self.count_hashtags
        )
        if not tokens:
            return PostMetrics.empty(text)

        _, spans, _ = self.ner.annotate(text)
        evidences = self._classify_tokens(tokens, text, spans=None, prior="")
        prior = self._document_prior(evidences)
        if not prior:
            confident = [
                item for item in evidences
                if item.category != "AMBIGUOUS_COGNATE"
                and item.tier >= 0.9
                and item.language in LINGUISTIC_LANGUAGES
            ]
            if len(confident) >= 4:
                en_share = sum(1 for item in confident if item.language == "English") / len(confident)
                if en_share < 0.15:
                    prior = "Non-English"
        if prior:
            use_spans = spans if self._english_dominant(evidences) else None
            evidences = self._classify_tokens(tokens, text, spans=use_spans, prior=prior)
        matrix_cfg = str(self.settings.get("metrics.matrix_language", "auto"))
        return PostMetrics.from_evidence(text, evidences, matrix_language=matrix_cfg)

    def _document_prior(self, evidences: Sequence[Evidence]) -> str:
        """Dominant variety of a comment, or "" when there is no clear majority.

        Only *confident* decisions count (tier ≥ 0.9, never ambiguous): the prior
        exists to break ties, so it must not be built from the very tokens whose
        language is in doubt. Two confident tokens are enough, a short comment like
        "c est une question de respect" has exactly two, and they are both French.
        """
        counts: Dict[str, int] = {}
        for item in evidences:
            if item.category == "AMBIGUOUS_COGNATE" or item.tier < 0.9:
                continue
            if item.language in LINGUISTIC_LANGUAGES:
                counts[item.language] = counts.get(item.language, 0) + 1
        total = sum(counts.values())
        if total < 2:
            return ""
        language, count = max(counts.items(), key=lambda pair: pair[1])
        return language if count / total >= self.prior_dominance else ""

    def _english_dominant(self, evidences: Sequence[Evidence]) -> bool:
        linguistic = [item for item in evidences if item.is_linguistic]
        if not linguistic:
            return False
        share = sum(1 for item in linguistic if item.language == "English") / len(linguistic)
        return share >= self.min_english_share


    def _split_article_token(self, word: str, prior: str = "") -> Optional[List[Evidence]]:
        """Split a Darija prefix from its noun (lmondial, fstyle, flpart, fdd-eri).

        Prefixes: l, b, f, d, w, k and the two-letter fl, bl, dl. A doubled letter at
        the boundary is expressive elongation ("fdderi", "fllpart") and is collapsed
        before matching. The whole token must not already be a word.
        """
        if len(word) < 4 or word in self.lex.english_wordlist:
            return None
        if self._pm(word, "en") >= self.weak:
            return None
        if word in self.lex.darija:
            return None
        if max(self._pm(word, lang) for lang in ("fr", "es", "it")) >= self.weak:
            return None
        for prefix in sorted(self.article_letters, key=len, reverse=True):
            if not word.startswith(prefix):
                continue
            rest = word[len(prefix):]
            # collapse a doubled boundary letter: "dderi" -> "deri", "llpart" -> "lpart"
            if len(rest) >= 2 and rest[0] == rest[1]:
                rest = rest[1:]
            if len(rest) < 4:
                continue
            known = (
                rest in self.lex.darija
                or rest in self.corpus_types
                or self._attest(rest) >= self.min_attest
                or max(self._pm(rest, lang) for lang in ("en", "fr", "es", "it")) >= self.strong
                or self._accent_restored(rest) is not None
            )
            if not known:
                # stacked prefix: "fllpart" -> f + l + part
                if len(prefix) == 1:
                    inner = self._split_article_token(rest, prior)
                    if inner:
                        return [
                            Evidence(
                                token=word[: len(prefix)],
                                language="Moroccan Arabic",
                                category="DARIJA_MORPHOLOGY",
                                tier=0.75,
                                rule=f"Darija prefix '{prefix}'",
                                script="Latin",
                                source="morphology_split",
                            )
                        ] + inner
                continue
            darija_rest = rest in self.lex.darija or self._attest(rest) >= self.min_attest
            darija_whole = self._attest(word) >= self.min_attest
            if (
                darija_rest
                and darija_whole
                and max(self._pm(rest, lang) for lang in ("fr", "es", "it")) < self.strong
            ):
                continue
            return [
                Evidence(
                    token=word[: len(prefix)],
                    language="Moroccan Arabic",
                    category="DARIJA_MORPHOLOGY",
                    tier=0.75,
                    rule=f"Darija prefix '{prefix}'",
                    script="Latin",
                    source="morphology_split",
                ),
                self.classify(rest, prior=prior),
            ]
        return None


    def _split_circumfix(self, word: str, prior: str = "") -> Optional[List[Evidence]]:
        """Darija verbal circumfix around a loan verb: i-post-i, y-skip-y."""
        if len(word) < 5:
            return None
        lower = word.lower()
        if (
            self.lex.is_english_wordlist(lower)
            or max(self._pm(lower, lang) for lang in ("en", "fr", "es", "it")) >= self.weak
            or lower in self.lex.slang
        ):
            return None
        prefix = word[0]
        suffix = word[-1]
        if prefix not in ("i", "y", "n") or suffix not in ("i", "y"):
            return None
        stem = word[1:-1]
        if len(stem) < 3:
            return None
        if stem in self.lex.darija or self._attest(stem) >= self.min_attest:
            known = True
        elif self.lex.is_english_wordlist(stem) or self._pm(stem, "en") >= self.weak:
            known = True
        else:
            known = False
        if not known:
            return None
        marker = Evidence(
            token=word[0],
            language="Moroccan Arabic",
            category="DARIJA_MORPHOLOGY",
            tier=0.7,
            rule="Darija verbal prefix",
            script="Latin",
            source="morphology_split",
        )
        closing = Evidence(
            token=word[-1],
            language="Moroccan Arabic",
            category="DARIJA_MORPHOLOGY",
            tier=0.7,
            rule="Darija verbal suffix",
            script="Latin",
            source="morphology_split",
        )
        stem_evidence = self.classify(stem, prior=prior)
        if (
            stem_evidence.category != "ENGLISH_MATRIX"
            and (
                self.lex.is_english_wordlist(stem)
                or self._pm(stem, "en") >= self.weak
                or stem in self.lex.slang
            )
        ):
            stem_evidence = Evidence(
                stem, "English", "ENGLISH_MATRIX", 0.9,
                "English loan verb inside a Darija circumfix", "morphology_split",
            )
        return [marker, stem_evidence, closing]


    def _split_compound(self, word: str, prior: str = "") -> Optional[List[Evidence]]:
        """Split a concatenated compound of two frequent English words: webapp.

        **Off by default** (``tokens.split_compound``). It was on in 1.2-ds and it
        shredded ordinary words into fragments -- ``students`` became
        ``stu``+``dents``, ``muslim`` became ``mus``+``lim``, ``congrats`` became
        ``con``+``grats``, ``langue`` became ``lan``+``gue`` -- because neither the
        dictionary nor the reference frequencies can certify a word boundary for a
        short string. NLTK's word list contains ``gers``, ``gue``, ``lim`` and
        ``mus``, and the frequency table reports ``app`` as 0.0/M, so the only test
        that separates ``web``+``app`` from ``mus``+``lim`` is a word list that
        happens to be right, which it is not. Leaving the token whole is honest:
        an unsplittable compound simply falls into the transparent OOV gap.

        When enabled, the guards are: lowercased comparison, the whole form must be
        unattested, and both halves must be frequent English words.
        """
        if not self.settings.get("tokens.split_compound", False):
            return None
        word = word.lower()
        if len(word) < 6:
            return None
        if word in self.lex.darija or word in self.lex.english_wordlist:
            return None
        if self._pm(word, "en") >= self.weak:
            return None

        def frequent(part: str) -> bool:
            return self._pm(part, "en") >= self.strong or (
                part.endswith("s") and self._pm(part[:-1], "en") >= self.strong
            )

        for cut in range(3, len(word) - 2):
            left, right = word[:cut], word[cut:]
            if not frequent(left) or not frequent(right):
                continue
            return [self.classify(left, prior=prior), self.classify(right, prior=prior)]
        return None

    def _split_hyphen(self, word: str, prior: str = "") -> Optional[List[Evidence]]:
        """Split a hyphenated token into parts (ex-president, USC-MSA)."""
        parts = [part for part in word.split("-") if len(part) >= 2]
        if len(parts) < 2:
            return None
        return [self.classify(part, prior=prior) for part in parts]

    def _classify_tokens(self, tokens, text: str, spans, prior: str = "") -> List[Evidence]:
        evidences: List[Evidence] = []
        skip: set = set()
        for index, token in enumerate(tokens):
            if index in skip:
                continue
            if token.kind != "word":
                evidences.append(self._non_word_evidence(token))
                continue
            label = ""
            if spans:
                span = span_at(spans, token.start, token.end)
                if span is not None:
                    label = span.label
            context: List[str] = []
            for step in (-1, 1):
                collected = 0
                cursor = index
                while collected < 4:
                    other_index = cursor + step
                    if other_index < 0 or other_index >= len(tokens):
                        break
                    first, second = (
                        (tokens[other_index], tokens[cursor])
                        if step < 0
                        else (tokens[cursor], tokens[other_index])
                    )
                    between = text[first.end:second.start]
                    if any(ch in ".!?;:" for ch in between):
                        break
                    if tokens[other_index].kind == "word":
                        if step < 0:
                            context.insert(0, tokens[other_index].text)
                        else:
                            context.append(tokens[other_index].text)
                        collected += 1
                    cursor = other_index
            surface = strip_wrapping_punctuation(token.text)
            if "-" in surface and self._split_hyphen(surface, prior) is not None:
                whole = self.classify(surface, entity_label=label, context=context, prior=prior)
                if whole.category == "UNRESOLVED_OOV":
                    evidences.extend(self._split_hyphen(surface, prior))
                    continue
            if (
                surface.lower() in ("i", "y")
                and (
                    prior in ("Moroccan Arabic", "Arabic")
                    or (surface.lower() == "y" and index + 2 < len(tokens) and tokens[index + 2].text.lower() == "y")
                )
                and index + 2 < len(tokens)
                and tokens[index + 1].kind == "word"
                and tokens[index + 2].kind == "word"
                and tokens[index + 2].text.lower() in ("i", "y")
            ):
                middle = strip_wrapping_punctuation(tokens[index + 1].text).lower()
                if (
                    self.lex.is_english_wordlist(middle)
                    or self._pm(middle, "en") >= self.weak
                    or middle in self.lex.slang
                ):
                    evidences.append(
                        Evidence(
                            token=token.text,
                            language="Moroccan Arabic",
                            category="DARIJA_MORPHOLOGY",
                            tier=0.7,
                            rule="Darija verbal prefix (detached)",
                            script="Latin",
                            source="morphology_split",
                        )
                    )
                    evidences.append(
                        Evidence(
                            token=tokens[index + 1].text,
                            language="English",
                            category="ENGLISH_MATRIX",
                            tier=0.9,
                            rule="English loan verb between Darija markers",
                            script="Latin",
                            source="morphology_split",
                        )
                    )
                    evidences.append(
                        Evidence(
                            token=tokens[index + 2].text,
                            language="Moroccan Arabic",
                            category="DARIJA_MORPHOLOGY",
                            tier=0.7,
                            rule="Darija verbal suffix (detached)",
                            script="Latin",
                            source="morphology_split",
                        )
                    )
                    skip.update({index + 1, index + 2})
                    continue
            if surface.lower() not in self.lex.darija:
                circum = self._split_circumfix(surface, prior)
                if circum is not None:
                    evidences.extend(circum)
                    continue
                comp = self._split_compound(surface, prior)
                if comp is not None:
                    evidences.extend(comp)
                    continue
            split = self._split_article_token(surface, prior)
            if split is not None:
                evidences.extend(split)
                continue
            # Sentence boundaries matter for single letters: a Darija article
            # precedes its noun, so "3am f." cannot be "f + noun".
            trailing = text[token.end:].lstrip()[:1]
            sentence_final = (not trailing) or trailing in ".!?;:…"
            next_word = ""
            gap_break = False
            for other in tokens[index + 1: index + 3]:
                if other.kind == "word":
                    between = text[token.end: other.start]
                    gap_break = any(ch in ".!?;:…" for ch in between)
                    next_word = strip_wrapping_punctuation(other.text).lower()
                    break
            # A lone article letter at the end of a sentence is not an article.
            if (
                len(surface) == 1
                and surface.lower() in self.final_letters
                and (sentence_final or gap_break or not next_word)
            ):
                evidences.append(
                    Evidence(
                        token=token.text,
                        language="Unresolved",
                        category="UNRESOLVED_OOV",
                        tier=TIERS["unresolved"],
                        rule="Lone article letter with no following noun",
                        script="Latin",
                        source="oov",
                    )
                )
                continue
            if (
                surface.lower() in self.article_letters
                and prior == "Moroccan Arabic"
                and next_word
                and not sentence_final
                and not gap_break
                and next_word not in self.lex.darija
                and max(self._pm(next_word, lang) for lang in ("fr", "en", "es", "it"))
                >= self.strong
            ):
                evidences.append(
                    Evidence(
                        token=token.text,
                        language="Moroccan Arabic",
                        category="DARIJA_MORPHOLOGY",
                        tier=0.75,
                        rule=f"Darija article (detached) before '{next_word}'",
                        script="Latin",
                        source="morphology_detached",
                    )
                )
                continue
            evidences.append(
                self.classify(
                    surface,
                    entity_label=label,
                    context=context,
                    prior=prior,
                )
            )
        return evidences

    def _non_word_evidence(self, token: Token) -> Evidence:
        if token.kind == "emoji":
            rule = "Emoji (paralinguistic)"
        elif token.kind == "url":
            rule = "URL"
        elif token.kind == "mention":
            rule = "Platform mention / subreddit handle"
        elif token.kind == "hashtag":
            rule = "Hashtag"
        else:
            rule = "Non-word token"
        return Evidence(
            token.text, "Non-Linguistic", "NON_LINGUISTIC", TIERS["non_linguistic"],
            rule, "Other", "tokenizer",
        )

    # ------------------------------------------------------------------
    def cache_info(self):
        return self._base_cached.cache_info()


def _bounded_edit_distance(left: str, right: str, limit: int) -> Optional[int]:
    """Levenshtein distance, or None when it exceeds ``limit``."""
    if abs(len(left) - len(right)) > limit:
        return None
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        best_in_row = i
        for j, char_right in enumerate(right, 1):
            cost = 0 if char_left == char_right else 1
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            current.append(value)
            best_in_row = min(best_in_row, value)
        if best_in_row > limit:
            return None
        previous = current
    distance = previous[-1]
    return distance if distance <= limit else None


def _accent_variants(word: str, limit: int = 24) -> List[str]:
    """Bounded accent-restoration candidates for Spanish/Italian/French forms."""
    accents = {
        "a": ("á", "à", "â"), "e": ("é", "è", "ê"), "i": ("í", "ì", "î"),
        "o": ("ó", "ò", "ô"), "u": ("ú", "ù", "û"),
    }
    variants: List[str] = []
    seen = set()
    window = list(range(max(0, len(word) - 5), len(word)))
    for index in window:
        ch = word[index]
        if ch not in accents:
            continue
        for accent in accents[ch]:
            candidate = word[:index] + accent + word[index + 1:]
            if candidate not in seen:
                seen.add(candidate)
                variants.append(candidate)
                if len(variants) >= limit:
                    return variants
    for index, ch in enumerate(word):
        if ch == "n":
            candidate = word[:index] + "ñ" + word[index + 1:]
            if candidate not in seen:
                seen.add(candidate)
                variants.append(candidate)
        if ch == "c":
            candidate = word[:index] + "ç" + word[index + 1:]
            if candidate not in seen:
                seen.add(candidate)
                variants.append(candidate)
    return variants[:limit]






