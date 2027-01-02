"""Lexicon and attestation resources.

Everything the classifier knows about words comes from this module. All of it is
external data with a recorded provenance hash; none of it is a per-word list
inside the classifier.

Resources
---------
LanguageFrequencies
    Per-language word frequencies from ``pyspellchecker``, exposed on one
    comparable scale: occurrences per million tokens in that language's reference
    corpus. This is what replaces the pre-1.0 per-language raw-count gates.
LexiconBundle
    * curated Darija lexicons (DODa category files, Gist)
    * Darija attestation corpus built from DODa's 48,839 parallel sentences
    * CMC slang / abbreviation lists (Bodhwani, Ipekdk), sanitised
    * a toponym gazetteer derived from DODa's places category
    * optional NLTK English word list
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from .config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06ff]+(?:['-][a-z0-9\u0600-\u06ff]+)*", re.IGNORECASE)
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")

_CATEGORY_META = {
    "eng": "English gloss",
    "english": "English gloss",
    "darija_ar": "Arabic script",
    "ar": "Arabic script",
    "arabic": "Arabic script",
    "pos": "part of speech",
    "id": "identifier",
    "notes": "notes",
    "example": "example",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class LanguageFrequencies:
    """Per-language word frequencies on a per-million scale."""

    languages: Sequence[str]
    counts: Dict[str, Dict[str, int]]
    totals: Dict[str, int]

    @classmethod
    def load(cls, languages: Sequence[str]) -> "LanguageFrequencies":
        from spellchecker import SpellChecker

        counts: Dict[str, Dict[str, int]] = {}
        totals: Dict[str, int] = {}
        for lang in languages:
            wf = SpellChecker(language=lang).word_frequency
            counts[lang] = dict(wf.dictionary)
            totals[lang] = int(wf.total_words) or 1
        return cls(languages=list(languages), counts=counts, totals=totals)

    def pm(self, word: str, lang: str) -> float:
        count = self.counts.get(lang, {}).get(word, 0)
        if not count:
            return 0.0
        return count / self.totals.get(lang, 1) * 1_000_000.0

    def scores(self, word: str) -> Dict[str, float]:
        return {lang: self.pm(word, lang) for lang in self.languages}

    def total_words(self, lang: str) -> int:
        return self.totals.get(lang, 0)

    def vocab_size(self, lang: str) -> int:
        return len(self.counts.get(lang, {}))


@dataclass
class LexiconBundle:
    """All external word knowledge used by the classifier."""

    settings: Settings
    frequencies: LanguageFrequencies
    darija: Dict[str, str] = field(default_factory=dict)
    darija_attestation: Dict[str, int] = field(default_factory=dict)
    darija_heldout: Dict[str, int] = field(default_factory=dict)
    heldout_examples: List[Tuple[str, str]] = field(default_factory=list)
    arabic_script_attestation: Dict[str, int] = field(default_factory=dict)
    slang: Dict[str, str] = field(default_factory=dict)
    toponyms: Set[str] = field(default_factory=set)
    english_wordlist: Set[str] = field(default_factory=set)
    overrides: Dict[str, List[str]] = field(default_factory=dict)
    proper_nouns: Dict[str, str] = field(default_factory=dict)
    arabic_loans: Set[str] = field(default_factory=set)
    place_dump_names: Set[str] = field(default_factory=set)
    curated_proper_nouns: Set[str] = field(default_factory=set)
    supplemental: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    provenance: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    lexicon_source: str = "unknown"

    # -- lookups ------------------------------------------------------------
    def attestation_count(self, word: str) -> int:
        return int(self.darija_attestation.get(word, 0))

    def is_toponym(self, word: str) -> bool:
        return word.lower().strip() in self.toponyms

    def is_english_wordlist(self, word: str) -> bool:
        return word.lower().strip() in self.english_wordlist


def _read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV with tolerant encoding and malformed-line handling."""
    kwargs.setdefault("on_bad_lines", "skip")
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", **kwargs)


def _read_raw_lines(path: Path) -> List[str]:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding, errors="strict") as handle:
                return handle.read().splitlines()
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read().splitlines()


def _tokenise_cell(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(str(text))]


class LexiconLoader:
    """Builds a :class:`LexiconBundle` from the vendored lexicon directory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bundle = LexiconBundle(
            settings=settings,
            frequencies=LanguageFrequencies.load(settings.get("frequency.languages", ["en", "fr", "es", "it"])),
        )
        self.min_pm_strong = float(settings.get("frequency.min_pm_strong", 2.0))
        self._stopwords: Dict[str, Set[str]] = {}
        self._init_stopwords()

    # -- helpers ------------------------------------------------------------
    def _init_stopwords(self) -> None:
        try:
            from nltk.corpus import stopwords as nltk_stopwords

            for lang, name in (("en", "english"), ("fr", "french"), ("es", "spanish"), ("it", "italian")):
                try:
                    self._stopwords[lang] = set(nltk_stopwords.words(name))
                except LookupError:
                    self._stopwords[lang] = set()
                    self.bundle.warnings.append(f"NLTK stopword list for '{name}' unavailable; using empty set.")
        except Exception as exc:  # pragma: no cover - defensive
            self.bundle.warnings.append(f"NLTK stopwords unavailable: {exc}")

    def _is_stopword(self, word: str) -> bool:
        return any(word in words for words in self._stopwords.values())

    def _is_high_frequency_european(self, word: str) -> bool:
        scores = self.bundle.frequencies.scores(word)
        return any(value >= self.min_pm_strong for value in scores.values())

    def _sanitize(self, word: str, gloss: str = "") -> bool:
        """Return True when a lexicon entry should be kept."""
        word = word.strip().lower()
        if not word:
            return False
        if word in {"nan", "none"}:
            return False
        if gloss and is_untranslated(word, gloss):
            return False
        if len(_tokenise_cell(word)) > 2:
            return False
        if not _ARABIC_RE.search(word) and len(word) < 2:
            return False
        if self._is_stopword(word):
            return False
        if self._is_high_frequency_european(word):
            return False
        return True

    # -- entry point --------------------------------------------------------
    def load(self) -> LexiconBundle:
        lex_dir = self._locate_lexicon_dir()
        if lex_dir is None:
            raise FileNotFoundError(
                "Lexicon directory not found. Expected a 'lexicons/' folder with "
                "manifest.json (see docs/RESOURCES.md)."
            )
        self.bundle.lexicon_source = "vendored"
        self.bundle.provenance["lexicon_dir"] = str(lex_dir)
        # Each loader is isolated: a malformed third-party file must degrade to a
        # recorded warning, not abort the whole run.
        # Order matters: the review artefacts (overrides, proper nouns) are loaded
        # *before* the curated tables so the drop list can act while those tables are
        # being ingested; attestation precedes curation because the curated loader
        # uses it to vet untranslated tables.
        self._safely(self._load_overrides)
        self._safely(self._load_proper_nouns)
        self._safely(self._load_attestation, lex_dir)
        self._safely(self._load_curated, lex_dir)
        self._safely(self._load_slang, lex_dir)
        self._safely(self._load_toponyms, lex_dir)
        self._safely(self._load_english_wordlist)
        self._safely(self._load_user_lexicon)
        self._safely(self._load_supplemental)
        self._finalise_provenance(lex_dir)
        return self.bundle

    def _safely(self, loader, *args) -> None:
        try:
            loader(*args)
        except Exception as exc:
            self.bundle.warnings.append(f"{loader.__name__} failed: {exc}")

    def _locate_lexicon_dir(self) -> Optional[Path]:
        configured = self.settings.path("paths.lexicons")
        candidates = [configured]
        for parent in [self.settings.root, *self.settings.root.parents]:
            candidates.append(parent / "lexicons")
        for candidate in candidates:
            try:
                if candidate.exists() and (candidate / "manifest.json").exists():
                    return candidate.resolve()
            except OSError:
                continue
        return None

    # -- curated Darija lexicons -------------------------------------------
    def _load_curated(self, lex_dir: Path) -> None:
        doda_dir = lex_dir / "doda"
        if doda_dir.exists():
            for path in sorted(doda_dir.glob("*.csv")):
                if path.name.startswith(("sentences", "ongoing_")):
                    continue
                self._load_doda_category(path)

        gist = lex_dir / "morocco_darija_gist.csv"
        if gist.exists():
            frame = _read_csv_any(gist)
            for row in frame.itertuples(index=False):
                values = [str(v) for v in row]
                gloss = values[-1] if values else "darija"
                for value in values[:2]:  # Latin + Latin/Digit columns
                    for raw in _TOKEN_RE.findall(str(value)):
                        word = raw.lower()
                        if raw[:1].isupper() and self.bundle.darija_attestation.get(word, 0) < 2:
                            continue
                        self._add_darija(word, f"Gist ({gloss[:40]})", gloss)

    def _load_doda_category(self, path: Path) -> None:
        frame = _read_csv_any(path)
        if frame.empty:
            return
        category = path.stem
        for prefix in ("syntactic categories_", "semantic categories_", "x-tra_"):
            category = category.replace(prefix, "")
        is_extra = "x-tra" in path.stem
        source = f"DODa ({category}, extra)" if is_extra else f"DODa ({category})"
        gloss_column = next(
            (col for col in frame.columns if str(col).lower() in ("eng", "english")), None
        )
        darija_columns = [
            col
            for col in frame.columns
            if str(col).lower() not in _CATEGORY_META
        ]
        for row in frame.itertuples(index=False):
            record = dict(zip(frame.columns, row))
            has_gloss = gloss_column is not None and not pd.isna(record.get(gloss_column))
            gloss = str(record.get(gloss_column, "")).strip() if has_gloss else ""
            for column in darija_columns:
                value = record.get(column)
                if value is None or (isinstance(value, float) and pd.isna(value)):
                    continue
                for raw in _TOKEN_RE.findall(str(value)):
                    word = raw.lower()
                    # Capitalised entries in a lower-case lexicon table are brand
                    # names or proper nouns ("YouTube", "Reddit"), not Darija
                    # vocabulary, unless the corpus genuinely attests them.
                    if raw[:1].isupper() and self.bundle.darija_attestation.get(word, 0) < 2:
                        continue
                    if has_gloss:
                        self._add_darija(word, f"{source}: {gloss[:40]}", gloss)
                    elif self._keep_untranslated_table_entry(word):
                        self._add_darija(word, f"{source} (attested)")

    def _keep_untranslated_table_entry(self, word: str) -> bool:
        """Vet entries from tables that have no translation column.

        DODa's conjugation and "shorts" tables have no English gloss, so a stray
        brand name ("YouTube", "Reddit") cannot be detected by comparing the entry
        with its translation. Such entries are kept only when the Darija corpus
        attests them, when they contain an Arabizi digit, or when they are written
        in Arabic script.
        """
        if word in self.bundle.darija_attestation:
            return True
        if _ARABIC_RE.search(word):
            return True
        return any(ch.isdigit() for ch in word) and any(ch.isalpha() for ch in word)

    def _add_darija(self, word: str, source: str, gloss: str = "") -> None:
        word = word.strip().lower()
        if not self._sanitize(word, gloss):
            return
        if word in self.bundle.overrides.get("drop", []):
            return
        self.bundle.darija.setdefault(word, source)

    # -- attestation corpus -------------------------------------------------
    def _load_attestation(self, lex_dir: Path) -> None:
        # The raw sentence corpus is preferred when present: it also supplies the
        # held-out split used by the label-free external check. The precomputed counts
        # are a fallback for environments without the 4.7 MB corpus (the single-file
        # Colab notebook); in that mode the external check is reported as unavailable.
        relative = self.settings.get("darija.sentences_file", "doda/sentences_sentences.csv")
        path = lex_dir / str(relative)
        cache = self.settings.root / "data" / "attestation_counts.csv"
        if not path.exists() and cache.exists():
            counts: Dict[str, int] = {}
            frame = _read_csv_any(cache, dtype={"word": str, "count": int})
            for word, count in zip(frame["word"], frame["count"]):
                counts[str(word).lower()] = int(count)
            self.bundle.darija_attestation = counts
            self.bundle.provenance["attestation"] = {
                "file": str(cache),
                "sha256": sha256_file(cache),
                "source": "precomputed_counts",
                "types": len(counts),
                "tokens": sum(counts.values()),
            }
            return
        if not path.exists():
            self.bundle.warnings.append(
                f"Darija attestation corpus not found ({path}) and no precomputed cache; "
                "Darija recall will be lower."
            )
            return
        salt = str(self.settings.get("darija.heldout_salt", "switchmeter-ma"))
        heldout_fraction = float(self.settings.get("darija.heldout_fraction", 0.1))
        train: Dict[str, int] = {}
        heldout: Dict[str, int] = {}
        arabic: Dict[str, int] = {}
        rows = 0
        with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                text = (row.get("darija") or "").strip()
                if not text:
                    continue
                rows += 1
                is_heldout = self._is_heldout(rows, salt, heldout_fraction)
                bucket = heldout if is_heldout else train
                for token in _tokenise_cell(text):
                    bucket[token] = bucket.get(token, 0) + 1
                if is_heldout and len(self.bundle.heldout_examples) < 3000:
                    self.bundle.heldout_examples.append((text, (row.get("eng") or "").strip()))
                for token in re.findall(r"[\u0621-\u064a]+", (row.get("darija_ar") or "")):
                    arabic[token] = arabic.get(token, 0) + 1
        self.bundle.darija_attestation = train
        self.bundle.darija_heldout = heldout
        self.bundle.arabic_script_attestation = arabic
        self.bundle.provenance["attestation"] = {
            "file": str(path),
            "sha256": sha256_file(path),
            "sentences": rows,
            "train_tokens": sum(train.values()),
            "train_types": len(train),
            "heldout_tokens": sum(heldout.values()),
            "heldout_types": len(heldout),
        }

    @staticmethod
    def _is_heldout(index: int, salt: str, fraction: float) -> bool:
        if fraction <= 0:
            return False
        digest = hashlib.sha256(f"{salt}:{index}".encode("utf-8")).digest()
        value = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        return value < fraction

    # -- slang / abbreviations ---------------------------------------------
    def _load_slang(self, lex_dir: Path) -> None:
        bodhwani = lex_dir / "slangs_bodhwani.csv"
        if bodhwani.exists():
            frame = _read_csv_any(bodhwani)
            if {"Abbr", "Fullform"}.issubset(frame.columns):
                for abbr, full in zip(frame["Abbr"], frame["Fullform"]):
                    self._add_slang(str(abbr), str(full), "Bodhwani")

        ipekdk = lex_dir / "abbreviations_ipekdk.csv"
        if ipekdk.exists():
            # This file is a single ';'-separated column with stray double quotes,
            # which breaks CSV quoting rules. Read it as raw lines instead.
            for line in _read_raw_lines(ipekdk)[1:]:
                parts = line.split(";", 2)
                if len(parts) < 3:
                    continue
                self._add_slang(parts[1], parts[2], "Ipekdk")

        self.bundle.provenance["slang_entries"] = len(self.bundle.slang)

    def _add_slang(self, abbr: str, full: str, source: str) -> None:
        key = abbr.strip().lower()
        value = full.strip()
        if not key or not value or key in {"nan", "slag", "meaning"}:
            return
        if len(key) < 2 and not _ARABIC_RE.search(key):
            return  # single letters ("w", "f") must stay available for Darija
        if self._is_stopword(key) or self._is_high_frequency_european(key):
            return
        self.bundle.slang.setdefault(key, f"{source}: {value[:60]}")

    # -- toponyms -----------------------------------------------------------
    def _load_toponyms(self, lex_dir: Path) -> None:
        relative = self.settings.get("toponyms.places_file", "doda/semantic categories_places.csv")
        path = lex_dir / str(relative)
        if not path.exists():
            self.bundle.warnings.append(f"Toponym gazetteer source not found: {path}")
            return
        stoplist = {str(x).lower() for x in self.settings.get("toponyms.gloss_stoplist", [])}
        frame = _read_csv_any(path)
        gloss_column = next(
            (col for col in frame.columns if str(col).lower() in ("eng", "english")), None
        )
        if gloss_column is None:
            return
        for value in frame[gloss_column].dropna().astype(str):
            name = value.strip()
            if not name or name.lower() in stoplist:
                continue
            if len(name.split()) > 3:
                continue
            if not re.fullmatch(r"[A-Za-z\u00c0-\u024f ]+", name):
                continue
            self.bundle.toponyms.add(name.lower())
            self.bundle.toponyms.add(re.sub(r"[^\w ]", "", name).lower())
        self.bundle.provenance["toponyms"] = len(self.bundle.toponyms)

    # -- English word list --------------------------------------------------
    def _load_english_wordlist(self) -> None:
        try:
            from nltk.corpus import words as nltk_words

            wordlist = {str(word).lower() for word in nltk_words.words() if len(str(word)) >= 3}
            self.bundle.english_wordlist = wordlist
            self.bundle.provenance["english_wordlist"] = len(wordlist)
        except Exception as exc:
            self.bundle.warnings.append(
                f"NLTK 'words' corpus unavailable ({exc}); English open-class coverage reduced. "
                "Run: python -c \"import nltk; nltk.download('words')\""
            )

    # -- review artefacts ---------------------------------------------------
    def _load_overrides(self) -> None:
        path = self.settings.root / "data" / "lexicon_overrides.yaml"
        if not path.exists():
            self.bundle.overrides = {"drop": [], "notes": []}
            return
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        self.bundle.overrides = data
        for word in data.get("drop", []) or []:
            self.bundle.darija.pop(str(word).lower(), None)
            self.bundle.slang.pop(str(word).lower(), None)
        self.bundle.provenance["overrides_file"] = str(path)


    def _load_proper_nouns(self) -> None:
        """Reviewed proper nouns (platforms, acronyms, place aliases).

        They are lexical facts, not language evidence: a listed word is classified as
        a named entity before frequency, attestation or the gazetteer can speak.
        """
        path = self.settings.root / "data" / "proper_nouns.yaml"
        if path.exists():
            import yaml

            with open(path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            mapping = data.get("proper_nouns") or {}
            self.bundle.provenance["user_vocabulary"] = True
        else:
            # External mode: no user vocabulary. Dataset-derived names still load,
            # so this is recorded as provenance rather than surfaced as a warning.
            self.bundle.provenance["user_vocabulary"] = False
            mapping = {}
        for word, label in mapping.items():
            token = str(word).lower()
            self.bundle.proper_nouns[token] = str(label).upper()
            self.bundle.curated_proper_nouns.add(token)
        # Reviewed reference lists (data/reference/*.csv): proposals from the miner,
        # approved by a human. Same status as the YAML: lexical facts, not language
        # evidence, so they are applied before frequency and attestation.
        reference_dir = self.settings.root / "data" / "reference"
        approved = 0
        if reference_dir.exists():
            for path in sorted(reference_dir.glob("*.csv")):
                try:
                    frame = _read_csv_any(path, dtype=str).fillna("")
                except Exception as exc:
                    self.bundle.warnings.append(f"reference list {path.name} unreadable: {exc}")
                    continue
                if "token" not in frame.columns:
                    continue
                for row in frame.itertuples(index=False):
                    record = dict(zip(frame.columns, row))
                    if str(record.get("approved", "")).strip().lower() not in {"yes", "y", "true", "1"}:
                        continue
                    token = str(record.get("token", "")).strip().lower()
                    label = str(record.get("label", "PROPER")).strip().upper() or "PROPER"
                    if token and token not in self.bundle.proper_nouns:
                        self.bundle.proper_nouns[token] = label
                        approved += 1
        self.bundle.provenance["reference_approved"] = approved

        loans_path = self.settings.root / "data" / "arabic_loans.txt"
        if loans_path.exists():
            for line in loans_path.read_text(encoding="utf-8").splitlines():
                entry = line.strip()
                if entry and not entry.startswith("#"):
                    self.bundle.arabic_loans.add(entry.lower())
        self.bundle.provenance["arabic_loans"] = len(self.bundle.arabic_loans)

        # Dataset-derived proper nouns (Moroccan places, world countries). These
        # are only applied to capitalised tokens, because several country names are
        # ordinary English words ("turkey", "chad", "jordan").
        try:
            from .reference_data import load_reference_lists

            reference = load_reference_lists(self.settings.root)
        except Exception as exc:
            reference = {}
            self.bundle.warnings.append(f"reference lists unavailable: {exc}")
        added = 0
        for token, label in reference.items():
            if token not in self.bundle.proper_nouns:
                self.bundle.proper_nouns[token] = label
                added += 1
        # The place dump is trusted for exact matches only: its district rows
        # contain junk ("gteter") that fuzzy matching must never see.
        for path in sorted((self.settings.root / "data" / "reference").glob("cities.csv")):
            try:
                with open(path, encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        if str(row.get("source", "")).startswith("madina"):
                            self.bundle.place_dump_names.add(str(row["token"]).lower())
            except Exception:
                pass
        self.bundle.provenance["reference_entries"] = added
        self.bundle.provenance["proper_nouns"] = len(self.bundle.proper_nouns)
        self.bundle.provenance["proper_nouns_file"] = str(path)


    def _load_user_lexicon(self) -> None:
        """Optional user vocabulary: token,language,category,approved.

        Rows with category DROP remove third-party entries; every other row is a
        human decision that outranks the automatic tiers. Absent file = datasets only.
        """
        path = self.settings.root / "data" / "user_lexicon.csv"
        if not path.exists():
            return
        frame = _read_csv_any(path, dtype=str).fillna("")
        kept = 0
        for row in frame.itertuples(index=False):
            record = dict(zip(frame.columns, row))
            if str(record.get("approved", "yes")).strip().lower() not in {"yes", "y", "true", "1"}:
                continue
            token = str(record.get("token", "")).strip().lower()
            category = str(record.get("category") or record.get("proposed_category") or "").strip().upper()
            language = str(record.get("language") or record.get("proposed_language") or "").strip()
            if not token:
                continue
            if category == "DROP":
                self.bundle.overrides.setdefault("drop", []).append(token)
                continue
            if not language:
                continue
            if language.lower() == "moroccan darija":
                language = "Moroccan Arabic"
            self.bundle.supplemental[token] = (language, category or "REVIEWED_LEXICON")
            if language == "Moroccan Arabic":
                self.bundle.darija.setdefault(token, "user vocabulary")
            kept += 1
        self.bundle.provenance["user_lexicon"] = {
            "file": str(path),
            "sha256": sha256_file(path),
            "entries": kept,
            "drops": len(self.bundle.overrides.get("drop", [])),
        }

    def _load_supplemental(self) -> None:
        """Load human-approved lexicon additions produced by ``oov-triage``."""
        path = self.settings.root / "data" / "supplemental_lexicon.csv"
        if not path.exists():
            return
        approved = 0
        frame = _read_csv_any(path, dtype=str).fillna("")
        for row in frame.itertuples(index=False):
            record = dict(zip(frame.columns, row))
            if str(record.get("approved", "")).strip().lower() not in {"yes", "y", "true", "1"}:
                continue
            word = str(record.get("token", "")).strip().lower()
            language = str(record.get("language", "")).strip()
            category = str(record.get("category", "")).strip()
            if not word or not language:
                continue
            if language.lower() == "moroccan darija":
                language = "Moroccan Arabic"
            self.bundle.supplemental[word] = (language, category or "REVIEWED_LEXICON")
            if language.lower().startswith("moroccan"):
                self.bundle.darija.setdefault(word, "reviewed supplement")
            approved += 1
        self.bundle.provenance["supplemental_approved"] = approved

    def _finalise_provenance(self, lex_dir: Path) -> None:
        hashes: Dict[str, str] = {}
        manifest = lex_dir / "manifest.json"
        if manifest.exists():
            hashes[str(manifest.relative_to(lex_dir))] = sha256_file(manifest)
        for name in (
            "slangs_bodhwani.csv",
            "abbreviations_ipekdk.csv",
            "morocco_darija_gist.csv",
            "doda/semantic categories_places.csv",
        ):
            candidate = lex_dir / name
            if candidate.exists():
                hashes[name] = sha256_file(candidate)
        self.bundle.provenance["hashes"] = hashes
        self.bundle.provenance["counts"] = {
            "darija_curated": len(self.bundle.darija),
            "darija_attested_types": len(self.bundle.darija_attestation),
            "slang": len(self.bundle.slang),
            "toponyms": len(self.bundle.toponyms),
        }
        self.bundle.provenance["frequency_vocab"] = {
            lang: self.bundle.frequencies.vocab_size(lang) for lang in self.bundle.frequencies.languages
        }


def is_untranslated(word: str, gloss: str) -> bool:
    """True when a lexicon entry was never translated (e.g. instagram -> Instagram)."""
    return word.strip().lower() == str(gloss).strip().lower()


def load_lexicons(settings: Optional[Settings] = None) -> LexiconBundle:
    settings = settings or Settings()
    return LexiconLoader(settings).load()


