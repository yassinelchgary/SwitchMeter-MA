"""spaCy NER wrapper with explicit model provenance.

Two deliberate changes from the pre-1.0 code:

1.  **No silent downgrade.** The model actually loaded is recorded and written to
    ``provenance.json``. Set ``ner.strict_model: true`` to turn a missing primary
    model into an error instead of a fallback.
2.  **Spans, not strings.** Entities are indexed by character offset, so a token
    only inherits an entity label when it is *inside* that entity span. The old
    implementation keyed entities by surface string, which propagated a label to
    every later occurrence of the same string in the document.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Settings


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    label: str
    text: str


class NerEngine:
    """Thin, optional wrapper around a spaCy pipeline."""

    def __init__(self, settings: Settings, nlp=None) -> None:
        self.settings = settings
        self.model_name: str = "none"
        self.requested_model: str = "none"
        self.available: bool = False
        self.warnings: List[str] = []
        self.doc = None
        self.nlp = nlp if nlp is not None else self._load(settings)

    def _load(self, settings: Settings):
        try:
            import spacy
        except Exception as exc:  # pragma: no cover - dependency missing
            self.warnings.append(f"spaCy unavailable, NER disabled: {exc}")
            return None

        primary = str(settings.get("ner.model", "en_core_web_lg"))
        fallback = str(settings.get("ner.fallback_model", "en_core_web_sm"))
        strict = bool(settings.get("ner.strict_model", True))
        self.requested_model = primary
        try:
            nlp = spacy.load(primary, disable=["parser", "tagger", "lemmatizer", "attribute_ruler"])
            self.model_name = primary
        except Exception:
            if strict:
                raise RuntimeError(
                    f"Configured NER model '{primary}' is not installed, and ner.strict_model "
                    "is true, so the run is stopped instead of silently using "
                    f"'{fallback}' (the two models disagree on real tokens, which makes "
                    "published numbers unreproducible).\n"
                    f"Fix with:  python -m spacy download {primary}\n"
                    "or set `ner.strict_model: false` in config/default.yaml for a local "
                    "smoke test (provenance will record the downgrade)."
                ) from None
            try:
                nlp = spacy.load(
                    fallback, disable=["parser", "tagger", "lemmatizer", "attribute_ruler"]
                )
                self.model_name = fallback
                self.warnings.append(
                    f"Primary NER model '{primary}' unavailable; using '{fallback}'. "
                    "Recorded in provenance.json."
                )
            except Exception as exc:
                self.warnings.append(f"No spaCy English model available, NER disabled: {exc}")
                return None

        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer", first=True)
        self.available = True
        return nlp

    # -- annotation ---------------------------------------------------------
    def annotate(self, text: str) -> Tuple[object, List[EntitySpan], List[Tuple[int, int]]]:
        """Return ``(doc, entity_spans, sentence_spans)`` for ``text``."""
        if not self.available or self.nlp is None:
            return None, [], []
        try:
            doc = self.nlp(text)
        except Exception as exc:  # pragma: no cover - runtime guard
            self.warnings.append(f"spaCy failed on a document, NER skipped: {exc}")
            return None, [], []

        valid = set(self.settings.get("ner.valid_labels", []))
        max_tokens = int(self.settings.get("ner.max_entity_tokens", 4))
        spans: List[EntitySpan] = []
        for ent in doc.ents:
            if ent.label_ not in valid:
                continue
            if len(ent.text.split()) > max_tokens:
                continue
            spans.append(EntitySpan(ent.start_char, ent.end_char, ent.label_, ent.text))

        sentences: List[Tuple[int, int]] = [(sent.start_char, sent.end_char) for sent in doc.sents]
        self.doc = doc
        return doc, spans, sentences


def span_at(spans: Sequence[EntitySpan], start: int, end: int) -> Optional[EntitySpan]:
    for span in spans:
        if span.start <= start < span.end:
            return span
    return None


def is_sentence_initial(sentences: Sequence[Tuple[int, int]], start: int, end: int, text: str) -> bool:
    """True when the token is the first non-space token of its sentence."""
    if not sentences:
        return False
    for sent_start, sent_end in sentences:
        if sent_start <= start < sent_end:
            prefix = text[sent_start:start]
            return not prefix.strip()
    return False
