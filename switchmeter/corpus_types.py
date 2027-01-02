"""Extract corpus-type word lists from the DODa sentence corpora.

The types are *observed forms*, not decided vocabulary: they load at a lower tier
than the curated lexicon, and they are filtered so that European code-switched
words cannot enter. The extraction runs inside the notebook after the datasets are
downloaded, so the list is built live instead of being shipped as a data cell.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

WORD = re.compile(r"[a-z][a-z'0-9]{1,24}")
TARGET_NAME = "darija_corpus_types.csv"


def sentence_files(lexicon_dir: Path) -> List[Path]:
    """sentences.csv plus the ongoing sentence files, if downloaded."""
    files = []
    sentences = lexicon_dir / "sentences_sentences.csv"
    if sentences.exists():
        files.append(sentences)
    files.extend(sorted(lexicon_dir.glob("ongoing_*.csv")))
    return files


def _rows(path: Path) -> Iterable[str]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        column = "darija" if "darija" in columns else (columns[0] if columns else "")
        for row in reader:
            value = (row.get(column) or "").strip()
            if value:
                yield value


def extract(paths: Iterable[Path]) -> Dict[str, int]:
    counts: Counter = Counter()
    for path in paths:
        for sentence in _rows(path):
            for token in WORD.findall(sentence.lower()):
                counts[token] += 1
    return dict(counts)


def filtered(counts: Dict[str, int], analyzer) -> Dict[str, int]:
    keep = {}
    for token, count in counts.items():
        if count < 2 or len(token) < 3:
            continue
        if token in analyzer.lex.darija or token in analyzer.lex.proper_nouns:
            continue
        if token in analyzer.lex.slang:
            continue
        if analyzer.lex.is_english_wordlist(token):
            continue
        if max(analyzer._pm(token, lang) for lang in ("en", "fr", "es", "it")) >= analyzer.weak:
            continue
        keep[token] = count
    return keep


def write_types(target: Path, mapping: Dict[str, int]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["token"])
        for token in sorted(mapping):
            writer.writerow([token])


def build(root: Path, analyzer, lexicon_dir: Path | None = None) -> int:
    """Extract, filter and write the corpus-type list. Returns the number of types."""
    if lexicon_dir is None:
        # Notebook layout: <project>/lexicons. Release layout: <release>/../lexicons.
        for candidate in (root / "lexicons" / "doda", root.parent / "lexicons" / "doda"):
            if candidate.exists():
                lexicon_dir = candidate
                break
        else:
            lexicon_dir = root / "lexicons" / "doda"
    paths = sentence_files(lexicon_dir)
    counts = extract(paths)
    keep = filtered(counts, analyzer)
    write_types(root / "data" / TARGET_NAME, keep)
    return len(keep)
