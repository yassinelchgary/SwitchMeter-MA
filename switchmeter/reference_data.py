"""Download and parse public reference datasets into proper-noun lists.

Two datasets, both citable and machine-readable:

* ``Ysn4Irix/madina``, Moroccan cities and districts (MySQL dump, UTF-8).
* ``stefangabos/world_countries``, country names in 40 languages (CSV).

The parsed output is cached under ``data/reference/`` next to the corpus, so the
engine only downloads once. Parsing is separated from fetching (``parse_*``) so it
can be unit-tested without network access.

Design rule: these are *proper nouns*, i.e. lexical facts, applied before frequency
and attestation. The hand-written ``data/proper_nouns.yaml`` keeps precedence: it is
small, reviewed, and covers the cases where a dataset entry would be wrong.
"""

from __future__ import annotations

import csv
import io
import re
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

MADINA_URL = "https://raw.githubusercontent.com/Ysn4Irix/madina/main/sql/madina.sql"
COUNTRIES_URL = (
    "https://raw.githubusercontent.com/stefangabos/world_countries/"
    "master/data/countries/_combined/countries.csv"
)

_LATIN_NAME = re.compile(r"^[A-Za-z][A-Za-z '\-\.]{2,}$")
_SQL_STRING = re.compile(r"'([^']{3,60})'")
_NON_NAMES = {"utf8mb4", "innodb", "no_auto_value_on_zero"}


def _clean(candidate: str) -> str:
    return " ".join(candidate.replace("\\.", ".").split()).strip().lower()


def parse_madina(sql_text: str) -> Dict[str, str]:
    """Extract place names from the madina MySQL dump."""
    names: Dict[str, str] = {}
    # Only the `cities` inserts: the `districts` dump contains junk strings
    # ("gteter") that the fuzzy matcher then used to claim ordinary words.
    blocks = re.findall(
        r"INSERT INTO `?(?:cities|districts)`?[^;]*;", sql_text, re.IGNORECASE | re.S
    )
    for raw in _SQL_STRING.findall("\n".join(blocks)):
        candidate = raw.strip()
        if "_" in candidate or candidate.lower() in _NON_NAMES:
            continue
        if not _LATIN_NAME.match(candidate):
            continue
        names[_clean(candidate)] = "GPE"
    return names


def parse_countries(csv_text: str) -> Dict[str, str]:
    """Extract country names in every Latin-script language from the CSV."""
    names: Dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(csv_text)):
        for column, value in row.items():
            if column in {"id", "alpha2", "alpha3"} or not value:
                continue
            candidate = value.strip()
            if _LATIN_NAME.match(candidate):
                names[_clean(candidate)] = "GPE"
    return names


def _fetch(url: str, timeout: int = 60) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def ensure_reference_lists(root: Path, logger=print) -> Tuple[int, int]:
    """Download + parse both datasets into data/reference/, once."""
    target_dir = root / "data" / "reference"
    target_dir.mkdir(parents=True, exist_ok=True)
    cities_path = target_dir / "cities.csv"
    countries_path = target_dir / "countries.csv"

    def write(path: Path, mapping: Dict[str, str], source: str) -> None:
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["token", "label", "source"])
            for token in sorted(mapping):
                writer.writerow([token, mapping[token], source])

    cities = 0
    if not cities_path.exists():
        try:
            write(cities_path, parse_madina(_fetch(MADINA_URL)), "madina")
            cities = sum(1 for _ in open(cities_path, encoding="utf-8-sig")) - 1
        except Exception as exc:  # pragma: no cover - network
            logger(f"reference: madina download failed ({exc}); using the curated list only")

    countries = 0
    if not countries_path.exists():
        try:
            write(countries_path, parse_countries(_fetch(COUNTRIES_URL)), "world_countries")
            countries = sum(1 for _ in open(countries_path, encoding="utf-8-sig")) - 1
        except Exception as exc:  # pragma: no cover - network
            logger(f"reference: countries download failed ({exc}); using the curated list only")

    return cities, countries


def load_reference_lists(root: Path) -> Dict[str, str]:
    """Read cached reference CSVs into a token -> label map."""
    mapping: Dict[str, str] = {}
    directory = root / "data" / "reference"
    if not directory.exists():
        return mapping
    for path in sorted(directory.glob("*.csv")):
        if path.name == "proper_nouns_candidates.csv":
            continue  # approval queue, handled by the lexicon loader
        try:
            with open(path, encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    token = _clean(str(row.get("token", "")))
                    label = str(row.get("label", "GPE")).strip().upper() or "GPE"
                    if token:
                        mapping.setdefault(token, label)
        except Exception:
            continue
    return mapping
