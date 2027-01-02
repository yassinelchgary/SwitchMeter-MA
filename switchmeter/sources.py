"""Canonical dataset sources and local file mapping.

Upstream layout and local layout differ:

    upstream  semantic categories/places.csv        sentences/sentences.csv
    local     doda/semantic categories_places.csv   doda/sentences_sentences.csv

The lexicon loader expects the flat names (they are what the released archive and
the manifest use), so every download is flattened with `local_path`. Keeping this
mapping in one module means the notebook, the archive builder and the loader cannot
disagree about where a file lives.
"""

from __future__ import annotations

import urllib.parse
from pathlib import Path
from typing import Dict, List

DODA_BASE = "https://raw.githubusercontent.com/darija-open-dataset/dataset/main/"

# Every table the loader can use. Paths are relative to DODA_BASE and contain spaces.
# The ongoing sentence files feed the corpus-type extraction, not the lexicon.
ONGOING_FILES = [
    "ongoing/02.csv",
    "ongoing/03.csv",
    "ongoing/04.csv",
    "ongoing/05.csv",
    "ongoing/06.csv",
    "ongoing/07.csv",
    "ongoing/08.csv",
    "ongoing/09.csv",
    "ongoing/10.csv",
    "ongoing/11.csv",
    "ongoing/12.csv",
    "ongoing/15.csv",
    "ongoing/16.csv",
    "ongoing/17.csv",
    "ongoing/18.csv",
    "ongoing/19.csv",
    "ongoing/20.csv",
    "ongoing/21.csv",
    "ongoing/22.csv",
    "ongoing/23.csv",
    "ongoing/24.csv",
    "ongoing/35.csv",
    "ongoing/36.csv",
    "ongoing/37.csv",
    "ongoing/38.csv",
    "ongoing/39.csv",
    "ongoing/40.csv",
    "ongoing/41.csv",
    "ongoing/42.csv",
    "ongoing/43.csv",
    "ongoing/44.csv",
    "ongoing/45.csv",
    "ongoing/46.csv",
    "ongoing/49.csv",
    "ongoing/51.csv",
    "ongoing/59.csv",
    "ongoing/62.csv",
    "ongoing/67.csv",
    "ongoing/70.csv",
    "ongoing/71.csv",
    "ongoing/72.csv",
    "ongoing/73.csv",
    "ongoing/74.csv",
]


DODA_FILES: List[str] = ONGOING_FILES + [
    "sentences/sentences.csv",
    "semantic categories/places.csv",
    "semantic categories/family.csv",
    "semantic categories/food.csv",
    "semantic categories/clothes.csv",
    "semantic categories/health.csv",
    "semantic categories/time.csv",
    "semantic categories/religion.csv",
    "semantic categories/professions.csv",
    "semantic categories/emotions.csv",
    "semantic categories/numbers.csv",
    "semantic categories/colors.csv",
    "semantic categories/animals.csv",
    "semantic categories/plants.csv",
    "semantic categories/humanbody.csv",
    "semantic categories/education.csv",
    "semantic categories/economy.csv",
    "semantic categories/environment.csv",
    "semantic categories/art.csv",
    "semantic categories/sport.csv",
    "semantic categories/malenames.csv",
    "semantic categories/femalenames.csv",
    "syntactic categories/verbs.csv",
    "syntactic categories/nouns.csv",
    "syntactic categories/adjectives.csv",
    "syntactic categories/adverbs.csv",
    "syntactic categories/prepositions.csv",
    "syntactic categories/pronouns.csv",
    "syntactic categories/(in)definite.csv",
    "syntactic categories/conjug_present.csv",
    "syntactic categories/conjug_past.csv",
    "syntactic categories/imperatives.csv",
    "syntactic categories/masculine_feminine_plural.csv",
    "syntactic categories/verb-to-noun.csv",
    "x-tra/idioms.csv",
    "x-tra/proverbs.csv",
    "x-tra/shorts.csv",
    "x-tra/utils.csv",
    "x-tra/weird.csv",
]

EXTRA: Dict[str, str] = {
    "slangs_bodhwani.csv": "https://raw.githubusercontent.com/bodhwani/NLP-VIT-BOT/master/slangs.csv",
    "abbreviations_ipekdk.csv": (
        "https://raw.githubusercontent.com/ipekdk/abbreviation-list-english/main/abbreviations_eng.csv"
    ),
    "morocco_darija_gist.csv": (
        "https://gist.githubusercontent.com/aminblm/087d938e25ac18f4ef8142cd356dd731/raw"
    ),
}

# Files whose absence materially degrades the analysis; the notebook reports them.
CRITICAL = (
    "doda/sentences_sentences.csv",
    "doda/semantic categories_places.csv",
    "doda/syntactic categories_nouns.csv",
)


def url_for(path: str) -> str:
    """Percent-encode a DODa path while keeping '/' as a separator."""
    return DODA_BASE + urllib.parse.quote(path, safe="/")


def local_path(path: str) -> Path:
    """Where a DODa file must be written, relative to the lexicon directory."""
    return Path("doda") / path.replace("/", "_")


def missing_critical(lexicon_dir: Path) -> List[str]:
    return [name for name in CRITICAL if not (lexicon_dir / name).exists()]
