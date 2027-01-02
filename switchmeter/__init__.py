"""SwitchMeter-MA: transparent token-level language identification and code-switching measurement.

Public surface
--------------
Settings          configuration loader (config/default.yaml)
Analyzer          token-level classifier and post-level metrics
build_analyzer    convenience factory used by the Colab notebook
PostMetrics       per-item counts, switching, diversity, and integration metrics
corpus_report     corpus-level aggregation with bootstrap confidence intervals
"""

from __future__ import annotations

from typing import Optional

__version__ = "1.6.3"

from .classify import Analyzer
from .config import Settings
from .lexicons import load_lexicons
from .metrics import PostMetrics, corpus_report
from .ner import NerEngine


def build_analyzer(config_path: Optional[str] = None) -> Analyzer:
    """Build a ready-to-run Analyzer from config, lexicons, and spaCy NER."""
    settings = Settings(config_path)
    lexicons = load_lexicons(settings)
    ner = NerEngine(settings)
    return Analyzer(settings=settings, lexicons=lexicons, ner=ner)


__all__ = [
    "Settings",
    "Analyzer",
    "build_analyzer",
    "PostMetrics",
    "corpus_report",
    "__version__",
]
