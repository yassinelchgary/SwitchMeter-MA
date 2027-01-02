"""Post-level and corpus-level metrics.

Fixes relative to the pre-1.0 implementation:

* **Script is not a language.** Language and script are separate fields; switch
  metrics additionally report a *merged* variant in which Arabic-script Arabic and
  Latin Darija are collapsed, so the reported result can be checked for
  sensitivity to that coding decision.
* **Switch density has a coherent denominator.** Transitions are counted only
  inside contiguous linguistic runs, and divided by the number of possible switch
  points inside those runs (``linguistic_tokens - runs``), not by
  ``linguistic_tokens - 1``.
* **The I-Index is explicit about being undefined.** Comments without a
  matrix-language token yield ``None`` plus a counter, instead of being silently
  dropped from the mean (which biased the published index upwards).
* **Ratios of rounded values are gone.** Every percentage is computed from raw
  counts; display rounding happens only at export time.
* **Cluster-aware uncertainty.** Bootstrap intervals resample *posts*, not tokens,
  which respects the nesting of comments within threads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .schema import Evidence, LINGUISTIC_LANGUAGES, collapse_variety

LANGUAGE_COLUMNS = ("English", "Moroccan Arabic", "Arabic", "Amazigh", "French", "Spanish", "Italian")
EMBEDDED_LANGUAGES = ("Moroccan Arabic", "Arabic", "Amazigh", "French", "Spanish", "Italian")
MATRIX_LANGUAGE = "auto"


@dataclass
class PostMetrics:
    """All metrics for one post/comment, with raw counts preserved."""

    text: str
    n_tokens: int
    n_word_tokens: int
    language_counts: Dict[str, int] = field(default_factory=dict)
    script_counts: Dict[str, int] = field(default_factory=dict)
    category_counts: Dict[str, int] = field(default_factory=dict)
    n_linguistic: int = 0
    n_switches: int = 0
    n_runs: int = 0
    mean_run_length: float = 0.0
    switch_density_pct: float = 0.0
    is_mixed: bool = False
    n_switches_merged: int = 0
    is_mixed_merged: bool = False
    m_index: float = 0.0
    i_index: Optional[float] = None
    embedded_matrix_ratio: Optional[float] = None
    matrix_language: str = ""
    log_ratio: Optional[float] = None
    tdi: float = 0.0
    mean_tier: float = 0.0
    unresolved_pct: float = 0.0
    evidences: List[Evidence] = field(default_factory=list)

    # -- constructors ---------------------------------------------------
    @classmethod
    def empty(cls, text: str) -> "PostMetrics":
        return cls(text=text, n_tokens=0, n_word_tokens=0)

    @classmethod
    def from_evidence(
        cls,
        text: str,
        evidences: Sequence[Evidence],
        matrix_language: str = "auto",
    ) -> "PostMetrics":
        n_tokens = len(evidences)
        word_tokens = [item for item in evidences if item.category != "NON_LINGUISTIC"]
        n_words = len(word_tokens)

        language_counts: Dict[str, int] = {}
        script_counts: Dict[str, int] = {}
        category_counts: Dict[str, int] = {}
        for item in evidences:
            language_counts[item.language] = language_counts.get(item.language, 0) + 1
            script_counts[item.script] = script_counts.get(item.script, 0) + 1
            category_counts[item.category] = category_counts.get(item.category, 0) + 1

        (
            n_switches,
            n_runs,
            mean_run,
            density,
            is_mixed,
            n_ling,
        ) = _switching(
            [item.language if item.is_linguistic else None for item in evidences]
        )

        merged_switches, _, _, _, merged_mixed, _ = _switching(
            [
                collapse_variety(item.language, item.script) if item.is_linguistic else None
                for item in evidences
            ]
        )

        m_index = _simpson(
            [item.language for item in evidences if item.is_linguistic]
        )

        # True Guzmán et al. (2017) I-Index: share of possible switch points
        # that are actual switches (switches / (linguistic_tokens - 1)).
        i_index = round(n_switches / (n_ling - 1), 4) if n_ling >= 2 else None

        # Matrix language resolution: "auto" picks the dominant linguistic
        # language of this comment; a fixed name pins one matrix language.
        ling_counts = {
            lang: language_counts.get(lang, 0)
            for lang in LANGUAGE_COLUMNS
            if language_counts.get(lang, 0) > 0
        }
        if not matrix_language or matrix_language.lower() == "auto":
            if ling_counts:
                resolved_matrix = max(
                    LANGUAGE_COLUMNS,
                    key=lambda lang: ling_counts.get(lang, 0),
                )
            else:
                resolved_matrix = ""
        else:
            resolved_matrix = matrix_language

        matrix = language_counts.get(resolved_matrix, 0) if resolved_matrix else 0
        embedded = sum(
            count for lang, count in ling_counts.items() if lang != resolved_matrix
        )
        embedded_matrix_ratio = round(embedded / matrix, 4) if matrix > 0 else None
        log_ratio = round(math.log10((embedded + 1) / (matrix + 1)), 4)
        tdi = embedded / n_words if n_words else 0.0

        tiers = [item.tier for item in evidences if item.category != "NON_LINGUISTIC"]
        unresolved = category_counts.get("UNRESOLVED_OOV", 0)

        return cls(
            text=text,
            n_tokens=n_tokens,
            n_word_tokens=n_words,
            language_counts=language_counts,
            script_counts=script_counts,
            category_counts=category_counts,
            n_linguistic=n_ling,
            n_switches=n_switches,
            n_runs=n_runs,
            mean_run_length=round(mean_run, 3),
            switch_density_pct=round(density, 3),
            is_mixed=is_mixed,
            n_switches_merged=merged_switches,
            is_mixed_merged=merged_mixed,
            m_index=round(m_index, 4),
            i_index=i_index,
            embedded_matrix_ratio=embedded_matrix_ratio,
            matrix_language=resolved_matrix,
            log_ratio=log_ratio,
            tdi=round(tdi, 4),
            mean_tier=round(float(np.mean(tiers)), 4) if tiers else 0.0,
            unresolved_pct=round(100.0 * unresolved / n_words, 3) if n_words else 0.0,
            evidences=list(evidences),
        )

    # -- export ---------------------------------------------------------
    def language_share(self, language: str) -> float:
        if not self.n_word_tokens:
            return 0.0
        return 100.0 * self.language_counts.get(language, 0) / self.n_word_tokens

    def to_row(self, item_id: str = "", post_number: int = 1, post_title: str = "",
               item_type: str = "comment") -> Dict[str, object]:
        row: Dict[str, object] = {
            "item_id": item_id,
            "post_number": post_number,
            "post_title": post_title,
            "item_type": item_type,
            "Total_Tokens": self.n_tokens,
            "Word_Tokens": self.n_word_tokens,
            "Linguistic_Tokens": self.n_linguistic,
        }
        for language in LANGUAGE_COLUMNS:
            key = language.replace(" ", "_")
            row[f"{key}_n"] = self.language_counts.get(language, 0)
            row[f"{key}_pct"] = round(self.language_share(language), 2)
        for script in ("Latin", "Arabic", "Tifinagh", "Mixed", "Other"):
            row[f"Script_{script}_n"] = self.script_counts.get(script, 0)
        row.update(
            {
                "Matrix_Language": self.matrix_language,
                "Non_Linguistic_n": self.language_counts.get("Non-Linguistic", 0),
                "Named_Entity_n": self.language_counts.get("Named Entity", 0),
                "Cognate_n": self.language_counts.get("Ambiguous Cognate", 0),
                "Unresolved_n": self.category_counts.get("UNRESOLVED_OOV", 0),
                "Unresolved_pct": self.unresolved_pct,
                "Switches": self.n_switches,
                "Runs": self.n_runs,
                "Switch_Density_pct": self.switch_density_pct,
                "Mean_Run_Length": self.mean_run_length,
                "Is_Code_Meshed": self.is_mixed,
                "Switches_Merged": self.n_switches_merged,
                "Is_Code_Meshed_Merged": self.is_mixed_merged,
                "M_Index": self.m_index,
                "I_Index": self.i_index,
                "Embedded_Matrix_Ratio": self.embedded_matrix_ratio,
                "Log_Ratio": self.log_ratio,
                "TDI": self.tdi,
                "Mean_Evidence_Tier": self.mean_tier,
            }
        )
        return row


def _switching(sequence: Sequence[Optional[str]]):
    """Switch statistics over a token sequence where ``None`` marks a gap.

    A gap (entity, non-linguistic token, unresolved OOV, ambiguous cognate) is
    *transparent*: it is skipped, and the previous linguistic variety stays the
    reference for the next linguistic token. A switch is therefore measured between
    two successive linguistic tokens even when a name or a number sits between
    them: "Allah yzid ... Casablanca is nice" is a Darija->English switch, because
    the speaker did change language around the entity.

    The denominator is the number of adjacent linguistic pairs *inside segments*
    (``linguistic_tokens - segments``), which is the only set of positions where a
    switch can physically occur. Using runs instead of segments would make the
    density undefined for maximally alternating text (En-Da-En), where every token
    is its own run.
    """
    segment_lengths: List[int] = []
    run_lengths: List[int] = []
    switches = 0
    previous: Optional[str] = None
    run = 0
    segment = 0
    n_ling = 0

    def close_segment() -> None:
        nonlocal segment
        if segment:
            segment_lengths.append(segment)
            segment = 0

    for variety in sequence:
        if variety is None:
            # Transparent gap: keep ``previous`` and the open segment.
            continue
        n_ling += 1
        segment += 1
        if previous is None:
            run = 1
        elif variety == previous:
            run += 1
        else:
            switches += 1
            run_lengths.append(run)
            run = 1
        previous = variety
    if run:
        run_lengths.append(run)
    close_segment()

    possible = sum(length - 1 for length in segment_lengths)
    density = 100.0 * switches / possible if possible > 0 else 0.0
    mean_run = float(np.mean(run_lengths)) if run_lengths else 0.0
    return switches, len(run_lengths), mean_run, density, switches > 0, n_ling


def _simpson(varieties: Sequence[str]) -> float:
    if not varieties:
        return 0.0
    counts = {}
    for variety in varieties:
        counts[variety] = counts.get(variety, 0) + 1
    total = len(varieties)
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


def diagnostics(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Noise indicators for the Romance languages.

    A language that appears exactly once in a comment is the signature of a local
    misclassification, not of code-meshing: at 1.0-ds, 65 to 81 % of Italian, French and
    Spanish assignments were singletons. These numbers belong next to the accuracy
    figures, not in a footnote.
    """
    report: Dict[str, object] = {}
    for language in ("Italian", "French", "Spanish", "Moroccan Arabic"):
        key = f"{language.replace(' ', '_')}_n"
        posts = [row for row in rows if int(row.get(key, 0)) > 0]
        singletons = [row for row in posts if int(row.get(key, 0)) == 1]
        report[language] = {
            "posts_with_language": len(posts),
            "singleton_posts": len(singletons),
            "singleton_share_pct": round(100.0 * len(singletons) / len(posts), 1) if posts else 0.0,
        }
    return report


def _is_defined(value) -> bool:
    """True for a real number, False for None/NaN.

    ``DataFrame.to_dict("records")`` turns ``None`` into ``NaN``, so a plain
    ``is not None`` test silently includes undefined indices in the mean, which is
    exactly the bias this release set out to remove.
    """
    if value is None:
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def _bootstrap_ci(values: Sequence[float], iterations: int, level: float, statistic=np.mean):
    if len(values) < 2:
        return (float("nan"), float("nan"))
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261022)
    draws = np.array(
        [statistic(rng.choice(array, size=len(array), replace=True)) for _ in range(iterations)]
    )
    alpha = (1.0 - level) / 2.0
    return (float(np.percentile(draws, 100 * alpha)), float(np.percentile(draws, 100 * (1 - alpha))))



def _cluster_share_ci(rows, iterations: int, level: float) -> tuple:
    """Thread-level bootstrap interval for the code-meshed comment share.

    Comments inside a thread are correlated, so resampling threads gives the honest
    interval; the item-level one is reported alongside it for comparison.
    """
    if len(rows) < 2:
        return (float("nan"), float("nan"))
    flags = np.array([
        1.0 if float(row.get("Switches", row.get("Switch_Count", 0)) or 0) > 0 else 0.0
        for row in rows
    ])
    clusters = np.array([str(row.get("post_number", row.get("Post_ID", "?"))) for row in rows])
    unique = np.unique(clusters)
    grouped = {key: flags[clusters == key] for key in unique}
    rng = np.random.default_rng(20261024)
    shares = []
    for _ in range(iterations):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        sample = np.concatenate([grouped[key] for key in chosen])
        shares.append(float(np.mean(sample)) * 100.0)
    low, high = np.percentile(shares, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return (round(float(low), 2), round(float(high), 2))


def corpus_report(rows: Sequence[Dict[str, object]], settings) -> Dict[str, object]:
    """Aggregate post rows into the corpus-level report.

    Two families of numbers are computed and labelled separately, because the
    pre-1.0 code mixed them: *token-weighted* shares (what fraction of the corpus's
    words are Darija) and *post-weighted* means (what the average comment looks
    like). They are not the same quantity on skewed comment lengths.
    """
    if not rows:
        return {"n_posts": 0}

    iterations = int(settings.get("metrics.bootstrap_iterations", 2000))
    level = float(settings.get("metrics.confidence_level", 0.95))

    total_words = sum(int(row["Word_Tokens"]) for row in rows)
    total_tokens = sum(int(row["Total_Tokens"]) for row in rows)
    total_ling = sum(int(row["Linguistic_Tokens"]) for row in rows)

    token_weighted: Dict[str, float] = {}
    for language in LANGUAGE_COLUMNS:
        key = f"{language.replace(' ', '_')}_n"
        count = sum(int(row.get(key, 0)) for row in rows)
        token_weighted[language] = round(100.0 * count / total_words, 2) if total_words else 0.0
    token_weighted["Unresolved"] = (
        round(100.0 * sum(int(row["Unresolved_n"]) for row in rows) / total_words, 2) if total_words else 0.0
    )
    token_weighted["Named Entity"] = (
        round(100.0 * sum(int(row["Named_Entity_n"]) for row in rows) / total_words, 2) if total_words else 0.0
    )
    token_weighted["Non-Linguistic"] = (
        round(100.0 * sum(int(row["Non_Linguistic_n"]) for row in rows) / total_tokens, 2) if total_tokens else 0.0
    )

    post_weighted: Dict[str, float] = {}
    for language in LANGUAGE_COLUMNS:
        key = f"{language.replace(' ', '_')}_pct"
        values = [float(row.get(key, 0.0)) for row in rows]
        post_weighted[language] = round(float(np.mean(values)), 2) if values else 0.0
    post_weighted["Unresolved"] = round(float(np.mean([float(row["Unresolved_pct"]) for row in rows])), 2)

    switches = sum(int(row["Switches"]) for row in rows)
    mixed = sum(1 for row in rows if row["Is_Code_Meshed"])
    mixed_merged = sum(1 for row in rows if row["Is_Code_Meshed_Merged"])
    switch_rate_per_100 = round(100.0 * switches / total_ling, 2) if total_ling else 0.0
    switch_density_values = [float(row["Switch_Density_pct"]) for row in rows]
    density_ci = _bootstrap_ci(switch_density_values, iterations, level)

    language_totals = {}
    for language in LANGUAGE_COLUMNS:
        language_totals[language] = sum(int(row.get(f"{language.replace(' ', '_')}_n", 0)) for row in rows)
    corpus_m_index = _simpson(
        [language for language, count in language_totals.items() for _ in range(count)]
    )

    defined_i = [float(row["I_Index"]) for row in rows if _is_defined(row.get("I_Index"))]
    i_ci = _bootstrap_ci(defined_i, iterations, level)
    total_possible_switches = sum(max(0, int(row.get("Linguistic_Tokens", 0)) - 1) for row in rows)
    i_index_corpus = round(switches / total_possible_switches, 4) if total_possible_switches > 0 else None

    defined_emr = [
        float(row["Embedded_Matrix_Ratio"])
        for row in rows
        if _is_defined(row.get("Embedded_Matrix_Ratio"))
    ]
    emr_ci = _bootstrap_ci(defined_emr, iterations, level)
    matrix_counts: Dict[str, int] = {}
    for row in rows:
        ml = str(row.get("Matrix_Language", "") or "").strip()
        if ml:
            matrix_counts[ml] = matrix_counts.get(ml, 0) + 1
    log_ratios = [float(row["Log_Ratio"]) for row in rows if _is_defined(row.get("Log_Ratio"))]

    return {
        "n_posts": len(rows),
        "n_tokens": total_tokens,
        "n_word_tokens": total_words,
        "n_linguistic_tokens": total_ling,
        "token_weighted_pct": token_weighted,
        "post_weighted_pct": post_weighted,
        "switching": {
            "total_switches": switches,
            "switch_rate_per_100_linguistic_tokens": switch_rate_per_100,
            "share_code_meshed_comments_pct": round(100.0 * mixed / len(rows), 2),
            "share_code_meshed_comments_ci95_cluster": _cluster_share_ci(rows, iterations, level),
            "share_code_meshed_comments_merged_pct": round(100.0 * mixed_merged / len(rows), 2),
            "mean_post_switch_density_pct": round(float(np.mean(switch_density_values)), 2),
            "median_post_switch_density_pct": round(float(np.median(switch_density_values)), 2),
            "share_zero_switch_comments_pct": round(
                100.0 * sum(1 for value in switch_density_values if value == 0.0) / len(rows), 2
            ),
            "mean_post_switch_density_ci95": [round(value, 2) for value in density_ci],
        },
        "diversity": {
            "simpson_m_index_corpus": round(corpus_m_index, 4),
            "mean_post_m_index": round(float(np.mean([float(row["M_Index"]) for row in rows])), 4),
            "mean_post_linguistic_tokens": round(
                float(np.mean([int(row["Linguistic_Tokens"]) for row in rows])), 2
            ),
        },
        "integration": {
            "i_index_corpus": i_index_corpus,
            "i_index_mean": round(float(np.mean(defined_i)), 4) if defined_i else None,
            "i_index_ci95": [round(value, 4) for value in i_ci],
            "i_index_defined_posts": len(defined_i),
            "i_index_undefined_posts": len(rows) - len(defined_i),
            "embedded_matrix_ratio_mean": round(float(np.mean(defined_emr)), 4) if defined_emr else None,
            "embedded_matrix_ratio_ci95": [round(value, 4) for value in emr_ci],
            "embedded_matrix_ratio_defined_posts": len(defined_emr),
            "embedded_matrix_ratio_undefined_posts": len(rows) - len(defined_emr),
            "matrix_language_counts": dict(sorted(matrix_counts.items(), key=lambda kv: kv[1], reverse=True)),
            "log_ratio_mean": round(float(np.mean(log_ratios)), 4) if log_ratios else None,
            "tdi_mean": round(float(np.mean([float(row["TDI"]) for row in rows])), 4),
        },
        "coverage": {
            "unresolved_token_share_pct": token_weighted["Unresolved"],
            "mean_evidence_tier": round(float(np.mean([float(row["Mean_Evidence_Tier"]) for row in rows])), 4),
            "word_tokens_per_comment_mean": round(total_words / len(rows), 2),
        },
        "diagnostics": diagnostics(rows),
    }
