"""Publication-grade visualization: interactive Apache ECharts in Colab and 300 DPI PNG exports.

Visual system: ACL / Modern Slate palette, sans-serif ACL typography, direct value
labels on bars and points, subtle hairline gridlines, and double-column (7.0 in)
publication aspect ratios.

Step 6 renders clean, frameless interactive Apache ECharts figures stacked one under
the other inside Google Colab and exports the exact matching 300 DPI PNG files that
Step 7 packages alongside the data files for download.
"""

from __future__ import annotations

import html
import json
import math
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .schema import LINGUISTIC_LANGUAGES

ACL_SLATE: Dict[str, str] = {
    "name": "ACL / Modern Slate",
    "primary": "#2563EB",
    "secondary": "#0F766E",
    "accent": "#DC2626",
    "muted": "#64748B",
    "bg": "#FFFFFF",
    "text": "#0F172A",
    "text_muted": "#475569",
    "grid": "#E2E8F0",
}

LANGUAGE_ORDER = [
    "English",
    "Moroccan Arabic",
    "Arabic",
    "Amazigh",
    "French",
    "Spanish",
    "Italian",
    "Named Entity",
    "Non-Linguistic",
    "Ambiguous Cognate",
    "Unresolved",
]

COLORS: Dict[str, str] = {
    "English": "#2563EB",
    "Moroccan Arabic": "#0F766E",
    "Arabic": "#065F46",
    "Amazigh": "#D97706",
    "French": "#DC2626",
    "Spanish": "#7C3AED",
    "Italian": "#0891B2",
    "Named Entity": "#B45309",
    "Non-Linguistic": "#94A3B8",
    "Ambiguous Cognate": "#6D28D9",
    "Unresolved": "#64748B",
}

LANG_ABBR: Dict[str, str] = {
    "English": "EN",
    "Moroccan Arabic": "MA",
    "Arabic": "AR",
    "Amazigh": "AMZ",
    "French": "FR",
    "Spanish": "ES",
    "Italian": "IT",
}

FIGURE_ORDER = (
    "dumbbell",
    "typology",
    "transitions",
    "orthography",
    "tiers",
    "density_by_len",
    "threads",
    "oov",
)

FIGURE_META: Dict[str, Dict[str, str]] = {
    "dumbbell": {
        "slug": "language_share",
        "title": "Token-Weighted vs. Post-Weighted Language Share",
        "caption": (
            "Token-weighted versus post-weighted language distribution across word tokens "
            "(non-linguistic tokens excluded from the denominator)."
        ),
    },
    "typology": {
        "slug": "item_typology",
        "title": "Item Typology from Raw Token Counts",
        "caption": (
            "Distribution of corpus items by language combination computed directly from raw "
            "token counts, with direct percentage and item count labels."
        ),
    },
    "transitions": {
        "slug": "switch_transitions",
        "title": "Directional Switch Transition Matrix",
        "caption": (
            "Directed adjacent language-to-language switch counts across linguistic tokens "
            "(log-scaled shading so secondary language pairs remain visible)."
        ),
    },
    "orthography": {
        "slug": "orthographic_channels",
        "title": "Moroccan Arabic, Arabic & Amazigh Orthographic Channels",
        "caption": (
            "Orthographic realization of Moroccan Arabic, Arabic, and Amazigh tokens "
            "across Latin, Arabizi numeral, agglutinated, Arabic script, and Tifinagh channels."
        ),
    },
    "tiers": {
        "slug": "evidence_tiers",
        "title": "Evidence-Tier Coverage & Cumulative Resolution",
        "caption": (
            "Deterministic classification coverage across ordered evidence strength tiers "
            "from Tier 1.00 down to Tier 0.00 (unresolved OOV)."
        ),
    },
    "density_by_len": {
        "slug": "density_by_length",
        "title": "Code-Switching Intensity vs. Post Length",
        "caption": (
            "(A) Interquartile range (IQR) and median switch density among code-meshed items; "
            "(B) share of items containing at least one language switch."
        ),
    },
    "threads": {
        "slug": "thread_composition",
        "title": "Thread x Language Composition Matrix",
        "caption": (
            "Normalised linguistic composition (%) per thread, sorted descending by mean switch "
            "density (sw = mean switch density %; square-root shading)."
        ),
    },
    "oov": {
        "slug": "oov_pareto",
        "title": "Unresolved (OOV) Token Pareto Audit",
        "caption": (
            "Most frequent unresolved (out-of-vocabulary) tokens with cumulative share of "
            "total OOV occurrences."
        ),
    },
}


# ---------------------------------------------------------------------------
# Pure-data preparation (domain-general, zero hardcoded corpus tokens)
# ---------------------------------------------------------------------------

def _safe_float(value, default: float = 0.0) -> float:
    try:
        v = float(value)
        return default if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return default


def _compute_transitions(tokens_df: pd.DataFrame) -> Tuple[List[str], List[Dict[str, object]], int]:
    if tokens_df is None or tokens_df.empty:
        return [], [], 0
    if "item_id" not in tokens_df.columns or "language" not in tokens_df.columns:
        return [], [], 0

    ling_set = set(LINGUISTIC_LANGUAGES)
    counts: Dict[Tuple[str, str], int] = {}
    present_langs: set[str] = set()

    for _, group in tokens_df.groupby("item_id", sort=False):
        prev: Optional[str] = None
        for lang in group["language"]:
            if lang not in ling_set:
                continue
            present_langs.add(lang)
            if prev is not None and lang != prev:
                counts[(prev, lang)] = counts.get((prev, lang), 0) + 1
            prev = lang

    total_switches = sum(counts.values())
    if total_switches == 0:
        return [], [], 0

    ordered_langs = [
        lang for lang in ("English", "Moroccan Arabic", "French", "Spanish", "Italian", "Arabic", "Amazigh")
        if lang in present_langs and any(
            counts.get((lang, other), 0) > 0 or counts.get((other, lang), 0) > 0
            for other in present_langs
        )
    ]
    rows = [
        {"source": src, "target": tgt, "count": cnt}
        for (src, tgt), cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return ordered_langs, rows, total_switches


def _compute_typology(summary_df: pd.DataFrame) -> List[Dict[str, object]]:
    if summary_df is None or summary_df.empty:
        return []
    columns = {
        "English": "English_n",
        "Moroccan Arabic": "Moroccan_Arabic_n",
        "Arabic": "Arabic_n",
        "Amazigh": "Amazigh_n",
        "French": "French_n",
        "Spanish": "Spanish_n",
        "Italian": "Italian_n",
    }
    available = {name: col for name, col in columns.items() if col in summary_df.columns}
    has_amazigh = "Amazigh_n" in summary_df.columns and int(summary_df["Amazigh_n"].sum()) > 0
    vern_label = "Moroccan Arabic / Arabic / Amazigh" if has_amazigh else "Moroccan Arabic / Arabic"

    def classify_row(row) -> str:
        present = {name for name, col in available.items() if int(row.get(col, 0) or 0) > 0}
        words = int(row.get("Word_Tokens", 0) or 0)
        if words == 0:
            return "Empty"
        vernacular = present & {"Moroccan Arabic", "Arabic", "Amazigh"}
        romance = present & {"French", "Spanish", "Italian"}
        if present == {"English"} or (not present and words > 0 and not vernacular and not romance):
            return "Monolingual English" if "English" in present else "Other / Unclassified"
        if present == {"English"} | vernacular:
            return f"English + {vern_label}"
        if present == {"English"} | romance:
            return "English + Romance"
        if present == {"English"} | vernacular | romance:
            return "English + Moroccan Arabic + Romance"
        if not (present & {"English"}):
            if vernacular and not romance:
                return f"{vern_label} only"
            if romance and not vernacular:
                return "Romance only"
            if vernacular and romance:
                return "Moroccan Arabic + Romance"
        return "Other combination"

    labels = summary_df.apply(classify_row, axis=1)
    counts = labels.value_counts()
    total = len(summary_df) or 1
    out = [
        {"label": str(lbl), "count": int(cnt), "pct": round(100.0 * int(cnt) / total, 2)}
        for lbl, cnt in counts.items()
        if str(lbl) != "Empty"
    ]
    return out[:8]


def _compute_orthography(tokens_df: pd.DataFrame) -> List[Dict[str, object]]:
    if tokens_df is None or tokens_df.empty or "category" not in tokens_df.columns:
        return []
    channel_meta = [
        ("DARIJA_LEXICON", "curated_latin", "Curated Latin", "Curated Latin (khedma, bzaf)"),
        ("DARIJA_ATTESTED", "attested_latin", "Attested Latin", "Attested Latin (corpus-driven)"),
        ("DARIJA_MORPHOLOGY", "agglutinated", "Agglutinated", "Agglutinated (lproblem, lmachakil)"),
        ("DARIJA_ARABIZI", "arabizi_digits", "Arabizi digits", "Arabizi digits (3dna, 7aja)"),
        ("ARABIC_SCRIPT", "arabic_script", "Arabic script", "Arabic script"),
        ("TIFINAGH_SCRIPT", "tifinagh_script", "Tifinagh script", "Tifinagh script (Amazigh)"),
    ]
    counts = tokens_df["category"].value_counts()
    rows = []
    for code, slug, short_lbl, full_lbl in channel_meta:
        cnt = int(counts.get(code, 0))
        if cnt > 0:
            rows.append({"channel": slug, "short": short_lbl, "label": full_lbl, "count": cnt})
    rows.sort(key=lambda r: r["count"], reverse=True)
    total = sum(r["count"] for r in rows) or 1
    for r in rows:
        r["pct"] = round(100.0 * r["count"] / total, 1)
    return rows


def _compute_tiers(tokens_df: pd.DataFrame) -> List[Dict[str, object]]:
    if tokens_df is None or tokens_df.empty or "tier" not in tokens_df.columns:
        return []
    word_df = tokens_df[tokens_df["category"] != "NON_LINGUISTIC"] if "category" in tokens_df.columns else tokens_df
    if word_df.empty:
        return []
    vc = word_df["tier"].round(2).value_counts().sort_index(ascending=False)
    total = int(vc.sum()) or 1
    rows = []
    cum = 0
    for tier_val, cnt in vc.items():
        cnt_i = int(cnt)
        cum += cnt_i
        rows.append({
            "tier": f"{float(tier_val):.2f}",
            "tier_num": float(tier_val),
            "count": cnt_i,
            "pct": round(100.0 * cnt_i / total, 2),
            "cum_pct": round(100.0 * cum / total, 2),
        })
    return rows


def _compute_density_by_len(summary_df: pd.DataFrame) -> List[Dict[str, object]]:
    if summary_df is None or len(summary_df) < 5:
        return []
    if "Word_Tokens" not in summary_df.columns or "Switch_Density_pct" not in summary_df.columns:
        return []
    bins = [
        ("1-10 words", 1, 10),
        ("11-25 words", 11, 25),
        ("26-50 words", 26, 50),
        ("51-100 words", 51, 100),
        ("100+ words", 101, 10**9),
    ]
    rows = []
    total_mixed = 0
    for label, lo, hi in bins:
        sub = summary_df[(summary_df["Word_Tokens"] >= lo) & (summary_df["Word_Tokens"] <= hi)]
        if sub.empty:
            continue
        mixed = sub[sub["Is_Code_Meshed"].astype(bool)] if "Is_Code_Meshed" in sub.columns else sub[sub["Switches"] > 0]
        n_all = len(sub)
        n_mix = len(mixed)
        total_mixed += n_mix
        vals = mixed["Switch_Density_pct"].astype(float).to_numpy()
        if len(vals) > 0:
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
        else:
            q25 = med = q75 = 0.0
        rows.append({
            "bin": label,
            "short": label.replace(" words", ""),
            "n_all": int(n_all),
            "n_mixed": int(n_mix),
            "mixed_pct": round(100.0 * n_mix / n_all, 1),
            "mean_density": round(float(sub["Switch_Density_pct"].astype(float).mean()), 2),
            "mixed_q25": round(float(q25), 2),
            "mixed_median": round(float(med), 2),
            "mixed_q75": round(float(q75), 2),
        })
    if len(rows) < 2 or total_mixed == 0:
        return []
    return rows


def _compute_threads(summary_df: pd.DataFrame, max_threads: int = 25) -> Tuple[List[str], List[Dict[str, object]]]:
    if summary_df is None or summary_df.empty or "post_number" not in summary_df.columns:
        return [], []
    if summary_df["post_number"].nunique() < 2:
        return [], []

    lang_cols = [
        ("English", "English_n"),
        ("Moroccan Arabic", "Moroccan_Arabic_n"),
        ("Arabic", "Arabic_n"),
        ("Amazigh", "Amazigh_n"),
        ("French", "French_n"),
        ("Spanish", "Spanish_n"),
        ("Italian", "Italian_n"),
    ]
    available = [(lang, col) for lang, col in lang_cols if col in summary_df.columns]
    active_cols = [
        (lang, col) for lang, col in available
        if lang != "Amazigh" or int(summary_df[col].sum()) > 0
    ]
    rows = []
    for pnum, grp in summary_df.groupby("post_number", sort=True):
        ling_sum = sum(int(grp[col].sum()) for _, col in active_cols) or 1
        try:
            pid = f"P{int(pnum):02d}"
        except (TypeError, ValueError):
            pid = str(pnum)[:12]
        title = ""
        if "post_title" in grp.columns:
            titles = grp["post_title"].dropna().astype(str)
            title = titles.iloc[0] if len(titles) else ""
        if len(title) > 54:
            title = title[:51] + "..."
        mixed_pct = round(100.0 * float(grp["Is_Code_Meshed"].astype(bool).mean()), 1) if "Is_Code_Meshed" in grp.columns else 0.0
        entry: Dict[str, object] = {
            "thread": pid,
            "title": title,
            "comments": int(len(grp)),
            "words": int(grp["Word_Tokens"].sum()) if "Word_Tokens" in grp.columns else 0,
            "switch_density": round(float(grp["Switch_Density_pct"].astype(float).mean()), 2) if "Switch_Density_pct" in grp.columns else 0.0,
            "code_meshed_pct": mixed_pct,
        }
        for lang, col in active_cols:
            entry[lang] = round(100.0 * int(grp[col].sum()) / ling_sum, 1)
        rows.append(entry)

    if len(rows) > max_threads:
        rows.sort(key=lambda r: r["comments"], reverse=True)
        rows = rows[:max_threads]
    rows.sort(key=lambda r: r["switch_density"], reverse=True)
    return [lang for lang, _ in active_cols], rows


def _compute_oov(tokens_df: pd.DataFrame, n_word_tokens: int, top_n: int = 15) -> Tuple[List[Dict[str, object]], pd.DataFrame, int, int]:
    if tokens_df is None or tokens_df.empty or "category" not in tokens_df.columns:
        empty = pd.DataFrame(columns=["token", "count", "share_of_words_pct", "proposed_language", "proposed_category", "approved", "reviewer", "reviewed_at", "notes"])
        return [], empty, 0, 0
    unresolved = tokens_df[tokens_df["category"] == "UNRESOLVED_OOV"]["token"].astype(str).str.lower()
    total_oov = int(len(unresolved))
    vc = unresolved.value_counts()
    distinct_oov = int(len(vc))

    full_df = vc.rename_axis("token").reset_index(name="count")
    if n_word_tokens > 0:
        full_df["share_of_words_pct"] = (100.0 * full_df["count"] / n_word_tokens).round(4)
    else:
        full_df["share_of_words_pct"] = 0.0
    for col in ("proposed_language", "proposed_category", "approved", "reviewer", "reviewed_at", "notes"):
        full_df[col] = ""

    top_rows = []
    cum = 0
    denom = total_oov or 1
    for tok, cnt in vc.head(top_n).items():
        cnt_i = int(cnt)
        cum += cnt_i
        top_rows.append({
            "token": str(tok),
            "count": cnt_i,
            "cum_oov_pct": round(100.0 * cum / denom, 1),
        })
    return top_rows, full_df, total_oov, distinct_oov


def prepare_viz_data(
    summary_df: pd.DataFrame,
    tokens_df: pd.DataFrame,
    report: Dict[str, object],
    corpus_name: str = "corpus",
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Assemble all structured aggregates required for Step 6 figures and Step 7 exports."""
    sw = report.get("switching") or {}
    tok_w = report.get("token_weighted_pct") or {}
    post_w = report.get("post_weighted_pct") or {}

    raw_counts = tokens_df["language"].value_counts().to_dict() if tokens_df is not None and not tokens_df.empty else {}
    n_word_tokens = int(report.get("n_word_tokens", 0) or 0)

    lang_shares = []
    for lang in ("English", "Moroccan Arabic", "Arabic", "Amazigh", "French", "Spanish", "Italian", "Named Entity", "Unresolved"):
        cnt = int(raw_counts.get(lang, 0))
        if lang == "Amazigh" and cnt == 0:
            continue
        if lang not in tok_w and cnt == 0:
            continue
        lang_shares.append({
            "language": lang,
            "count": cnt,
            "token_pct": _safe_float(tok_w.get(lang, 0.0)),
            "post_pct": None if lang == "Named Entity" else _safe_float(post_w.get(lang, 0.0)),
        })

    typology = _compute_typology(summary_df)
    trans_langs, transitions, trans_total = _compute_transitions(tokens_df)
    orthography = _compute_orthography(tokens_df)
    tiers = _compute_tiers(tokens_df)
    density_by_len = _compute_density_by_len(summary_df)
    thread_langs, threads = _compute_threads(summary_df)
    oov_top, oov_df, total_oov, distinct_oov = _compute_oov(tokens_df, n_word_tokens, top_n=15)

    meta = {
        "corpus": str(corpus_name),
        "n_items": int(report.get("n_posts", len(summary_df) if summary_df is not None else 0)),
        "n_word_tokens": n_word_tokens,
        "total_switches": int(sw.get("total_switches", 0) or 0),
        "total_oov_tokens": total_oov,
        "distinct_oov": distinct_oov,
        "transition_total": trans_total,
    }

    availability = {
        "dumbbell": bool([r for r in lang_shares if r["post_pct"] is not None]) and n_word_tokens > 0,
        "typology": len(typology) > 0,
        "transitions": len(trans_langs) >= 2 and trans_total > 0,
        "orthography": len(orthography) > 0,
        "tiers": len(tiers) > 0,
        "density_by_len": len(density_by_len) >= 2,
        "threads": len(threads) >= 2,
        "oov": len(oov_top) > 0,
    }

    active_figures = []
    for key in FIGURE_ORDER:
        if availability.get(key):
            num = len(active_figures) + 1
            active_figures.append({
                "key": key,
                "num": num,
                "slug": f"fig{num:02d}_{FIGURE_META[key]['slug']}",
                "title": FIGURE_META[key]["title"],
                "caption": FIGURE_META[key]["caption"],
            })

    viz_data = {
        "meta": meta,
        "palette": ACL_SLATE,
        "lang_colors": COLORS,
        "lang_abbr": LANG_ABBR,
        "active_figures": active_figures,
        "lang_shares": lang_shares,
        "typology": typology,
        "transition_langs": trans_langs,
        "transitions": transitions,
        "orthography": orthography,
        "tiers": tiers,
        "density_by_len": density_by_len,
        "thread_langs": thread_langs,
        "threads": threads,
        "oov_top": oov_top,
    }
    return viz_data, oov_df


# ---------------------------------------------------------------------------
# Static 300 DPI PNG exporter (Matplotlib, ACL Modern Slate)
# ---------------------------------------------------------------------------

def _mpl_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return plt, mcolors


def _style_ax(ax, grid_axis: str = "x"):
    ax.set_facecolor(ACL_SLATE["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(ACL_SLATE["muted"])
    ax.spines["bottom"].set_color(ACL_SLATE["muted"])
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=ACL_SLATE["text"], labelsize=8.8, length=3)
    if grid_axis:
        ax.grid(axis=grid_axis, color=ACL_SLATE["grid"], linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)


def _seq_cmap(mcolors):
    return mcolors.LinearSegmentedColormap.from_list(
        "acl_slate_seq", [ACL_SLATE["bg"], ACL_SLATE["grid"], ACL_SLATE["primary"]]
    )


def _mpl_dumbbell(viz_data: Dict[str, object], plt, mcolors):
    rows = [r for r in viz_data["lang_shares"] if r["post_pct"] is not None]
    labels = [r["language"] for r in rows][::-1]
    tok = [r["token_pct"] for r in rows][::-1]
    post = [r["post_pct"] for r in rows][::-1]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    _style_ax(ax, "x")

    for yi, t, p in zip(y, tok, post):
        ax.plot([t, p], [yi, yi], color=ACL_SLATE["muted"], linewidth=1.8, zorder=2)
    ax.scatter(tok, y, color=ACL_SLATE["primary"], s=60, zorder=3, label="Token-weighted %")
    ax.scatter(post, y, color=ACL_SLATE["secondary"], s=56, marker="D", zorder=3, label="Post-weighted %")

    for yi, t, p in zip(y, tok, post):
        hi = max(t, p)
        ax.text(hi + 1.5, yi, f"{t:.1f}% / {p:.1f}%", va="center", fontsize=8.0, color=ACL_SLATE["text"])

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_xlim(0, 114)
    ax.set_xlabel("Share of word tokens (%)", fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_title(
        "Token-Weighted vs. Post-Weighted Language Share",
        fontsize=10.8, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=26,
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.12), ncol=2, fontsize=8.3)
    fig.tight_layout()
    return fig


def _mpl_typology(viz_data: Dict[str, object], plt, mcolors):
    rows = viz_data["typology"][:7][::-1]
    labels = [r["label"] for r in rows]
    vals = [r["pct"] for r in rows]
    cnts = [r["count"] for r in rows]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.0, max(3.2, 0.48 * len(rows) + 1.3)), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    _style_ax(ax, "x")
    colors = [ACL_SLATE["primary"] if i == len(vals) - 1 else ACL_SLATE["secondary"] for i in range(len(vals))]
    ax.barh(y, vals, height=0.56, color=colors, edgecolor="none")
    max_v = max(vals) if vals else 100.0
    for yi, v, c in zip(y, vals, cnts):
        ax.text(v + max_v * 0.018, yi, f"{v:.1f}% (n={c:,})", va="center", fontsize=8.0, color=ACL_SLATE["text"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6, color=ACL_SLATE["text"])
    ax.set_xlim(0, max_v * 1.34)
    ax.set_xlabel("Share of items (%)", fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_title(
        "Item Typology from Raw Token Counts",
        fontsize=10.8, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=12,
    )
    fig.tight_layout()
    return fig


def _mpl_transitions(viz_data: Dict[str, object], plt, mcolors):
    langs = viz_data["transition_langs"]
    short = [LANG_ABBR.get(l, l[:3].upper()) for l in langs]
    idx = {l: i for i, l in enumerate(langs)}
    mat = np.zeros((len(langs), len(langs)), dtype=int)
    for tr in viz_data["transitions"]:
        if tr["source"] in idx and tr["target"] in idx:
            mat[idx[tr["source"]], idx[tr["target"]]] = int(tr["count"])

    fig, ax = plt.subplots(figsize=(7.0, max(3.6, 0.56 * len(langs) + 1.1)), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    ax.set_facecolor(ACL_SLATE["bg"])
    norm_mat = np.log1p(mat)
    ax.imshow(norm_mat, cmap=_seq_cmap(mcolors), aspect="auto")

    vmax = float(norm_mat.max()) or 1.0
    for i in range(len(langs)):
        for j in range(len(langs)):
            val = int(mat[i, j])
            if i == j:
                txt, col = "-", ACL_SLATE["muted"]
            else:
                txt = f"{val:,}" if val > 0 else "0"
                col = "#FFFFFF" if norm_mat[i, j] > vmax * 0.55 else ACL_SLATE["text"]
            ax.text(
                j, i, txt, ha="center", va="center", fontsize=8.6,
                fontweight="bold" if val >= 50 else "normal", color=col,
            )

    ax.set_xticks(range(len(short)))
    ax.set_xticklabels(short, fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs, fontsize=8.8, color=ACL_SLATE["text"])
    ax.set_xlabel("Target language (to)", fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_ylabel("Source language (from)", fontsize=9.0, color=ACL_SLATE["text"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    total_sw = viz_data["meta"]["transition_total"]
    ax.set_title(
        f"Directional Switch Transition Matrix (n={total_sw:,})",
        fontsize=10.8, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=12,
    )
    fig.tight_layout()
    return fig


def _mpl_orthography(viz_data: Dict[str, object], plt, mcolors):
    rows = viz_data["orthography"][::-1]
    labels = [r["short"] for r in rows]
    vals = [r["count"] for r in rows]
    pcts = [r["pct"] for r in rows]
    y = np.arange(len(labels))
    max_v = max(vals) if vals else 1

    fig, ax = plt.subplots(figsize=(7.0, max(2.8, 0.58 * len(rows) + 1.2)), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    _style_ax(ax, "x")
    ax.hlines(y, 0, vals, color=ACL_SLATE["secondary"], linewidth=2.4)
    ax.scatter(vals, y, color=ACL_SLATE["primary"], s=72, zorder=3)
    for yi, v, p in zip(y, vals, pcts):
        ax.text(v + max_v * 0.03, yi, f"{v:,} ({p:.1f}%)", va="center", fontsize=8.4, color=ACL_SLATE["text"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_xlim(0, max_v * 1.35)
    ax.set_xlabel("Vernacular & script-specific tokens (n)", fontsize=9.0, color=ACL_SLATE["text"])
    ax.set_title(
        "Moroccan Arabic, Arabic & Amazigh Orthographic Channels",
        fontsize=10.8, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=12,
    )
    fig.tight_layout()
    return fig


def _mpl_tiers(viz_data: Dict[str, object], plt, mcolors):
    rows = viz_data["tiers"]
    labels = [f"T{r['tier']}" for r in rows]
    pcts = [r["pct"] for r in rows]
    cum = [r["cum_pct"] for r in rows]
    x = np.arange(len(labels))
    max_pct = max(pcts) if pcts else 100.0
    cum_min = max(0.0, math.floor(min(cum) / 5.0) * 5.0 - 5.0) if cum else 0.0

    fig, ax1 = plt.subplots(figsize=(7.0, 3.8), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    _style_ax(ax1, "y")

    bars = [ACL_SLATE["muted"] if r["tier"] == "0.00" else ACL_SLATE["primary"] for r in rows]
    ax1.bar(x, pcts, width=0.60, color=bars, alpha=0.88, label="Per-tier share (%)")
    for xi, p in zip(x, pcts):
        if p >= 2.0 or len(rows) <= 8:
            ax1.text(xi, p + max_pct * 0.02, f"{p:.1f}%", ha="center", va="bottom", fontsize=7.2, color=ACL_SLATE["text"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.0, color=ACL_SLATE["text"])
    ax1.set_ylabel("Per-tier share (%)", fontsize=8.8, color=ACL_SLATE["text"])
    ax1.set_ylim(0, min(105.0, max(15.0, max_pct * 1.18)))

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(ACL_SLATE["secondary"])
    ax2.spines["right"].set_linewidth(0.8)
    ax2.plot(x, cum, color=ACL_SLATE["secondary"], marker="o", markersize=4.5, linewidth=2.0, label="Cumulative coverage (%)")
    ax2.set_ylabel("Cumulative coverage (%)", fontsize=8.8, color=ACL_SLATE["secondary"])
    ax2.tick_params(axis="y", colors=ACL_SLATE["secondary"], labelsize=8.4)
    ax2.set_ylim(cum_min, 102.5)

    ax1.set_title(
        "Evidence-Tier Coverage & Cumulative Resolution",
        fontsize=10.8, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=12,
    )
    fig.tight_layout()
    return fig


def _mpl_density_by_len(viz_data: Dict[str, object], plt, mcolors):
    rows = viz_data["density_by_len"]
    bins = [r["short"] for r in rows]
    x = np.arange(len(bins))
    medians = [r["mixed_median"] for r in rows]
    q25 = [r["mixed_q25"] for r in rows]
    q75 = [r["mixed_q75"] for r in rows]
    mixed_pct = [r["mixed_pct"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.5), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])

    max_q75 = max(max(q75, default=10.0), max(medians, default=10.0), 10.0)
    _style_ax(ax1, "y")
    for xi, lo, mid, hi in zip(x, q25, medians, q75):
        ax1.plot([xi, xi], [lo, hi], color=ACL_SLATE["primary"], linewidth=3.6, solid_capstyle="round")
        ax1.scatter([xi], [mid], color=ACL_SLATE["secondary"], s=48, zorder=4)
        ax1.text(xi, hi + max_q75 * 0.045, f"{mid:.1f}%", ha="center", va="bottom", fontsize=7.8, color=ACL_SLATE["text"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(bins, rotation=20, fontsize=8.2)
    ax1.set_xlabel("Word count bin", fontsize=8.5, color=ACL_SLATE["text"])
    ax1.set_ylabel("Switch density IQR & median (%)", fontsize=8.4, color=ACL_SLATE["text"])
    ax1.set_ylim(0, min(115.0, max_q75 * 1.24))
    ax1.set_title("A. Density in Mixed Items", fontsize=9.4, fontweight="bold", loc="left", color=ACL_SLATE["text"])

    max_mp = max(mixed_pct, default=10.0) or 10.0
    _style_ax(ax2, "y")
    ax2.bar(x, mixed_pct, width=0.56, color=ACL_SLATE["secondary"])
    for xi, mp in zip(x, mixed_pct):
        ax2.text(xi, mp + max_mp * 0.03, f"{mp:.1f}%", ha="center", va="bottom", fontsize=7.8, color=ACL_SLATE["text"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(bins, rotation=20, fontsize=8.2)
    ax2.set_xlabel("Word count bin", fontsize=8.5, color=ACL_SLATE["text"])
    ax2.set_ylabel("Code-meshed items (%)", fontsize=8.4, color=ACL_SLATE["text"])
    ax2.set_ylim(0, min(115.0, max_mp * 1.24))
    ax2.set_title("B. Share of Items Mixed", fontsize=9.4, fontweight="bold", loc="left", color=ACL_SLATE["text"])

    fig.suptitle(
        "Code-Switching Intensity vs. Post Length",
        fontsize=10.8, fontweight="bold", x=0.02, ha="left", color=ACL_SLATE["text"], y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def _mpl_threads(viz_data: Dict[str, object], plt, mcolors):
    threads = viz_data["threads"]
    cols = viz_data["thread_langs"]
    short = [LANG_ABBR.get(c, c[:3].upper()) for c in cols]
    mat = np.array([[float(t.get(c, 0.0)) for c in cols] for t in threads], dtype=float)
    disp = np.sqrt(mat)

    fig_h = max(3.6, 0.30 * len(threads) + 1.2)
    fig, ax = plt.subplots(figsize=(7.0, fig_h), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    ax.set_facecolor(ACL_SLATE["bg"])
    ax.imshow(disp, cmap=_seq_cmap(mcolors), aspect="auto")

    vmax = float(disp.max()) or 1.0
    for i in range(len(threads)):
        for j in range(len(cols)):
            v = mat[i, j]
            col = "#FFFFFF" if disp[i, j] > vmax * 0.56 else ACL_SLATE["text"]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.8, color=col)

    ylabels = [f"{t['thread']} ({t['switch_density']:.1f}% sw)" for t in threads]
    ax.set_xticks(range(len(short)))
    ax.set_xticklabels(short, fontsize=8.8, color=ACL_SLATE["text"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(threads)))
    ax.set_yticklabels(ylabels, fontsize=8.0, color=ACL_SLATE["text"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(
        "Thread x Language Composition (Sorted by Switch Density)",
        fontsize=10.5, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=24,
    )
    fig.tight_layout()
    return fig


def _mpl_oov(viz_data: Dict[str, object], plt, mcolors):
    rows = viz_data["oov_top"]
    labels = [r["token"] for r in rows]
    cnts = [r["count"] for r in rows]
    cum = [r["cum_oov_pct"] for r in rows]
    x = np.arange(len(labels))
    max_c = max(cnts) if cnts else 1
    max_cum = max(cum) if cum else 10.0

    fig, ax1 = plt.subplots(figsize=(7.0, 3.8), dpi=300)
    fig.patch.set_facecolor(ACL_SLATE["bg"])
    _style_ax(ax1, "y")
    ax1.bar(x, cnts, width=0.58, color=ACL_SLATE["primary"], alpha=0.88)
    for xi, c in zip(x, cnts):
        if c >= max_c * 0.22:
            ax1.text(
                xi, c - max_c * 0.045, str(c), ha="center", va="top",
                fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=4,
            )
        else:
            ax1.text(
                xi, c + max_c * 0.025, str(c), ha="center", va="bottom",
                fontsize=7.6, color=ACL_SLATE["text"], zorder=4,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.0, color=ACL_SLATE["text"])
    ax1.set_ylabel("Unresolved count (n)", fontsize=8.8, color=ACL_SLATE["text"])
    ax1.set_ylim(0, max_c * 1.24)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(ACL_SLATE["secondary"])
    ax2.spines["right"].set_linewidth(0.8)
    ax2.plot(x, cum, color=ACL_SLATE["secondary"], marker="o", markersize=4.4, linewidth=1.9, zorder=3)
    ax2.set_ylabel("Cumulative OOV share (%)", fontsize=8.8, color=ACL_SLATE["secondary"])
    ax2.tick_params(axis="y", colors=ACL_SLATE["secondary"], labelsize=8.4)
    ax2.set_ylim(0, min(105.0, max(5.0, max_cum * 1.24)))

    ax1.set_title(
        "Top Unresolved (OOV) Tokens Pareto Audit",
        fontsize=10.8, fontweight="bold", loc="left", color=ACL_SLATE["text"], pad=12,
    )
    fig.tight_layout()
    return fig


_MPL_RENDERERS = {
    "dumbbell": _mpl_dumbbell,
    "typology": _mpl_typology,
    "transitions": _mpl_transitions,
    "orthography": _mpl_orthography,
    "tiers": _mpl_tiers,
    "density_by_len": _mpl_density_by_len,
    "threads": _mpl_threads,
    "oov": _mpl_oov,
}


def export_static_pngs(
    viz_data: Dict[str, object],
    fig_dir: Path,
    progress_cb=None,
) -> List[Path]:
    """Export all active figures as 300 DPI PNGs styled in ACL Modern Slate."""
    plt, mcolors = _mpl_setup()
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for fig_info in viz_data["active_figures"]:
        key = fig_info["key"]
        slug = fig_info["slug"]
        fn = _MPL_RENDERERS.get(key)
        if fn is None:
            continue
        fig = fn(viz_data, plt, mcolors)
        png_path = fig_dir / f"{slug}.png"
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(png_path)
        if progress_cb is not None:
            progress_cb(1)

    return written


# ---------------------------------------------------------------------------
# Frameless Interactive Apache ECharts 5 (Colab Step 6 inline output)
# ---------------------------------------------------------------------------

_ECHARTS_CLIENT_JS = r"""
(function () {
  var ROOT_ID = "__ROOT_ID__";
  var DATA = __DATA_JSON__;
  var PAL = DATA.palette;
  var ABBR = DATA.lang_abbr;
  var FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif";

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function buildOption(figKey) {
    var titleBase = {
      left: 6,
      top: 4,
      textStyle: { fontFamily: FONT, fontSize: 14, fontWeight: 700, color: PAL.text }
    };
    var textStyle = { fontFamily: FONT, color: PAL.text, fontSize: 11.5 };
    var toolbox = {
      right: 10,
      top: 2,
      feature: {
        saveAsImage: {
          title: "Save image",
          name: "switchmeter_" + figKey,
          backgroundColor: PAL.bg
        }
      }
    };

    if (figKey === "dumbbell") {
      var rows = DATA.lang_shares.filter(function (r) { return r.post_pct !== null; }).slice().reverse();
      var cats = rows.map(function (r) { return r.language; });
      var customData = rows.map(function (r, i) { return [i, r.token_pct, r.post_pct]; });
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: Object.assign({}, titleBase, { text: "Token-Weighted vs. Post-Weighted Language Share" }),
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: function (params) {
            var r = rows[params[0].dataIndex];
            return "<b>" + esc(r.language) + "</b><br>Token-weighted: " + r.token_pct.toFixed(2) +
              "%<br>Post-weighted: " + r.post_pct.toFixed(2) + "%<br>Tokens: " + fmtInt(r.count);
          }
        },
        legend: { left: 6, top: 28, itemWidth: 10, itemHeight: 10, textStyle: { color: PAL.text, fontSize: 11 } },
        grid: { left: 118, right: 32, top: 58, bottom: 38 },
        xAxis: {
          type: "value",
          max: 116,
          name: "Share of word tokens (%)",
          nameLocation: "middle",
          nameGap: 24,
          axisLine: { show: true, lineStyle: { color: PAL.muted } },
          splitLine: { show: true, lineStyle: { color: PAL.grid } }
        },
        yAxis: {
          type: "category",
          data: cats,
          axisLine: { lineStyle: { color: PAL.muted } },
          axisTick: { show: false }
        },
        series: [
          {
            type: "custom",
            silent: true,
            renderItem: function (params, api) {
              var yIdx = api.value(0);
              var p1 = api.coord([api.value(1), yIdx]);
              var p2 = api.coord([api.value(2), yIdx]);
              var r = rows[yIdx];
              var hi = api.coord([Math.max(r.token_pct, r.post_pct), yIdx]);
              return {
                type: "group",
                children: [
                  {
                    type: "line",
                    shape: { x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1] },
                    style: { stroke: PAL.muted, lineWidth: 2 }
                  },
                  {
                    type: "text",
                    style: {
                      text: r.token_pct.toFixed(1) + "% / " + r.post_pct.toFixed(1) + "%",
                      x: hi[0] + 10,
                      y: hi[1],
                      fill: PAL.text,
                      font: "11px " + FONT,
                      textVerticalAlign: "middle"
                    }
                  }
                ]
              };
            },
            data: customData
          },
          {
            name: "Token-weighted %",
            type: "scatter",
            symbol: "circle",
            symbolSize: 9,
            itemStyle: { color: PAL.primary },
            data: rows.map(function (r) { return r.token_pct; })
          },
          {
            name: "Post-weighted %",
            type: "scatter",
            symbol: "diamond",
            symbolSize: 10,
            itemStyle: { color: PAL.secondary },
            data: rows.map(function (r) { return r.post_pct; })
          }
        ]
      };
    }

    if (figKey === "typology") {
      var rows = DATA.typology.slice(0, 7).slice().reverse();
      var maxPct = Math.max.apply(null, rows.map(function (r) { return r.pct; }).concat([10]));
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: Object.assign({}, titleBase, { text: "Item Typology from Raw Token Counts" }),
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: function (p) {
            var r = rows[p[0].dataIndex];
            return "<b>" + esc(r.label) + "</b><br>" + r.pct.toFixed(2) + "% (n=" + fmtInt(r.count) + ")";
          }
        },
        grid: { left: 205, right: 36, top: 44, bottom: 38 },
        xAxis: {
          type: "value",
          max: Math.ceil(maxPct * 1.35),
          name: "Share of items (%)",
          nameLocation: "middle",
          nameGap: 24,
          axisLine: { show: true, lineStyle: { color: PAL.muted } },
          splitLine: { show: true, lineStyle: { color: PAL.grid } }
        },
        yAxis: {
          type: "category",
          data: rows.map(function (r) { return r.label; }),
          axisLine: { lineStyle: { color: PAL.muted } },
          axisLabel: { fontSize: 11 }
        },
        series: [
          {
            type: "bar",
            barWidth: 18,
            data: rows.map(function (r, i) {
              return {
                value: r.pct,
                itemStyle: {
                  color: i === rows.length - 1 ? PAL.primary : PAL.secondary,
                  borderRadius: [0, 2, 2, 0]
                }
              };
            }),
            label: {
              show: true,
              position: "right",
              fontSize: 11,
              color: PAL.text,
              formatter: function (p) {
                var r = rows[p.dataIndex];
                return r.pct.toFixed(1) + "% (n=" + fmtInt(r.count) + ")";
              }
            }
          }
        ]
      };
    }

    if (figKey === "transitions") {
      var langs = DATA.transition_langs;
      var short = langs.map(function (l) { return ABBR[l] || l.slice(0, 3).toUpperCase(); });
      var lookup = {};
      DATA.transitions.forEach(function (tr) { lookup[tr.source + "__" + tr.target] = tr.count; });
      var yRev = langs.slice().reverse();
      var raw = [];
      var maxLog = 1;
      for (var i = 0; i < langs.length; i++) {
        for (var j = 0; j < langs.length; j++) {
          var cnt = i === j ? 0 : (lookup[langs[i] + "__" + langs[j]] || 0);
          var lv = i === j ? 0 : Math.log1p(cnt);
          if (lv > maxLog) maxLog = lv;
          raw.push([j, langs.length - 1 - i, lv, cnt, i === j ? "-" : fmtInt(cnt)]);
        }
      }
      var seriesData = raw.map(function (arr) {
        return { value: arr, label: { color: arr[2] > maxLog * 0.55 ? "#FFFFFF" : PAL.text } };
      });
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: Object.assign({}, titleBase, {
          text: "Directional Switch Transition Matrix (n=" + fmtInt(DATA.meta.transition_total) + ")"
        }),
        tooltip: {
          formatter: function (p) {
            var v = Array.isArray(p.data) ? p.data : p.data.value;
            var src = yRev[v[1]];
            var tgt = langs[v[0]];
            return src === tgt ? esc(src) + " (diagonal)" : "<b>" + esc(src) + " &rarr; " + esc(tgt) + "</b><br>" + fmtInt(v[3]) + " switches";
          }
        },
        grid: { left: 120, right: 24, top: 44, bottom: 42 },
        xAxis: {
          type: "category",
          data: short,
          name: "Target language (to)",
          nameLocation: "middle",
          nameGap: 24,
          axisLine: { show: false },
          axisTick: { show: false }
        },
        yAxis: { type: "category", data: yRev, axisLine: { show: false }, axisTick: { show: false } },
        visualMap: { show: false, dimension: 2, min: 0, max: maxLog, inRange: { color: [PAL.bg, PAL.grid, PAL.primary] } },
        series: [
          {
            type: "heatmap",
            data: seriesData,
            itemStyle: { borderColor: PAL.bg, borderWidth: 2 },
            label: {
              show: true,
              fontSize: 11.5,
              formatter: function (p) { return (Array.isArray(p.data) ? p.data[4] : p.data.value[4]); }
            }
          }
        ]
      };
    }

    if (figKey === "orthography") {
      var rows = DATA.orthography.slice().reverse();
      var maxVal = Math.max.apply(null, rows.map(function (r) { return r.count; }).concat([1]));
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: Object.assign({}, titleBase, { text: "Moroccan Arabic, Arabic & Amazigh Orthographic Channels" }),
        tooltip: {
          trigger: "axis",
          formatter: function (p) {
            var r = rows[p[0].dataIndex];
            return "<b>" + esc(r.label) + "</b><br>" + fmtInt(r.count) + " tokens (" + r.pct.toFixed(1) + "%)";
          }
        },
        grid: { left: 130, right: 36, top: 44, bottom: 38 },
        xAxis: {
          type: "value",
          max: Math.ceil(maxVal * 1.35),
          name: "Vernacular & script-specific tokens (n)",
          nameLocation: "middle",
          nameGap: 24,
          axisLine: { show: true, lineStyle: { color: PAL.muted } },
          splitLine: { show: true, lineStyle: { color: PAL.grid } }
        },
        yAxis: {
          type: "category",
          data: rows.map(function (r) { return r.short; }),
          axisLine: { lineStyle: { color: PAL.muted } }
        },
        series: [
          {
            type: "bar",
            barWidth: 3.5,
            itemStyle: { color: PAL.secondary },
            data: rows.map(function (r) { return r.count; })
          },
          {
            type: "scatter",
            symbolSize: 12,
            itemStyle: { color: PAL.primary },
            data: rows.map(function (r) { return r.count; }),
            label: {
              show: true,
              position: "right",
              distance: 8,
              color: PAL.text,
              fontSize: 11,
              formatter: function (p) {
                var r = rows[p.dataIndex];
                return fmtInt(r.count) + " (" + r.pct.toFixed(1) + "%)";
              }
            }
          }
        ]
      };
    }

    if (figKey === "tiers") {
      var rows = DATA.tiers;
      var maxPct = Math.max.apply(null, rows.map(function (r) { return r.pct; }).concat([15]));
      var minCum = Math.min.apply(null, rows.map(function (r) { return r.cum_pct; }).concat([0]));
      var cumFloor = Math.max(0, Math.floor(minCum / 5) * 5 - 5);
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: Object.assign({}, titleBase, { text: "Evidence-Tier Coverage & Cumulative Resolution" }),
        tooltip: {
          trigger: "axis",
          formatter: function (params) {
            var r = rows[params[0].dataIndex];
            return "<b>Tier " + esc(r.tier) + "</b><br>Tokens: " + fmtInt(r.count) +
              "<br>Per-tier share: " + r.pct.toFixed(2) + "%<br>Cumulative: " + r.cum_pct.toFixed(2) + "%";
          }
        },
        legend: { left: 6, top: 28, textStyle: { color: PAL.text, fontSize: 11 } },
        grid: { left: 62, right: 64, top: 64, bottom: 52 },
        xAxis: {
          type: "category",
          data: rows.map(function (r) { return "T" + r.tier; }),
          axisLabel: { rotate: 38, fontSize: 10.5 },
          axisLine: { lineStyle: { color: PAL.muted } }
        },
        yAxis: [
          {
            type: "value",
            name: "Per-tier share (%)",
            nameLocation: "middle",
            nameGap: 42,
            max: Math.min(105, Math.ceil(maxPct * 1.18)),
            splitLine: { show: true, lineStyle: { color: PAL.grid } },
            axisLine: { show: true, lineStyle: { color: PAL.muted } }
          },
          {
            type: "value",
            name: "Cumulative (%)",
            nameLocation: "middle",
            nameGap: 44,
            min: cumFloor,
            max: 102,
            splitLine: { show: false },
            axisLabel: { color: PAL.secondary },
            nameTextStyle: { color: PAL.secondary },
            axisLine: { show: true, lineStyle: { color: PAL.secondary } }
          }
        ],
        series: [
          {
            name: "Per-tier %",
            type: "bar",
            data: rows.map(function (r) {
              return { value: r.pct, itemStyle: { color: r.tier === "0.00" ? PAL.muted : PAL.primary } };
            }),
            label: {
              show: true,
              position: "top",
              fontSize: 9.8,
              color: PAL.text,
              formatter: function (p) { return p.value >= 2.0 || rows.length <= 8 ? p.value.toFixed(1) + "%" : ""; }
            }
          },
          {
            name: "Cumulative %",
            type: "line",
            yAxisIndex: 1,
            symbol: "circle",
            symbolSize: 6.5,
            lineStyle: { color: PAL.secondary, width: 2.2 },
            itemStyle: { color: PAL.secondary },
            data: rows.map(function (r) { return r.cum_pct; })
          }
        ]
      };
    }

    if (figKey === "density_by_len") {
      var rows = DATA.density_by_len;
      var bins = rows.map(function (r) { return r.short; });
      var maxQ75 = Math.max.apply(null, rows.map(function (r) { return Math.max(r.mixed_q75, r.mixed_median); }).concat([10]));
      var maxMp = Math.max.apply(null, rows.map(function (r) { return r.mixed_pct; }).concat([10]));
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: [
          Object.assign({}, titleBase, { text: "Code-Switching Intensity vs. Post Length" }),
          { text: "A. Density IQR & Median (%)", left: "9%", top: 32, textStyle: { fontSize: 11.5, fontWeight: 600, color: PAL.text } },
          { text: "B. Share of Items Mixed (%)", left: "58%", top: 32, textStyle: { fontSize: 11.5, fontWeight: 600, color: PAL.text } }
        ],
        tooltip: { trigger: "axis" },
        grid: [
          { left: "9%", width: "38%", top: 58, bottom: 44 },
          { left: "58%", width: "38%", top: 58, bottom: 44 }
        ],
        xAxis: [
          { type: "category", data: bins, gridIndex: 0, axisLabel: { rotate: 18, fontSize: 10.5 }, axisLine: { lineStyle: { color: PAL.muted } } },
          { type: "category", data: bins, gridIndex: 1, axisLabel: { rotate: 18, fontSize: 10.5 }, axisLine: { lineStyle: { color: PAL.muted } } }
        ],
        yAxis: [
          { type: "value", max: Math.min(115, Math.ceil(maxQ75 * 1.24)), gridIndex: 0, splitLine: { show: true, lineStyle: { color: PAL.grid } }, axisLine: { show: true, lineStyle: { color: PAL.muted } } },
          { type: "value", max: Math.min(115, Math.ceil(maxMp * 1.24)), gridIndex: 1, splitLine: { show: true, lineStyle: { color: PAL.grid } }, axisLine: { show: true, lineStyle: { color: PAL.muted } } }
        ],
        series: [
          {
            type: "custom",
            xAxisIndex: 0,
            yAxisIndex: 0,
            silent: true,
            renderItem: function (params, api) {
              var idx = api.value(0);
              var lo = api.coord([idx, api.value(1)]);
              var hi = api.coord([idx, api.value(2)]);
              return {
                type: "group",
                children: [
                  {
                    type: "line",
                    shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] },
                    style: { stroke: PAL.primary, lineWidth: 5, lineCap: "round" }
                  },
                  {
                    type: "text",
                    style: {
                      text: rows[idx].mixed_median.toFixed(1) + "%",
                      x: hi[0],
                      y: hi[1] - 10,
                      fill: PAL.text,
                      font: "10.5px " + FONT,
                      textAlign: "center",
                      textVerticalAlign: "bottom"
                    }
                  }
                ]
              };
            },
            data: rows.map(function (r, i) { return [i, r.mixed_q25, r.mixed_q75]; })
          },
          {
            name: "Median density %",
            type: "scatter",
            xAxisIndex: 0,
            yAxisIndex: 0,
            symbolSize: 9.5,
            itemStyle: { color: PAL.secondary },
            data: rows.map(function (r) { return r.mixed_median; })
          },
          {
            name: "Code-meshed %",
            type: "bar",
            xAxisIndex: 1,
            yAxisIndex: 1,
            barWidth: "54%",
            itemStyle: { color: PAL.secondary, borderRadius: [2, 2, 0, 0] },
            data: rows.map(function (r) { return r.mixed_pct; }),
            label: {
              show: true,
              position: "top",
              fontSize: 10.5,
              color: PAL.text,
              formatter: function (p) { return rows[p.dataIndex].mixed_pct.toFixed(1) + "%"; }
            }
          }
        ]
      };
    }

    if (figKey === "threads") {
      var threads = DATA.threads;
      var cols = DATA.thread_langs;
      var short = cols.map(function (c) { return ABBR[c] || c.slice(0, 3).toUpperCase(); });
      var yRev = threads.map(function (t) { return t.thread + " (" + t.switch_density.toFixed(1) + "% sw)"; }).reverse();
      var raw = [];
      var maxSq = 1;
      threads.forEach(function (t, ti) {
        var yIdx = threads.length - 1 - ti;
        cols.forEach(function (c, ci) {
          var v = Number(t[c] || 0);
          var sq = Math.sqrt(v);
          if (sq > maxSq) maxSq = sq;
          raw.push([ci, yIdx, sq, v, t.thread, t.title || "", c, t.comments]);
        });
      });
      var seriesData = raw.map(function (arr) {
        return { value: arr, label: { color: arr[2] > maxSq * 0.56 ? "#FFFFFF" : PAL.text } };
      });
      return {
        backgroundColor: PAL.bg,
        textStyle: textStyle,
        toolbox: toolbox,
        title: Object.assign({}, titleBase, { text: "Thread x Language Composition (Sorted by Switch Density)" }),
        tooltip: {
          formatter: function (p) {
            var v = Array.isArray(p.data) ? p.data : p.data.value;
            var ttl = v[5] ? ": " + esc(v[5]) : "";
            return "<b>" + esc(v[4]) + "</b>" + ttl + "<br>" + esc(v[6]) + ": " + v[3].toFixed(1) + "% (" + fmtInt(v[7]) + " items)";
          }
        },
        grid: { left: 118, right: 20, top: 56, bottom: 16 },
        xAxis: { type: "category", data: short, position: "top", axisLine: { show: false }, axisTick: { show: false } },
        yAxis: { type: "category", data: yRev, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { fontSize: 10.5 } },
        visualMap: { show: false, dimension: 2, min: 0, max: maxSq, inRange: { color: [PAL.bg, PAL.grid, PAL.primary] } },
        series: [
          {
            type: "heatmap",
            data: seriesData,
            itemStyle: { borderColor: PAL.bg, borderWidth: 1.5 },
            label: {
              show: true,
              fontSize: 10.5,
              formatter: function (p) { return (Array.isArray(p.data) ? p.data[3] : p.data.value[3]).toFixed(1); }
            }
          }
        ]
      };
    }

    // oov
    var rows = DATA.oov_top;
    var maxCnt = Math.max.apply(null, rows.map(function (r) { return r.count; }).concat([1]));
    var maxCum = Math.max.apply(null, rows.map(function (r) { return r.cum_oov_pct; }).concat([5]));
    return {
      backgroundColor: PAL.bg,
      textStyle: textStyle,
      toolbox: toolbox,
      title: Object.assign({}, titleBase, { text: "Top Unresolved (OOV) Tokens Pareto Audit" }),
      tooltip: {
        trigger: "axis",
        formatter: function (params) {
          var r = rows[params[0].dataIndex];
          return "<b>" + esc(r.token) + "</b><br>Count: " + fmtInt(r.count) + "<br>Cumulative OOV: " + r.cum_oov_pct.toFixed(1) + "%";
        }
      },
      legend: { left: 6, top: 28, textStyle: { color: PAL.text, fontSize: 11 } },
      grid: { left: 60, right: 64, top: 64, bottom: 64 },
      xAxis: {
        type: "category",
        data: rows.map(function (r) { return r.token; }),
        axisLabel: { rotate: 38, fontSize: 10.5 },
        axisLine: { lineStyle: { color: PAL.muted } }
      },
      yAxis: [
        {
          type: "value",
          name: "Occurrences (n)",
          nameLocation: "middle",
          nameGap: 40,
          max: Math.ceil(maxCnt * 1.25),
          splitLine: { show: true, lineStyle: { color: PAL.grid } },
          axisLine: { show: true, lineStyle: { color: PAL.muted } }
        },
        {
          type: "value",
          name: "Cumulative OOV (%)",
          nameLocation: "middle",
          nameGap: 44,
          max: Math.min(105, Math.ceil(maxCum * 1.25)),
          splitLine: { show: false },
          axisLabel: { color: PAL.secondary },
          nameTextStyle: { color: PAL.secondary },
          axisLine: { show: true, lineStyle: { color: PAL.secondary } }
        }
      ],
      series: [
        {
          name: "Occurrences (n)",
          type: "bar",
          z: 2,
          itemStyle: { color: PAL.primary },
          data: rows.map(function (r) { return r.count; }),
          label: {
            show: true,
            position: "insideTop",
            distance: 4,
            fontSize: 10,
            fontWeight: 600,
            color: "#FFFFFF"
          }
        },
        {
          name: "Cumulative OOV %",
          type: "line",
          yAxisIndex: 1,
          z: 3,
          symbol: "circle",
          symbolSize: 6.5,
          lineStyle: { color: PAL.secondary, width: 2.2 },
          itemStyle: { color: PAL.secondary },
          data: rows.map(function (r) { return r.cum_oov_pct; })
        }
      ]
    };
  }

  function renderAll(ec) {
    if (!ec || typeof ec.init !== "function") return;
    var instances = [];
    DATA.active_figures.forEach(function (fig) {
      var el = document.getElementById("sm-chart-" + ROOT_ID + "-" + fig.key);
      if (!el) return;
      var h = fig.key === "threads" ? Math.max(360, DATA.threads.length * 24 + 90) : 350;
      el.style.height = h + "px";
      var w = el.clientWidth > 120 ? el.clientWidth : 880;
      var inst = ec.init(el, null, { renderer: "svg", width: w, height: h });
      inst.setOption(buildOption(fig.key), true);
      instances.push({ inst: inst, el: el, h: h });
    });
    function resizeAll() {
      instances.forEach(function (item) {
        if (item.inst.isDisposed()) return;
        var nw = item.el.clientWidth;
        if (nw > 120) item.inst.resize({ width: nw, height: item.h });
      });
    }
    setTimeout(resizeAll, 250);
    if (typeof ResizeObserver !== "undefined") {
      var root = document.getElementById("sm-figs-" + ROOT_ID);
      if (root) new ResizeObserver(resizeAll).observe(root);
    }
  }

  function showLoadError() {
    DATA.active_figures.forEach(function (fig) {
      var el = document.getElementById("sm-chart-" + ROOT_ID + "-" + fig.key);
      if (el) {
        el.innerHTML = "<p style='color:#475569;font-size:13px;padding:12px 0;'>Could not load Apache ECharts from CDN. Download the 300 DPI PNG figures in Step 7.</p>";
      }
    });
  }

  function loadViaMaskedScript(urls, idx, done) {
    if (idx >= urls.length) { showLoadError(); return; }
    var prevDefine = window.define;
    var prevModule = window.module;
    var prevExports = window.exports;
    window.define = undefined;
    window.module = undefined;
    window.exports = undefined;
    function restore() {
      if (prevDefine !== undefined) window.define = prevDefine;
      if (prevModule !== undefined) window.module = prevModule;
      if (prevExports !== undefined) window.exports = prevExports;
    }
    var s = document.createElement("script");
    s.src = urls[idx];
    s.onload = function () {
      restore();
      if (window.echarts && typeof window.echarts.init === "function") {
        done(window.echarts);
      } else {
        loadViaMaskedScript(urls, idx + 1, done);
      }
    };
    s.onerror = function () {
      restore();
      loadViaMaskedScript(urls, idx + 1, done);
    };
    document.head.appendChild(s);
  }

  function loadECharts(done) {
    if (window.echarts && typeof window.echarts.init === "function") {
      done(window.echarts);
      return;
    }
    var umdUrls = [
      "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js",
      "https://unpkg.com/echarts@5.5.1/dist/echarts.min.js"
    ];
    try {
      import("https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.esm.min.js")
        .then(function (mod) {
          var ec = (mod && typeof mod.init === "function") ? mod : (mod && mod.default);
          if (ec && typeof ec.init === "function") {
            window.echarts = ec;
            done(ec);
          } else {
            throw new Error("ESM missing init");
          }
        })
        .catch(function () {
          if (typeof fetch === "function") {
            fetch(umdUrls[0])
              .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.text(); })
              .then(function (code) {
                var fn = new Function("define", "module", "exports", code + "\nreturn typeof echarts !== 'undefined' ? echarts : window.echarts;");
                var ec = fn(undefined, undefined, undefined);
                if (ec && typeof ec.init === "function") {
                  window.echarts = ec;
                  done(ec);
                } else {
                  loadViaMaskedScript(umdUrls, 0, done);
                }
              })
              .catch(function () { loadViaMaskedScript(umdUrls, 0, done); });
          } else {
            loadViaMaskedScript(umdUrls, 0, done);
          }
        });
    } catch (_err) {
      loadViaMaskedScript(umdUrls, 0, done);
    }
  }

  loadECharts(renderAll);
})();
""".strip()


def render_colab_figures_html(viz_data: Dict[str, object]) -> str:
    """Return frameless interactive Apache ECharts figures stacked one under the other."""
    uid = uuid.uuid4().hex[:8]
    blocks = []
    for fig in viz_data["active_figures"]:
        blocks.append(
            "<figure style='margin:0 0 32px 0;padding:0;border:0;background:transparent;'>"
            f"<div id='sm-chart-{uid}-{html.escape(fig['key'])}' "
            "style='width:100%;max-width:960px;min-height:350px;background:#FFFFFF;'></div>"
            f"<figcaption style='margin:6px 0 0 6px;font-family:-apple-system,BlinkMacSystemFont,\"Segoe UI\",Roboto,Arial,sans-serif;"
            f"font-size:12.5px;color:#475569;line-height:1.45;max-width:950px;'>"
            f"<strong style='color:#0F172A;'>Figure {fig['num']}.</strong> {html.escape(fig['caption'])}</figcaption>"
            "</figure>"
        )

    safe_json = (
        json.dumps(viz_data, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    client_js = (
        _ECHARTS_CLIENT_JS
        .replace("__ROOT_ID__", uid)
        .replace("__DATA_JSON__", safe_json)
    )

    return (
        f"<div id='sm-figs-{uid}' style='width:100%;background:#FFFFFF;padding:4px 0;'>"
        f"{''.join(blocks)}</div>"
        f"<script>{client_js}</script>"
    )
