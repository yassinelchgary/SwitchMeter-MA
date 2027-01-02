"""Corpus ingestion and batch analysis.

The Reddit export used in this study is a *merged* CSV in which every row is a
``(tag, text)`` pair: ``title`` starts a new thread, ``post`` is the submission
body, and any other tag is a comment id. Plain ``body``/``comment`` CSVs are also
supported.

Duplicate comments are detected and reported rather than silently analysed twice;
the pre-1.0 pipeline never checked, which inflates the token counts whenever an
export is concatenated.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

TEXT_COLUMNS = ("body", "comment", "text", "comment_text", "content")


@dataclass(frozen=True)
class Record:
    id: str
    post_number: int
    post_title: str
    item_type: str
    text: str


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def parse_reddit_csv(source) -> Tuple[List[Record], Dict[str, object]]:
    """Parse a merged or plain Reddit CSV; return records and ingestion stats."""
    stats: Dict[str, object] = {"format": "unknown", "duplicates": 0}
    need_close = False

    if isinstance(source, (bytes, bytearray)):
        stream = io.TextIOWrapper(io.BytesIO(source), encoding="utf-8-sig", errors="replace")
        need_close = True
    elif isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.exists():
            raw = path.read_bytes()
            stats["sha256"] = sha256_bytes(raw)
            stats["bytes"] = len(raw)
            stream = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", errors="replace")
            need_close = True
        else:
            stream = io.StringIO(str(source))
    elif hasattr(source, "read"):
        payload = source.read()
        if isinstance(payload, bytes):
            stats["sha256"] = sha256_bytes(payload)
            stream = io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", errors="replace")
        else:
            stream = io.StringIO(payload)
    else:
        raise TypeError(f"Unsupported corpus source: {type(source)!r}")

    try:
        position = stream.tell() if hasattr(stream, "tell") else 0
        head = [stream.readline() for _ in range(10)]
        if hasattr(stream, "seek"):
            stream.seek(position)
        merged = any(
            line.strip().lstrip("\ufeff").startswith(("title,", "title;", "title\t"))
            for line in head
        )
        if merged:
            stats["format"] = "merged_tagged"
            records = _parse_merged(stream, stats)
        else:
            stats["format"] = "columnar"
            records = _parse_columnar(stream, stats)
    finally:
        if need_close:
            stream.close()

    seen = set()
    duplicates = 0
    for record in records:
        fingerprint = (record.item_type, record.text.strip().lower())
        if fingerprint in seen:
            duplicates += 1
        else:
            seen.add(fingerprint)
    stats["duplicates"] = duplicates
    stats["records"] = len(records)
    stats["unique_records"] = len(seen)
    return records, stats


def _parse_merged(stream, stats: Dict[str, object]) -> List[Record]:
    records: List[Record] = []
    post_index = 0
    title = ""
    for row in csv.reader(stream):
        if not row or not any(cell.strip() for cell in row):
            continue
        tag = row[0].strip().lstrip("\ufeff")
        value = row[1].strip() if len(row) > 1 else ""
        if not value:
            continue
        if tag == "title":
            post_index += 1
            title = value
            records.append(Record(f"p{post_index}_title", post_index, title, "title", value))
        elif tag == "post":
            records.append(Record(f"p{post_index}_post", post_index, title, "post", value))
        else:
            records.append(Record(f"p{post_index}_c{tag}", post_index, title, "comment", value))
    stats["posts"] = post_index
    return records


def _parse_dataframe(frame: pd.DataFrame, stats: Dict[str, object]) -> List[Record]:
    if frame.empty:
        return []
    text_column = next((column for column in TEXT_COLUMNS if column in frame.columns), frame.columns[0])
    post_id_map: Dict[str, int] = {}
    post_titles: Dict[str, str] = {}
    if "post_id" in frame.columns:
        for raw_pid in frame["post_id"].dropna():
            pid = str(raw_pid).strip()
            if pid and pid not in post_id_map:
                digits = "".join(ch for ch in pid if ch.isdigit())
                post_id_map[pid] = int(digits) if digits else len(post_id_map) + 1
        if "type" in frame.columns:
            for _, row in frame.iterrows():
                if str(row.get("type", "")).strip().lower() == "title":
                    pid = str(row.get("post_id", "")).strip()
                    val = row[text_column]
                    if pid and pd.notna(val) and pid not in post_titles:
                        post_titles[pid] = str(val).strip()
    records: List[Record] = []
    for index, row in frame.iterrows():
        value = row[text_column]
        if pd.isna(value):
            continue
        text = str(value).strip()
        if not text or text.lower() == "nan":
            continue
        pid_raw = str(row["post_id"]).strip() if "post_id" in frame.columns and pd.notna(row["post_id"]) else ""
        if "post_number" in frame.columns and pd.notna(row["post_number"]):
            post_number = int(row["post_number"])
        elif pid_raw and pid_raw in post_id_map:
            post_number = post_id_map[pid_raw]
        else:
            post_number = 1
        if "post_title" in frame.columns and pd.notna(row["post_title"]):
            title = str(row["post_title"])
        elif "title" in frame.columns and pd.notna(row["title"]):
            title = str(row["title"])
        elif pid_raw and pid_raw in post_titles:
            title = post_titles[pid_raw]
        else:
            title = ""
        item_type = str(row["type"]).strip().lower() if "type" in frame.columns and pd.notna(row["type"]) else "comment"
        if not item_type or item_type == "nan":
            item_type = "comment"
        records.append(
            Record(
                id=str(row.get("id", f"item_{index + 1}")),
                post_number=post_number,
                post_title=title,
                item_type=item_type,
                text=text,
            )
        )
    stats["posts"] = len({record.post_number for record in records})
    return records


def _parse_columnar(stream, stats: Dict[str, object]) -> List[Record]:
    frame = pd.read_csv(stream)
    return _parse_dataframe(frame, stats)


def parse_corpus(source) -> Tuple[List[Record], Dict[str, object]]:
    """Parse a .csv, .xlsx/.xls, or .txt corpus file into Records."""
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            raw = path.read_bytes()
            stats: Dict[str, object] = {
                "format": "excel",
                "sha256": sha256_bytes(raw),
                "bytes": len(raw),
                "duplicates": 0,
            }
            frame = pd.read_excel(path)
            records = _parse_dataframe(frame, stats)
            seen = set()
            duplicates = 0
            for record in records:
                fp = (record.item_type, record.text.strip().lower())
                if fp in seen:
                    duplicates += 1
                else:
                    seen.add(fp)
            stats["duplicates"] = duplicates
            stats["records"] = len(records)
            stats["unique_records"] = len(seen)
            return records, stats
        if suffix == ".txt":
            raw = path.read_bytes()
            stats = {
                "format": "plain_text",
                "sha256": sha256_bytes(raw),
                "bytes": len(raw),
                "duplicates": 0,
                "posts": 1,
            }
            lines = [line.strip() for line in raw.decode("utf-8-sig", errors="replace").splitlines() if line.strip()]
            records = [
                Record(id=f"line_{idx}", post_number=1, post_title=path.stem, item_type="text", text=line)
                for idx, line in enumerate(lines, start=1)
            ]
            seen = set()
            duplicates = 0
            for record in records:
                fp = (record.item_type, record.text.strip().lower())
                if fp in seen:
                    duplicates += 1
                else:
                    seen.add(fp)
            stats["duplicates"] = duplicates
            stats["records"] = len(records)
            stats["unique_records"] = len(seen)
            return records, stats
    return parse_reddit_csv(source)


def analyze_records(analyzer, records: Iterable[Record], progress_every: int = 500,
                    verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Run the analyzer over records and return summary, token and thread frames."""
    summary_rows: List[Dict[str, object]] = []
    token_rows: List[Dict[str, object]] = []

    record_list = list(records)
    iterator = record_list
    used_tqdm = False
    if verbose and record_list:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(record_list, desc="Analysing corpus", unit="item")
            used_tqdm = True
        except ImportError:
            used_tqdm = False

    for index, record in enumerate(iterator):
        metrics = analyzer.analyze_post(record.text)
        if metrics.n_tokens == 0:
            continue
        summary_rows.append(
            metrics.to_row(
                item_id=record.id,
                post_number=record.post_number,
                post_title=record.post_title,
                item_type=record.item_type,
            )
        )
        summary_rows[-1]["comment_text"] = record.text
        for evidence in metrics.evidences:
            token_rows.append(
                {
                    "item_id": record.id,
                    "post_number": record.post_number,
                    "token": evidence.token,
                    "language": evidence.language,
                    "script": evidence.script,
                    "category": evidence.category,
                    "tier": evidence.tier,
                    "rule": evidence.rule,
                    "source": evidence.source,
                }
            )
        if verbose and not used_tqdm and progress_every and (index + 1) % progress_every == 0:
            print(f"  analysed {index + 1:,} records ...")

    summary = pd.DataFrame(summary_rows)
    tokens = pd.DataFrame(token_rows)
    threads = None
    if not summary.empty and "post_number" in summary.columns:
        aggregations = {
            "Comments_Count": ("item_id", "count"),
            "Word_Tokens": ("Word_Tokens", "sum"),
            "Mean_Evidence_Tier": ("Mean_Evidence_Tier", "mean"),
            "Mean_Switch_Density": ("Switch_Density_pct", "mean"),
            "Share_Code_Meshed": ("Is_Code_Meshed", "mean"),
            "Mean_M_Index": ("M_Index", "mean"),
            "Mean_TDI": ("TDI", "mean"),
        }
        for language in ("English", "Moroccan_Arabic", "Arabic", "Amazigh", "French", "Spanish", "Italian"):
            aggregations[f"{language}_pct"] = (f"{language}_pct", "mean")
        threads = (
            summary.groupby(["post_number", "post_title"])
            .agg(**aggregations)
            .reset_index()
            .sort_values("post_number")
        )
    return summary, tokens, threads
