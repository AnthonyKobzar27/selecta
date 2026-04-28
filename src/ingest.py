"""
Log data ingestion for JSON log-table query responses and paired text summaries.

Layout (input + summary in separate dirs):
  data/<source>/log_sample_*.json     <- meta + data (log records)
  summaries/<source>/*_summary.json   <- summary text (match by stem + _summary.json)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
SUMMARIES_ROOT = PROJECT_ROOT / "summaries"
SOURCE_DIRS = ["log_samples_source_01", "log_samples_source_02", "log_samples_source_03"]


@dataclass
class LogPair:
    """One input/output pair: log-table response + its text summary."""

    source: str
    input_path: Path
    summary_path: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    @property
    def num_records(self) -> int:
        return len(self.records)

    def record_fields(self) -> set[str]:
        """Set of field names present across all records."""
        out: set[str] = set()
        for r in self.records:
            out.update(r.keys())
        return out


def _read_json(path: Path) -> dict[str, Any] | list[Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _input_paths(data_root: Path, source: str) -> list[Path]:
    """JSON files directly under data/<source>/ (exclude *_summary.json)."""
    source_dir = data_root / source
    if not source_dir.is_dir():
        return []
    return sorted(p for p in source_dir.glob("*.json") if not p.name.endswith("_summary.json"))


def _summary_path_for_input(summaries_root: Path, source: str, input_path: Path) -> Path:
    """Corresponding summary file: stem + _summary.json under summaries/<source>/."""
    return summaries_root / source / f"{input_path.stem}_summary.json"


def load_single_pair(
    data_root: Path,
    summaries_root: Path,
    source: str,
    input_path: Path,
    *,
    require_summary: bool = True,
) -> LogPair | None:
    """Load one input JSON and its summary file (if present)."""
    if not input_path.is_file():
        return None

    raw = _read_json(input_path)
    if not isinstance(raw, dict):
        return None
    meta = raw.get("meta") or {}
    records = raw.get("data")
    if records is None:
        records = []
    if not isinstance(records, list):
        records = []

    summary_path = _summary_path_for_input(summaries_root, source, input_path)
    summary = ""
    if summary_path.is_file():
        summary_raw = _read_json(summary_path)
        if isinstance(summary_raw, dict) and "summary" in summary_raw:
            s = summary_raw["summary"]
            summary = s if isinstance(s, str) else (str(s) if s is not None else "")
    if require_summary and not summary:
        return None

    return LogPair(
        source=source,
        input_path=input_path,
        summary_path=summary_path if summary_path.is_file() else None,
        meta=meta,
        records=records,
        summary=summary,
    )


def load_log_pairs(
    data_root: Path | str | None = None,
    summaries_root: Path | str | None = None,
    sources: list[str] | None = None,
    *,
    require_summary: bool = True,
) -> list[LogPair]:
    """
    Load all input/summary pairs from data/ and summaries/.

    Args:
        data_root: Root for input JSON (default: project data/).
        summaries_root: Root for summary JSON (default: project summaries/).
        sources: Source dir names (default: log_samples_source_01, 02, 03).
        require_summary: If True, skip inputs with no matching summary file.

    Returns:
        List of LogPair in deterministic order.
    """
    if data_root is None:
        data_root = DATA_ROOT
    if summaries_root is None:
        summaries_root = SUMMARIES_ROOT
    data_root = Path(data_root)
    summaries_root = Path(summaries_root)
    if sources is None:
        sources = SOURCE_DIRS

    pairs: list[LogPair] = []
    for source in sources:
        for input_path in _input_paths(data_root, source):
            pair = load_single_pair(
                data_root, summaries_root, source, input_path,
                require_summary=require_summary,
            )
            if pair is not None:
                pairs.append(pair)
    return pairs


def load_all_sources(
    data_root: Path | str | None = None,
    summaries_root: Path | str | None = None,
    *,
    require_summary: bool = True,
) -> dict[str, list[LogPair]]:
    """
    Load pairs grouped by source name.

    Returns:
        Dict mapping source dir name -> list of LogPair.
    """
    pairs = load_log_pairs(
        data_root=data_root, summaries_root=summaries_root,
        require_summary=require_summary,
    )
    by_source: dict[str, list[LogPair]] = {}
    for p in pairs:
        by_source.setdefault(p.source, []).append(p)
    for key in by_source:
        by_source[key].sort(key=lambda x: x.input_path.name)
    return by_source


def iter_records(pairs: list[LogPair]) -> Iterator[tuple[LogPair, int, dict[str, Any]]]:
    """Yield (pair, record_index, record) for every log record."""
    for pair in pairs:
        for i, rec in enumerate(pair.records):
            yield pair, i, rec
