"""Selector: log-table query response → text summary training data."""

from .ingest import load_log_pairs, load_all_sources, LogPair

__all__ = ["load_log_pairs", "load_all_sources", "LogPair"]
