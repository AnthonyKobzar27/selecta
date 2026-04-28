"""
run_churn.py
------------
Timeseries churn analysis over all pair_*.json snapshots.

Two complementary views:
  1. Per-pair intra-churn   — sim(t1, t2) for each pair ordered by t1 timestamp.
                              Shows: how much the network changed each observed window.
  2. Cross-pair t2 sequence — sequential similarity between consecutive t2 snapshots
                              (sorted by timestamp).
                              Shows: how the network state drifts over calendar time.

Usage:
    python run_churn.py [--pairs-dir PATH] [--mode {both,intra,cross}]
                        [--max-pairs N] [--k-spectral K] [--no-plot]

Defaults to scanning ../data 2/synthetic_training_pairs/synthetic_pairs/.

Run from CHURN_ANALYSIS/ or the project root.
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup: allow imports from project root ─────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sequential_similarity import (
    graph_similarity,
    sequential_similarity,
    plot_results,
)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline → adjacency dict converter
# ─────────────────────────────────────────────────────────────────────────────

def _pipeline_graph_to_adj(g) -> dict:
    """Convert a pipeline.Graph to a plain {node: {neighbor: weight}} dict."""
    from pipeline import get_all_edges
    adj: dict = {nid: {} for nid in g.nodes}
    for e in get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        tgt = g.ip_to_node.get(e.target, e.target)
        if src in adj and tgt in adj:
            w = float(max(e.cost, 1))
            adj[src][tgt] = w
            adj[tgt][src] = w
    return adj


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _ts_from_raw(records: list) -> float:
    """Best-effort: return the first valid timestamp found in a snapshot."""
    for r in records:
        ts = r.get("timestamp")
        if ts:
            try:
                return float(ts)
            except (TypeError, ValueError):
                pass
    return 0.0


def load_pairs(pairs_dir: Path, max_pairs: int | None = None) -> list[dict]:
    """
    Load all pair_*.json files, returning records sorted by t1 timestamp.

    Each record: {fname, ts_t1, ts_t2, t1_raw, t2_raw, diff_summary}
    """
    from pipeline import parse_snapshot

    files = sorted(f for f in pairs_dir.iterdir()
                   if f.suffix == ".json" and f.stem.startswith("pair_"))
    if max_pairs:
        files = files[:max_pairs]

    records = []
    n_skipped = 0
    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            t1_raw = data["t1"]
            t2_raw = data["t2"]
            ts1 = _ts_from_raw(t1_raw)
            ts2 = _ts_from_raw(t2_raw)
            records.append({
                "fname":        fpath.name,
                "ts_t1":        ts1,
                "ts_t2":        ts2,
                "t1_raw":       t1_raw,
                "t2_raw":       t2_raw,
                "diff_summary": data.get("_diff_summary", {}),
            })
        except Exception as e:
            n_skipped += 1
            print(f"  skip {fpath.name}: {e}")

    records.sort(key=lambda r: r["ts_t1"])
    print(f"Loaded {len(records)} pairs ({n_skipped} skipped), sorted by t1 timestamp.")
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Analysis modes
# ─────────────────────────────────────────────────────────────────────────────

def run_intra_churn(
    records: list[dict],
    k_spectral: int = 10,
) -> pd.DataFrame:
    """
    Per-pair: compute sim(t1, t2) for each pair.
    Returns DataFrame with one row per pair, indexed by t1 timestamp.
    """
    from pipeline import parse_snapshot, compute_diff

    rows = []
    n = len(records)
    for i, rec in enumerate(records):
        if (i + 1) % 50 == 0 or i == n - 1:
            print(f"  intra: {i+1}/{n}", end="\r", flush=True)
        try:
            g1 = parse_snapshot(rec["t1_raw"])
            g2 = parse_snapshot(rec["t2_raw"])
            adj1 = _pipeline_graph_to_adj(g1)
            adj2 = _pipeline_graph_to_adj(g2)
            if not adj1 or not adj2:
                continue
            sim = graph_similarity(adj1, adj2, k_spectral=k_spectral)
            ds = rec["diff_summary"]
            rows.append({
                "fname":         rec["fname"],
                "ts_t1":         rec["ts_t1"],
                "ts_t2":         rec["ts_t2"],
                "date_t1":       _ts_to_str(rec["ts_t1"]),
                "timestep":      i + 1,
                "label":         f"t1→t2",
                "t1_nodes":      ds.get("t1_nodes", g1.node_count),
                "t1_edges":      ds.get("t1_edges", g1.edge_count),
                "nodes_added_ds": ds.get("nodes_added", 0),
                "nodes_deleted_ds": ds.get("nodes_deleted", 0),
                "edges_added_ds": ds.get("edges_added", 0),
                "edges_deleted_ds": ds.get("edges_deleted", 0),
                **sim,
            })
        except Exception as e:
            pass
    print()
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    rolling_mean = df["composite_score"].rolling(7, min_periods=1, center=True).mean()
    rolling_std  = df["composite_score"].rolling(7, min_periods=1, center=True).std().fillna(0)
    df["drift_flag"] = df["composite_score"] < (rolling_mean - 1.5 * rolling_std)
    return df


def run_cross_churn(
    records: list[dict],
    k_spectral: int = 10,
) -> pd.DataFrame:
    """
    Cross-pair: extract t2 snapshot from each pair (sorted by ts_t2),
    then compute sequential similarity between consecutive t2 states.
    """
    from pipeline import parse_snapshot

    records_by_t2 = sorted(records, key=lambda r: r["ts_t2"])
    graphs: list[dict] = []
    labels: list[str] = []
    dates: list[str] = []
    n = len(records_by_t2)
    print(f"  Building adjacency dicts from {n} t2 snapshots …")
    for i, rec in enumerate(records_by_t2):
        if (i + 1) % 50 == 0 or i == n - 1:
            print(f"  cross: {i+1}/{n}", end="\r", flush=True)
        try:
            g2 = parse_snapshot(rec["t2_raw"])
            adj2 = _pipeline_graph_to_adj(g2)
            if adj2:
                graphs.append(adj2)
                labels.append(_ts_to_str(rec["ts_t2"]))
                dates.append(_ts_to_str(rec["ts_t2"]))
        except Exception:
            pass
    print()

    if len(graphs) < 2:
        print("  Not enough graphs for cross-pair analysis.")
        return pd.DataFrame()

    print(f"  Computing sequential similarity across {len(graphs) - 1} transitions …")
    df = sequential_similarity(graphs, labels=labels, k_spectral=k_spectral)
    df["date"] = dates[1:]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ts_to_str(ts: float) -> str:
    if ts <= 0:
        return "unknown"
    try:
        return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def _print_table(df: pd.DataFrame, cols: list[str], header: str):
    print("\n" + "=" * 80)
    print(header)
    print("-" * 80)
    fmt_parts = []
    for c in cols:
        if c in ("timestep",):
            fmt_parts.append(f"{c:>10}")
        elif df[c].dtype == bool or c == "drift_flag":
            fmt_parts.append(f"{c:>7}")
        elif df[c].dtype == float:
            fmt_parts.append(f"{c:>12}")
        else:
            fmt_parts.append(f"{c:>22}")
    print("  ".join(fmt_parts))
    print("-" * 80)
    for _, row in df.iterrows():
        parts = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                parts.append(f"{v:>12.4f}")
            elif isinstance(v, bool) or c == "drift_flag":
                flag = "  ***" if v else "     "
                parts.append(f"{str(v):>7}{flag}")
            elif isinstance(v, int):
                parts.append(f"{v:>10}")
            else:
                parts.append(f"{str(v):>22}")
        print("  ".join(parts))
    print("=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Timeseries churn analysis over pair snapshots.")
    parser.add_argument("--pairs-dir", default=None,
                        help="Path to folder containing pair_*.json files.")
    parser.add_argument("--mode", choices=["both", "intra", "cross"], default="both",
                        help="Analysis mode (default: both)")
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Limit number of pairs loaded (for quick testing)")
    parser.add_argument("--k-spectral", type=int, default=8,
                        help="Spectral similarity truncation k (default: 8)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip plot generation")
    args = parser.parse_args()

    # Resolve pairs directory
    if args.pairs_dir:
        pairs_dir = Path(args.pairs_dir)
    else:
        default = _ROOT / "data 2" / "synthetic_training_pairs" / "synthetic_pairs"
        pairs_dir = default

    if not pairs_dir.is_dir():
        print(f"ERROR: pairs directory not found: {pairs_dir}")
        sys.exit(1)

    out_dir = _HERE / "output"
    out_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("CHURN ANALYSIS — Network Topology Timeseries")
    print(f"  pairs dir : {pairs_dir}")
    print(f"  mode      : {args.mode}")
    print(f"  k_spectral: {args.k_spectral}")
    print("=" * 70)

    print("\nLoading pairs …")
    records = load_pairs(pairs_dir, max_pairs=args.max_pairs)
    if not records:
        print("No valid pairs found.")
        sys.exit(1)

    date_range = (
        f"{_ts_to_str(records[0]['ts_t1'])} → {_ts_to_str(records[-1]['ts_t1'])}"
    )
    print(f"Date range: {date_range}  ({len(records)} pairs)")

    # ── Mode 1: Intra-pair churn ────────────────────────────────────────────
    if args.mode in ("both", "intra"):
        print(f"\n[1/2] Per-pair intra churn (sim t1→t2 for each of {len(records)} pairs) …")
        df_intra = run_intra_churn(records, k_spectral=args.k_spectral)

        if not df_intra.empty:
            csv_path = out_dir / "intra_churn.csv"
            df_intra.to_csv(csv_path, index=False)
            print(f"CSV saved → {csv_path}")

            display_cols = ["timestep", "date_t1", "composite_score", "node_jaccard",
                            "edge_jaccard", "degree_distribution_sim", "spectral_sim", "drift_flag"]
            _print_table(df_intra.head(30), display_cols, "Per-pair intra churn (first 30 pairs, sorted by t1 timestamp)")

            n_drift = df_intra["drift_flag"].sum()
            print(f"\nSummary — intra churn")
            print(f"  Pairs evaluated       : {len(df_intra)}")
            print(f"  Mean composite score  : {df_intra['composite_score'].mean():.4f}")
            print(f"  Min composite score   : {df_intra['composite_score'].min():.4f}  "
                  f"(pair: {df_intra.loc[df_intra['composite_score'].idxmin(), 'fname']})")
            print(f"  Max composite score   : {df_intra['composite_score'].max():.4f}  "
                  f"(pair: {df_intra.loc[df_intra['composite_score'].idxmax(), 'fname']})")
            print(f"  Drift events flagged  : {n_drift}")

            if not args.no_plot:
                png_path = out_dir / "intra_churn.png"
                x_dates = df_intra["date_t1"].tolist()
                plot_results(df_intra, save_path=png_path,
                             title_suffix="Per-pair intra churn (t1→t2)", x_dates=x_dates)
                print(f"Plot saved → {png_path}")

    # ── Mode 2: Cross-pair sequential churn ────────────────────────────────
    if args.mode in ("both", "cross"):
        print(f"\n[2/2] Cross-pair sequential churn ({len(records)} t2 snapshots) …")
        df_cross = run_cross_churn(records, k_spectral=args.k_spectral)

        if not df_cross.empty:
            csv_path = out_dir / "cross_churn.csv"
            df_cross.to_csv(csv_path, index=False)
            print(f"CSV saved → {csv_path}")

            display_cols = ["timestep", "composite_score", "node_jaccard",
                            "edge_jaccard", "degree_distribution_sim", "spectral_sim", "drift_flag"]
            _print_table(df_cross.head(30), display_cols, "Cross-pair sequential churn (first 30 transitions)")

            n_drift = df_cross["drift_flag"].sum()
            print(f"\nSummary — cross-pair churn")
            print(f"  Transitions evaluated : {len(df_cross)}")
            print(f"  Mean composite score  : {df_cross['composite_score'].mean():.4f}")
            print(f"  Min composite score   : {df_cross['composite_score'].min():.4f}  "
                  f"(at t={df_cross.loc[df_cross['composite_score'].idxmin(), 'timestep']})")
            print(f"  Max composite score   : {df_cross['composite_score'].max():.4f}  "
                  f"(at t={df_cross.loc[df_cross['composite_score'].idxmax(), 'timestep']})")
            print(f"  Drift events flagged  : {n_drift}")

            if not args.no_plot:
                png_path = out_dir / "cross_churn.png"
                x_dates = df_cross.get("date", pd.Series(dtype=str)).tolist()
                plot_results(df_cross, save_path=png_path,
                             title_suffix="Cross-pair sequential churn (t2 states over time)",
                             x_dates=x_dates if x_dates else None)
                print(f"Plot saved → {png_path}")

    print("\nDone. Outputs in:", out_dir)


if __name__ == "__main__":
    main()
