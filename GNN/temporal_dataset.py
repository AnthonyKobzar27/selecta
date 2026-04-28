"""
temporal_dataset.py
-------------------
Builds training sequences from consecutive snapshot pairs.

For every node and edge present in snapshot t1, we record:
  - structural features at t1
  - label = 1.0 if the entity is gone in t2, else 0.0

No hand-coded labels. The training signal is entirely what the data shows
actually happened — survival or removal.

Each sequence corresponds to one snapshot pair and contains:
  - node_samples : all nodes in t1 with survival labels
  - edge_samples : all edges in t1 with survival labels
  - timestamp    : t1 timestamp

Usage:
    from temporal_dataset import build_dataset, temporal_split
    seqs = build_dataset(pairs_dir)
    train, val, test = temporal_split(seqs)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from GNN.change_extractor import extract_entity_samples


# ─── Timestamp parsing ────────────────────────────────────────────────────────

def _ts_from_raw(records: list) -> float:
    for r in records:
        ts = r.get("timestamp") or r.get("snapshot_ts", {})
        if isinstance(ts, dict):
            ts = ts.get("$numberLong")
        if ts is not None:
            try:
                return float(ts)
            except (ValueError, TypeError):
                pass
    return 0.0


# ─── Dataset builder ─────────────────────────────────────────────────────────

def build_dataset(
    pairs_dir: Path,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """
    Load all pair_*.json files and extract entity-level samples.

    Returns a list of sequence dicts sorted by timestamp:
        {
          window_id    : str
          timestamp    : float
          node_samples : list[{node_id, timestamp, feat(14,), label}]
          edge_samples : list[{edge_id, src_id, dst_id, timestamp, feat(8,), label}]
          n_nodes      : int
          n_edges      : int
          n_removed_nodes : int
          n_removed_edges : int
        }
    """
    files = sorted(
        f for f in pairs_dir.iterdir()
        if f.suffix == ".json" and f.stem.startswith("pair_")
    )

    sequences: list[dict] = []
    n_skipped = 0

    for i, fpath in enumerate(files):
        if verbose and (i + 1) % 50 == 0:
            print(f"  processing {i+1}/{len(files)}", end="\r", flush=True)
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)

            t1_raw = data["t1"]
            t2_raw = data["t2"]
            ts = _ts_from_raw(t1_raw)

            node_samples, edge_samples = extract_entity_samples(t1_raw, t2_raw, timestamp=ts)

            if not node_samples and not edge_samples:
                n_skipped += 1
                continue

            sequences.append({
                "window_id":       fpath.stem,
                "timestamp":       ts,
                "node_samples":    node_samples,
                "edge_samples":    edge_samples,
                "n_nodes":         len(node_samples),
                "n_edges":         len(edge_samples),
                "n_removed_nodes": sum(1 for s in node_samples if s["label"] == 1.0),
                "n_removed_edges": sum(1 for s in edge_samples if s["label"] == 1.0),
            })

        except Exception as e:
            n_skipped += 1
            if verbose:
                print(f"\n  skip {fpath.name}: {e}")

    if verbose:
        print()

    sequences.sort(key=lambda s: s["timestamp"])

    if verbose and sequences:
        total_nodes = sum(s["n_nodes"] for s in sequences)
        total_edges = sum(s["n_edges"] for s in sequences)
        removed_nodes = sum(s["n_removed_nodes"] for s in sequences)
        removed_edges = sum(s["n_removed_edges"] for s in sequences)
        print(f"Dataset: {len(sequences)} sequences ({n_skipped} skipped)")
        print(f"  Nodes — total: {total_nodes:,}  removed: {removed_nodes:,} "
              f"({removed_nodes/max(total_nodes,1):.1%})")
        print(f"  Edges — total: {total_edges:,}  removed: {removed_edges:,} "
              f"({removed_edges/max(total_edges,1):.1%})")

    return sequences


def temporal_split(
    sequences: list[dict],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Chronological split — no shuffling across time boundaries."""
    n = len(sequences)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    return sequences[:n_train], sequences[n_train:n_train+n_val], sequences[n_train+n_val:]


# ─── Tensor conversion helpers ────────────────────────────────────────────────

def node_samples_to_tensors(samples: list[dict], device) -> tuple:
    """Returns (feats, labels) as tensors on device."""
    import torch
    feats  = torch.tensor(np.stack([s["feat"] for s in samples]), dtype=torch.float32, device=device)
    labels = torch.tensor([s["label"] for s in samples], dtype=torch.float32, device=device)
    return feats, labels


def edge_samples_to_tensors(samples: list[dict], device) -> tuple:
    """Returns (feats, labels) as tensors on device."""
    import torch
    feats  = torch.tensor(np.stack([s["feat"] for s in samples]), dtype=torch.float32, device=device)
    labels = torch.tensor([s["label"] for s in samples], dtype=torch.float32, device=device)
    return feats, labels
