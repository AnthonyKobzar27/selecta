"""
dataset.py
----------
Loads all pair_*.json files, runs the pipeline to get anomaly labels,
and extracts per-graph (node + graph-level) features for GNN training.

Label: 1 if any anomaly detected in the t1→t2 transition, else 0.
Features come from the t1 snapshot only — we predict the future from current state.

Node features (dim=14):
  0-3  protocol hash encoding (4 dims)
  4    ABR flag
  5    ASBR flag
  6    area count normalized
  7    degree normalized by max-degree
  8    log1p(degree) / 5
  9    clustering coefficient
  10   is articulation point
  11   avg neighbor degree normalized
  12   edge cost mean in neighborhood (normalized)
  13   is low-degree node (deg <= 2)

Graph-level features (dim=13):
  0    n_nodes / 50
  1    n_edges / 200
  2    graph density
  3    avg_degree / 20
  4    max_degree / 50
  5    degree_std / 10
  6    log1p(mean_edge_cost) / 10
  7    log1p(std_edge_cost) / 10
  8    log1p(max_edge_cost) / 10
  9    n_bridges / n_nodes
  10   n_articulation_points / n_nodes
  11   n_components / n_nodes
  12   fraction of low-degree nodes (deg <= 2)
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import networkx as nx

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline import (
    parse_snapshot,
    run_pipeline,
    get_all_edges,
    build_undirected_adj,
)

NODE_FEAT_DIM = 14
GRAPH_FEAT_DIM = 13


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def _build_nx(g) -> nx.Graph:
    G = nx.Graph()
    adj = build_undirected_adj(g)
    for u, nbrs in adj.items():
        for v in nbrs:
            G.add_edge(u, v)
    return G


def _node_neighbor_cost_mean(g, nid: str, G: nx.Graph) -> float:
    """Mean cost of edges incident to nid, normalized."""
    costs = []
    for e in get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        tgt = g.ip_to_node.get(e.target, e.target)
        if src == nid or tgt == nid:
            costs.append(e.cost)
    if not costs:
        return 0.0
    return float(np.log1p(np.mean(costs)) / 10.0)


def extract_node_features(g, G: nx.Graph) -> tuple[np.ndarray, list[str]]:
    """Returns (N, NODE_FEAT_DIM) float32 matrix and ordered node_id list."""
    nodes = sorted(g.nodes.keys())
    n = len(nodes)
    if n == 0:
        return np.zeros((1, NODE_FEAT_DIM), dtype=np.float32), []

    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1

    try:
        clust = nx.clustering(G)
    except Exception:
        clust = {nd: 0.0 for nd in nodes}

    try:
        aps = set(nx.articulation_points(G))
    except Exception:
        aps = set()

    X = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    for i, nid in enumerate(nodes):
        node = g.nodes[nid]

        # Protocol hash encoding (4 dims)
        for j, p in enumerate(sorted(node.protocol)[:4]):
            X[i, j] = (hash(p) % 997) / 997.0

        X[i, 4] = float(node.abr)
        X[i, 5] = float(node.asbr)
        X[i, 6] = min(len(node.areas), 5) / 5.0

        deg = degrees.get(nid, 0)
        X[i, 7] = deg / max(max_deg, 1)
        X[i, 8] = float(np.log1p(deg)) / 5.0
        X[i, 9] = float(clust.get(nid, 0.0))
        X[i, 10] = 1.0 if nid in aps else 0.0

        nbr_degs = [degrees.get(v, 0) for v in G.neighbors(nid)]
        X[i, 11] = (np.mean(nbr_degs) / max(max_deg, 1)) if nbr_degs else 0.0
        X[i, 12] = _node_neighbor_cost_mean(g, nid, G)
        X[i, 13] = 1.0 if deg <= 2 else 0.0

    return X, nodes


def extract_graph_features(g, G: nx.Graph) -> np.ndarray:
    """Returns (GRAPH_FEAT_DIM,) float32 vector from t1 graph alone."""
    n = G.number_of_nodes()
    e = G.number_of_edges()
    density = (2 * e) / (n * (n - 1)) if n > 1 else 0.0

    degrees = [d for _, d in G.degree()]
    avg_deg = float(np.mean(degrees)) if degrees else 0.0
    max_deg = float(max(degrees)) if degrees else 0.0
    std_deg = float(np.std(degrees)) if degrees else 0.0

    all_edges = get_all_edges(g)
    costs = [edge.cost for edge in all_edges] if all_edges else [0]
    mean_cost = float(np.mean(costs))
    std_cost = float(np.std(costs))
    max_cost = float(max(costs))

    # Bridge count (handle disconnected graphs)
    n_bridges = 0
    try:
        n_bridges = len(list(nx.bridges(G)))
    except Exception:
        pass

    n_aps = 0
    try:
        n_aps = len(list(nx.articulation_points(G)))
    except Exception:
        pass

    n_components = nx.number_connected_components(G) if n > 0 else 1
    low_deg_frac = sum(1 for d in degrees if d <= 2) / max(n, 1)

    return np.array([
        n / 50.0,
        e / 200.0,
        density,
        avg_deg / 20.0,
        max_deg / 50.0,
        std_deg / 10.0,
        float(np.log1p(mean_cost)) / 10.0,
        float(np.log1p(std_cost)) / 10.0,
        float(np.log1p(max_cost)) / 10.0,
        n_bridges / max(n, 1),
        n_aps / max(n, 1),
        n_components / max(n, 1),
        low_deg_frac,
    ], dtype=np.float32)


def build_normalized_adj(G: nx.Graph, node_ids: list[str]) -> np.ndarray:
    """Symmetric normalized adjacency A_hat = D^-0.5 (A+I) D^-0.5."""
    n = len(node_ids)
    if n == 0:
        return np.zeros((1, 1), dtype=np.float32)
    idx = {nid: i for i, nid in enumerate(node_ids)}
    A = np.eye(n, dtype=np.float32)
    for u, v in G.edges():
        i, j = idx.get(u), idx.get(v)
        if i is not None and j is not None:
            A[i, j] = 1.0
            A[j, i] = 1.0
    deg = A.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, deg ** -0.5, 0.0)
    return (d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────────────────────────────────────────

def _ts_from_raw(records: list) -> float:
    for r in records:
        ts = r.get("timestamp")
        if ts:
            try:
                return float(ts)
            except (TypeError, ValueError):
                pass
    return 0.0


def build_dataset(
    pairs_dir: Path,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """
    Returns a list of sample dicts, sorted by t1 timestamp:
        {ts, fname, label, anomaly_types, X, A_hat, graph_feats}
    """
    files = sorted(
        f for f in pairs_dir.iterdir()
        if f.suffix == ".json" and f.stem.startswith("pair_")
    )

    samples = []
    n_skipped = 0
    for i, fpath in enumerate(files):
        if verbose and (i + 1) % 50 == 0:
            print(f"  processing {i+1}/{len(files)}", end="\r", flush=True)
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)

            t1_raw, t2_raw = data["t1"], data["t2"]
            ts = _ts_from_raw(t1_raw)

            # Run pipeline to get anomaly labels
            output, g1, g2, nd, ed = run_pipeline(t1_raw, t2_raw)
            anomalies = output.get("flagged_anomalies", [])
            label = int(len(anomalies) > 0)
            anomaly_types = [a["type"] for a in anomalies]

            # Build NetworkX from t1
            G1 = _build_nx(g1)
            if G1.number_of_nodes() == 0:
                n_skipped += 1
                continue

            X, node_ids = extract_node_features(g1, G1)
            A_hat = build_normalized_adj(G1, node_ids)
            gf = extract_graph_features(g1, G1)

            samples.append({
                "fname":         fpath.name,
                "ts":            ts,
                "label":         label,
                "anomaly_types": anomaly_types,
                "n_anomalies":   len(anomalies),
                "X":             X,       # (N, 14) float32
                "A_hat":         A_hat,   # (N, N) float32
                "graph_feats":   gf,      # (13,) float32
            })
        except Exception as e:
            n_skipped += 1
            if verbose:
                print(f"\n  skip {fpath.name}: {e}")

    if verbose:
        print()

    samples.sort(key=lambda s: s["ts"])

    pos = sum(s["label"] for s in samples)
    if verbose:
        print(f"Dataset: {len(samples)} samples ({n_skipped} skipped)")
        print(f"  Label distribution: positive={pos} ({pos/len(samples):.0%}), "
              f"negative={len(samples)-pos} ({(len(samples)-pos)/len(samples):.0%})")

    return samples


def temporal_split(
    samples: list[dict],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[list, list, list]:
    """Temporal split: earliest pairs → train, then val, then test."""
    n = len(samples)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = samples[:n_train]
    val = samples[n_train: n_train + n_val]
    test = samples[n_train + n_val:]
    return train, val, test
