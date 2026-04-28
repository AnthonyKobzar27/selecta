"""
change_extractor.py
-------------------
Extracts per-entity training samples and inference-time change events from
consecutive snapshot pairs.

Training task: for every node and edge present in snapshot t1, predict
whether it will be gone by t2. Labels come directly from the data — no
hand-coded rules.

    label = 1.0   entity was removed between t1 and t2
    label = 0.0   entity survived into t2

This gives two clean sample types:
    NodeSample  — one per node in t1
    EdgeSample  — one per edge in t1

At inference time, `extract_scored_diff` takes a scored snapshot (each entity
has a predicted removal probability from the model) and a fresh t2, and returns
only the entities that actually changed — with their model-predicted score as
the significance value.

No anomaly pipeline. No hand-coded significance thresholds.
"""
from __future__ import annotations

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
    get_all_edges,
    build_undirected_adj,
    find_bridges,
    find_articulation_points,
    compute_diff,
)

# ─── Dims ────────────────────────────────────────────────────────────────────

NODE_FEAT_DIM  = 14
EDGE_FEAT_DIM  = 8
N_CHANGE_TYPES = 10    # kept for inference-time event tagging


# ─── NetworkX helper ─────────────────────────────────────────────────────────

def _build_nx(g) -> nx.Graph:
    G = nx.Graph()
    for e in get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        dst = g.ip_to_node.get(e.target, e.target)
        if src != dst:
            G.add_edge(src, dst)
    return G


# ─── Node feature extraction (14-dim) ────────────────────────────────────────
#
#  All features are derived from the graph structure at the snapshot time.
#  Nothing is hand-coded as "high risk" or "low risk".
#
#  0–3   protocol hash encoding (4 dims)
#  4     ABR flag
#  5     ASBR flag
#  6     area count  (normalized)
#  7     degree      (normalized by max degree)
#  8     log1p(degree) / 5
#  9     clustering coefficient
#  10    is articulation point
#  11    avg neighbor degree (normalized)
#  12    mean edge cost in neighborhood (log-normalized)
#  13    fraction of neighbors that are also articulation points

def extract_node_feat(g, nid: str, G: nx.Graph, aps: set) -> np.ndarray:
    x = np.zeros(NODE_FEAT_DIM, dtype=np.float32)
    node = g.nodes.get(nid)
    if node is None:
        return x

    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1

    try:
        clust = nx.clustering(G)
    except Exception:
        clust = {}

    for j, p in enumerate(sorted(node.protocol)[:4]):
        x[j] = (hash(p) % 997) / 997.0

    x[4] = float(node.abr)
    x[5] = float(node.asbr)
    x[6] = min(len(node.areas), 5) / 5.0

    deg = degrees.get(nid, 0)
    x[7] = deg / max(max_deg, 1)
    x[8] = float(np.log1p(deg)) / 5.0
    x[9] = float(clust.get(nid, 0.0))
    x[10] = 1.0 if nid in aps else 0.0

    try:
        nbrs = list(G.neighbors(nid))
    except Exception:
        nbrs = []
    nbr_degs = [degrees.get(v, 0) for v in nbrs]
    x[11] = (float(np.mean(nbr_degs)) / max(max_deg, 1)) if nbr_degs else 0.0

    costs = []
    for e in get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        tgt = g.ip_to_node.get(e.target, e.target)
        if src == nid or tgt == nid:
            costs.append(e.cost)
    x[12] = float(np.log1p(np.mean(costs)) / 10.0) if costs else 0.0

    # fraction of neighbors that are also articulation points
    x[13] = (sum(1 for v in nbrs if v in aps) / max(len(nbrs), 1)) if nbrs else 0.0

    return x


# ─── Edge feature extraction (8-dim) ─────────────────────────────────────────
#
#  Features describe the structural role of the edge in t1.
#  All derived from the graph — no hard-coded importance values.
#
#  0   is_bridge (0/1)
#  1   src is articulation point (0/1)
#  2   dst is articulation point (0/1)
#  3   log1p(src_degree) / 5
#  4   log1p(dst_degree) / 5
#  5   log1p(cost) / 10
#  6   shared OSPF area fraction (src ∩ dst areas / src ∪ dst areas)
#  7   cross-protocol flag (src and dst run different protocols)

def extract_edge_feat(
    src: str,
    dst: str,
    g,
    bridges_set: set,
    aps_set: set,
    adj: dict,
    cost: float = 0.0,
) -> np.ndarray:
    f = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)

    f[0] = 1.0 if (min(src, dst), max(src, dst)) in bridges_set else 0.0
    f[1] = 1.0 if src in aps_set else 0.0
    f[2] = 1.0 if dst in aps_set else 0.0

    src_deg = len(adj.get(src, set()))
    dst_deg = len(adj.get(dst, set()))
    f[3] = float(np.log1p(src_deg)) / 5.0
    f[4] = float(np.log1p(dst_deg)) / 5.0
    f[5] = float(np.log1p(cost)) / 10.0

    src_node = g.nodes.get(src)
    dst_node = g.nodes.get(dst)
    if src_node and dst_node:
        union = src_node.areas | dst_node.areas
        inter = src_node.areas & dst_node.areas
        f[6] = len(inter) / max(len(union), 1)
        f[7] = 1.0 if src_node.protocol != dst_node.protocol else 0.0

    return f


# ─── Structural context ───────────────────────────────────────────────────────

def _structural_context(g):
    """Returns (adj, bridges_set, aps_set, G_nx) for a snapshot."""
    adj = build_undirected_adj(g)
    bridges_set = {(min(a, b), max(a, b)) for a, b in find_bridges(adj)}
    aps_set = find_articulation_points(adj)
    G_nx = _build_nx(g)
    return adj, bridges_set, aps_set, G_nx


# ─── Training sample extraction ───────────────────────────────────────────────

def extract_entity_samples(
    t1_raw: list,
    t2_raw: list,
    timestamp: float = 0.0,
) -> tuple[list[dict], list[dict]]:
    """
    For every node and edge present in t1, compute structural features and
    assign a binary label: 1.0 if the entity is gone in t2, 0.0 if it survived.

    Returns:
        node_samples : list of dicts — one per node in t1
        edge_samples : list of dicts — one per edge in t1

    Each node sample:
        node_id, timestamp, feat (14,), label (float 0/1)

    Each edge sample:
        edge_id, src_id, dst_id, timestamp, feat (8,), label (float 0/1)
    """
    g1 = parse_snapshot(t1_raw)
    g2 = parse_snapshot(t2_raw)

    adj1, bridges1, aps1, G1 = _structural_context(g1)

    # Which nodes / edges survive into t2?
    nodes_t2 = set(g2.nodes.keys())
    edges_t2_keys = set(g2.edges_by_oid.keys()) if g2.edges_by_oid else set(g2.edges_by_src_tgt.keys())

    # ── Node samples ──────────────────────────────────────────────────────────
    node_samples: list[dict] = []
    for nid in g1.nodes:
        feat = extract_node_feat(g1, nid, G1, aps1)
        label = 0.0 if nid in nodes_t2 else 1.0
        node_samples.append({
            "node_id":   nid,
            "timestamp": timestamp,
            "feat":      feat,
            "label":     label,
        })

    # ── Edge samples ──────────────────────────────────────────────────────────
    edge_samples: list[dict] = []
    edges_t1 = g1.edges_by_oid if g1.edges_by_oid else g1.edges_by_src_tgt
    for key, edge in edges_t1.items():
        src = g1.ip_to_node.get(edge.source, edge.source)
        dst = g1.ip_to_node.get(edge.target, edge.target)
        feat = extract_edge_feat(src, dst, g1, bridges1, aps1, adj1, cost=float(edge.cost))
        label = 0.0 if key in edges_t2_keys else 1.0
        edge_samples.append({
            "edge_id":   str(key),
            "src_id":    src,
            "dst_id":    dst,
            "timestamp": timestamp,
            "feat":      feat,
            "label":     label,
        })

    return node_samples, edge_samples


# ─── Inference-time: score the diff ──────────────────────────────────────────

# Change type tags — used only for display / LLM formatting, not for scoring.
CHANGE_TYPES = [
    "edge_removed", "edge_added", "edge_cost_increase", "edge_cost_decrease",
    "node_down", "node_up", "protocol_changed", "area_change",
    "abr_status_changed", "asbr_status_changed",
]


def extract_scored_diff(
    t1_raw: list,
    t2_raw: list,
    node_scores: dict[str, float],
    edge_scores: dict[str, float],
    timestamp: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Given pre-computed removal probability scores for each entity at t1
    (output of the model on the t1 snapshot), and the actual t2 snapshot,
    return only the entities that DID change — with their model score as
    the significance value.

    Args:
        node_scores : {node_id: P(removed)} from model run on t1
        edge_scores : {edge_id: P(removed)} from model run on t1

    Returns:
        list of change event dicts, sorted descending by score:
            {entity_id, entity_type, change_type, score, src_id, dst_id,
             is_bridge, is_ap, timestamp, feat}
    """
    g1 = parse_snapshot(t1_raw)
    g2 = parse_snapshot(t2_raw)
    nd, ed = compute_diff(g1, g2)

    adj1, bridges1, aps1, G1 = _structural_context(g1)

    events: list[dict] = []

    # Nodes removed
    for node in nd.removed:
        nid = node.id
        score = node_scores.get(nid, 0.0)
        feat = extract_node_feat(g1, nid, G1, aps1)
        events.append({
            "entity_id":   nid,
            "entity_type": "node",
            "change_type": "node_down",
            "score":       score,
            "src_id":      nid,
            "dst_id":      nid,
            "is_bridge":   False,
            "is_ap":       nid in aps1,
            "timestamp":   timestamp,
            "feat":        feat,
        })

    # Nodes added
    adj2, bridges2, aps2, G2 = _structural_context(g2)
    for node in nd.added:
        nid = node.id
        feat = extract_node_feat(g2, nid, G2, aps2)
        events.append({
            "entity_id":   nid,
            "entity_type": "node",
            "change_type": "node_up",
            "score":       0.0,  # additions have no pre-change score
            "src_id":      nid,
            "dst_id":      nid,
            "is_bridge":   False,
            "is_ap":       False,
            "timestamp":   timestamp,
            "feat":        feat,
        })

    # Edges removed
    edges_t1 = g1.edges_by_oid if g1.edges_by_oid else g1.edges_by_src_tgt
    for key, edge in edges_t1.items():
        if key not in (g2.edges_by_oid if g2.edges_by_oid else g2.edges_by_src_tgt):
            src = g1.ip_to_node.get(edge.source, edge.source)
            dst = g1.ip_to_node.get(edge.target, edge.target)
            score = edge_scores.get(str(key), 0.0)
            is_bridge = (min(src, dst), max(src, dst)) in bridges1
            feat = extract_edge_feat(src, dst, g1, bridges1, aps1, adj1, cost=float(edge.cost))
            events.append({
                "entity_id":   f"{src}::{dst}",
                "entity_type": "edge",
                "change_type": "edge_removed",
                "score":       score,
                "src_id":      src,
                "dst_id":      dst,
                "is_bridge":   is_bridge,
                "is_ap":       src in aps1 or dst in aps1,
                "timestamp":   timestamp,
                "feat":        feat,
            })

    # Edge cost changes
    for pc in nd.modified if hasattr(nd, 'modified') else []:
        pass  # node property changes — tag but don't score (no pre-change edge score)
    for pc in ed.modified:
        if pc.property_name != "cost":
            continue
        edge = edges_t1.get(pc.entity_id)
        if edge is None:
            continue
        src = g1.ip_to_node.get(edge.source, edge.source)
        dst = g1.ip_to_node.get(edge.target, edge.target)
        score = edge_scores.get(str(pc.entity_id), 0.0)
        ct = "edge_cost_increase" if pc.new_value > pc.old_value else "edge_cost_decrease"
        feat = extract_edge_feat(src, dst, g1, bridges1, aps1, adj1, cost=float(pc.old_value))
        events.append({
            "entity_id":   f"{src}::{dst}",
            "entity_type": "edge",
            "change_type": ct,
            "score":       score,
            "src_id":      src,
            "dst_id":      dst,
            "is_bridge":   (min(src, dst), max(src, dst)) in bridges1,
            "is_ap":       src in aps1 or dst in aps1,
            "timestamp":   timestamp,
            "feat":        feat,
            "cost_before": pc.old_value,
            "cost_after":  pc.new_value,
        })

    events.sort(key=lambda e: e["score"], reverse=True)
    return events
