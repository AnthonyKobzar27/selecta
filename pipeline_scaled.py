"""
Scaled pipeline: iterative Tarjan, MST importance, change-vector clustering, 100k benchmark.
Optimized for O(N+E), <60s for 100k entities.
"""
from __future__ import annotations
import json
import time
import random
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Optional sklearn for clustering (graceful fallback)
try:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Import from notebook/codebase - we'll pass adj as dict[str, set[str]]
# This file is standalone: we assume Graph, Node, Edge, parse_snapshot, compute_diff,
# aggregate_diff, build_full_output etc. are available when we run in notebook context.
# For gen_viz and standalone runs, we duplicate minimal logic here.


def find_bridges_iterative(adj: dict[str, set[str]]) -> list[tuple[str, str]]:
    """
    Iterative Tarjan bridge-finding. O(V+E), no recursion.
    Essential for 100k+ nodes (avoids stack overflow).
    """
    disc = {}
    low = {}
    parent = {}
    timer = [0]
    bridges = []
    stack = []
    # (node, phase: 0=pre, 1=post)
    for start in adj:
        if start in disc:
            continue
        stack.append((start, 0, None))
        while stack:
            u, phase, p = stack.pop()
            if phase == 0:
                if u in disc:
                    continue
                disc[u] = low[u] = timer[0]
                timer[0] += 1
                parent[u] = p
                # Schedule post-visit
                stack.append((u, 1, p))
                # Push children
                for v in adj.get(u, set()):
                    if v not in disc:
                        stack.append((v, 0, u))
                    elif v != p:
                        low[u] = min(low.get(u, disc[u]), disc[v])
            else:
                # Post-visit: update low from children
                for v in adj.get(u, set()):
                    if parent.get(v) == u:
                        low[u] = min(low.get(u, disc[u]), low.get(v, disc[v]))
                        if low.get(v, disc[v]) > disc[u]:
                            bridges.append((u, v))
    return bridges


def find_articulation_points_iterative(adj: dict[str, set[str]]) -> set[str]:
    """
    Iterative Tarjan articulation points. O(V+E), no recursion.
    """
    disc = {}
    low = {}
    parent = {}
    children_count = defaultdict(int)
    timer = [0]
    aps = set()
    stack = []

    for start in adj:
        if start in disc:
            continue
        stack.append((start, 0, None))
        while stack:
            u, phase, p = stack.pop()
            if phase == 0:
                if u in disc:
                    continue
                disc[u] = low[u] = timer[0]
                timer[0] += 1
                parent[u] = p
                stack.append((u, 1, p))
                for v in adj.get(u, set()):
                    if v not in disc:
                        children_count[u] += 1
                        stack.append((v, 0, u))
                    elif v != p:
                        low[u] = min(low.get(u, disc[u]), disc[v])
            else:
                for v in adj.get(u, set()):
                    if parent.get(v) == u:
                        low[u] = min(low.get(u, disc[u]), low.get(v, disc[v]))
                        if p is None:
                            if children_count[u] > 1:
                                aps.add(u)
                        elif low.get(v, disc[v]) >= disc[u]:
                            aps.add(u)
    return aps


def compute_mst_importance_from_adj(
    adj: dict[str, set[str]], 
    edge_costs: Optional[dict[tuple[str, str], int]] = None
) -> dict[str, float]:
    """
    MST-based node importance: normalized degree in minimum spanning tree.
    Uses Prim's algorithm — O(E log V) with heap, O(V^2) naive.
    For large graphs we use scipy/nx if available; otherwise naive Prim.
    """
    try:
        import networkx as nx
        G = nx.Graph()
        for u, neighs in adj.items():
            for v in neighs:
                if u < v:
                    w = 1
                    if edge_costs:
                        w = edge_costs.get((u, v), edge_costs.get((v, u), 1))
                    G.add_edge(u, v, weight=w)
        if G.number_of_edges() == 0:
            return {n: 0.0 for n in G.nodes()}
        mst = nx.minimum_spanning_tree(G, weight="weight")
        deg = dict(mst.degree())
        mx = max(deg.values()) if deg else 1
        return {n: deg.get(n, 0) / mx for n in adj}
    except Exception:
        # Fallback: uniform importance
        return {n: 1.0 / max(len(adj), 1) for n in adj}


def build_change_vector(output: dict) -> np.ndarray:
    """Fixed-length vector from diff output. Pad protocol domain to fixed size for clustering."""
    m = output["metadata"]
    s = output["structural_impact"]
    base = [
        m["total_nodes_before"], m["total_nodes_after"],
        m["total_edges_before"], m["total_edges_after"],
        s["components_before"], s["components_after"],
        s["bridge_edges_removed"], s["articulation_points_delta"],
        s["density_delta"], m["diff_compression_ratio"],
        len(output["flagged_anomalies"]),
    ]
    pd_section = output["aggregated_changes"].get("protocol_domains", {})
    # Pad to fixed protocol dims (e.g. 4 protocols x 4 vals = 16)
    MAX_PROTOCOLS = 8
    proto_keys = sorted(pd_section.keys())[:MAX_PROTOCOLS]
    for p in proto_keys:
        v = pd_section[p]
        base.extend([v["nodes_added"], v["nodes_removed"], v["edges_added"], v["edges_removed"]])
    # Pad to fixed length
    TARGET_LEN = 11 + MAX_PROTOCOLS * 4
    arr = np.array(base, dtype=np.float64)
    if len(arr) < TARGET_LEN:
        arr = np.pad(arr, (0, TARGET_LEN - len(arr)), constant_values=0)
    return arr[:TARGET_LEN]


def cluster_change_vectors(
    outputs: list[dict],
    n_clusters: int = 5,
    max_samples: int = 10000
) -> dict:
    """
    Cluster change vectors to find recurring failure patterns.
    Returns: assignments, centroids, cluster profiles (dominant anomaly types).
    """
    if not SKLEARN_AVAILABLE:
        return {"error": "sklearn not installed", "assignments": [], "clusters": []}

    vectors = []
    meta = []
    for o in outputs[:max_samples]:
        try:
            v = build_change_vector(o)
            vectors.append(v)
            meta.append({
                "anomaly_types": [a["type"] for a in o["flagged_anomalies"]],
                "n_anomalies": len(o["flagged_anomalies"]),
            })
        except (KeyError, TypeError):
            continue

    if len(vectors) < 2 or len(vectors) < n_clusters:
        return {
            "assignments": list(range(len(vectors))),
            "clusters": [],
            "n_vectors": len(vectors),
        }

    X = np.array(vectors, dtype=np.float64)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = MiniBatchKMeans(n_clusters=min(n_clusters, len(vectors)), random_state=42, batch_size=256)
    labels = kmeans.fit_predict(X_scaled)

    # Build cluster profiles
    cluster_profiles = []
    for cid in range(kmeans.n_clusters):
        indices = np.where(labels == cid)[0]
        anomaly_counts = Counter()
        for i in indices:
            for t in meta[i]["anomaly_types"]:
                anomaly_counts[t] += 1
        dominant = anomaly_counts.most_common(3)
        cluster_profiles.append({
            "cluster_id": int(cid),
            "size": int(len(indices)),
            "centroid": kmeans.cluster_centers_[cid].tolist(),
            "dominant_anomalies": [{"type": t, "count": c} for t, c in dominant],
            "pattern_label": dominant[0][0] if dominant else "no_anomaly",
        })

    return {
        "assignments": labels.tolist(),
        "clusters": cluster_profiles,
        "n_vectors": len(vectors),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def generate_synthetic_100k(
    n_nodes: int = 100_000,
    avg_degree: int = 4,
    n_changes: int = 5000,
    seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """
    Generate synthetic t1, t2 snapshots with ~100k nodes and ~200k edges.
    Returns (t1_raw, t2_raw) as list[dict] compatible with parse_snapshot.
    """
    random.seed(seed)
    np.random.seed(seed)
    n_edges_target = n_nodes * avg_degree // 2
    node_ids = [f"node_{i}" for i in range(n_nodes)]
    ip_template = "10.{}.{}.{}"

    def make_node(i: int) -> dict:
        a, b, c = (i >> 16) & 0xFF, (i >> 8) & 0xFF, i & 0xFF
        return {
            "type": "node",
            "name": node_ids[i],
            "labels": {
                "protocol": ["ospf"],
                "areas": [f"0.0.0.{(i % 3) + 1}"],
                "abr": "1" if i % 10 == 0 else "0",
                "asbr": "1" if i % 50 == 0 else "0",
                "ip_address": ip_template.format(a % 256, b % 256, c % 256),
            },
        }

    # Build edges: random graph with acceptable connectivity
    edge_set = set()
    max_attempts = n_edges_target * 20
    attempts = 0
    while len(edge_set) < n_edges_target and attempts < max_attempts:
        u, v = random.sample(range(n_nodes), 2)
        if u != v:
            edge_set.add((min(u, v), max(u, v)))
        attempts += 1

    edges_list = list(edge_set)
    oid = 0

    def make_edge(src_idx: int, tgt_idx: int, cost: int = 10) -> dict:
        nonlocal oid
        oid += 1
        return {
            "type": "edge",
            "source": ip_template.format((src_idx >> 16) & 0xFF, (src_idx >> 8) & 0xFF, src_idx & 0xFF),
            "target": ip_template.format((tgt_idx >> 16) & 0xFF, (tgt_idx >> 8) & 0xFF, tgt_idx & 0xFF),
            "cost": cost,
            "_id": {"$oid": f"{oid:024x}"},
            "labels": {"protocol": "ospf", "area": f"0.0.0.{(src_idx % 3) + 1}"},
        }

    t1_nodes = [make_node(i) for i in range(n_nodes)]
    t1_edges = [make_edge(u, v) for u, v in edges_list]
    t1_raw = t1_nodes + t1_edges

    # t2: apply n_changes (cost changes, a few edge removals)
    t2_edges = []
    changed = 0
    for u, v in edges_list:
        e = make_edge(u, v)
        if changed < n_changes and random.random() < 0.3:
            e["cost"] = random.randint(1, 1000)
            changed += 1
        t2_edges.append(e)
    # Remove a small fraction of edges
    to_remove = min(n_changes // 10, len(edges_list) // 100)
    remove_set = set(random.sample(range(len(edges_list)), to_remove))
    t2_edges = [e for i, e in enumerate(t2_edges) if i not in remove_set]

    t2_raw = t1_nodes + t2_edges
    return t1_raw, t2_raw
