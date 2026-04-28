"""
Graph Diff & Insights Pipeline — core logic for dashboard and scripts.
"""
from __future__ import annotations
import json
import time
import random
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import networkx as nx

# ----- Data structures -----
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Node:
    id: str
    protocol: frozenset
    areas: frozenset
    abr: bool
    asbr: bool
    ip_address: str
    metadata: dict = field(default_factory=dict, hash=False, compare=False)

@dataclass(frozen=True)
class Edge:
    oid: str
    source: str
    target: str
    protocol: str
    cost: int
    area: Optional[str] = None
    metadata: dict = field(default_factory=dict, hash=False, compare=False)

@dataclass
class Graph:
    nodes: dict = field(default_factory=dict)
    adjacency: dict = field(default_factory=lambda: defaultdict(list))
    edges_by_oid: dict = field(default_factory=dict)
    edges_by_src_tgt: dict = field(default_factory=dict)
    ip_to_node: dict = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return max(len(self.edges_by_oid), len(self.edges_by_src_tgt))

@dataclass
class PropertyChange:
    entity_id: str
    property_name: str
    old_value: Any
    new_value: Any

@dataclass
class NodeDiff:
    added: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    modified: list = field(default_factory=list)

@dataclass
class EdgeDiff:
    added: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    modified: list = field(default_factory=list)

# ----- Parse -----
def _parse_cost(raw) -> int:
    if raw is None: return 0
    try: return int(raw)
    except (ValueError, TypeError): return 0

def _parse_bool_str(raw) -> bool:
    if isinstance(raw, bool): return raw
    return str(raw).strip() not in ("0", "", "false", "False", "None")

def _extract_oid(obj: dict) -> str:
    raw_id = obj.get("_id", {})
    if isinstance(raw_id, dict): return raw_id.get("$oid", "")
    return str(raw_id) if raw_id else ""

def parse_snapshot(raw, use_oid_key=True) -> Graph:
    g = Graph()
    g.adjacency = defaultdict(list)
    for obj in raw:
        if obj.get("type") != "node": continue
        labels = obj.get("labels", {})
        nid = obj["name"]
        node = Node(id=nid, protocol=frozenset(labels.get("protocol", [])),
                    areas=frozenset(labels.get("areas", [])),
                    abr=_parse_bool_str(labels.get("abr", "0")),
                    asbr=_parse_bool_str(labels.get("asbr", "0")),
                    ip_address=labels.get("ip_address", ""),
                    metadata={"topology_name": labels.get("topology_name", "")})
        g.nodes[nid] = node
        if node.ip_address: g.ip_to_node[node.ip_address] = nid
    for obj in raw:
        if obj.get("type") != "edge": continue
        labels = obj.get("labels", {})
        src_raw = obj.get("source", "")
        tgt_raw = obj.get("target", "")
        oid = _extract_oid(obj)
        if src_raw == tgt_raw: continue
        proto = labels.get("protocol", "unknown")
        cost = _parse_cost(obj.get("cost"))
        area = labels.get("area")
        edge = Edge(oid=oid, source=src_raw, target=tgt_raw, protocol=proto, cost=cost, area=area,
                    metadata={"topology_name": labels.get("topology_name", "")})
        if use_oid_key and oid:
            if oid in g.edges_by_oid: continue
            g.edges_by_oid[oid] = edge
        else:
            src_name = g.ip_to_node.get(src_raw, src_raw)
            tgt_name = g.ip_to_node.get(tgt_raw, tgt_raw)
            st_key = tuple(sorted((src_name, tgt_name)))
            if st_key in g.edges_by_src_tgt: continue
            resolved = Edge(oid=oid, source=src_name, target=tgt_name, protocol=proto, cost=cost, area=area,
                           metadata={"topology_name": labels.get("topology_name", "")})
            g.edges_by_src_tgt[st_key] = resolved
        g.adjacency[src_raw].append(edge)
        g.adjacency[tgt_raw].append(edge)
    return g

def get_all_edges(g: Graph):
    return list(g.edges_by_oid.values()) if g.edges_by_oid else list(g.edges_by_src_tgt.values())

# ----- Diff -----
def _compare_node_properties(n1, n2):
    changes = []
    for attr in ("protocol", "areas", "abr", "asbr", "ip_address"):
        v1, v2 = getattr(n1, attr), getattr(n2, attr)
        if v1 != v2:
            changes.append(PropertyChange(n1.id, attr, v1, v2))
    return changes

def _compare_edge_properties(e1, e2):
    changes = []
    eid = e1.oid or f"{e1.source}->{e1.target}"
    for attr in ("cost", "area", "source", "target", "protocol"):
        v1, v2 = getattr(e1, attr), getattr(e2, attr)
        if v1 != v2:
            changes.append(PropertyChange(eid, attr, v1, v2))
    return changes

def _get_edge_index(g):
    return g.edges_by_oid if g.edges_by_oid else g.edges_by_src_tgt

def compute_diff(g1: Graph, g2: Graph) -> tuple[NodeDiff, EdgeDiff]:
    keys1, keys2 = set(g1.nodes), set(g2.nodes)
    nd = NodeDiff(added=[g2.nodes[k] for k in keys2 - keys1], removed=[g1.nodes[k] for k in keys1 - keys2])
    for k in keys1 & keys2:
        nd.modified.extend(_compare_node_properties(g1.nodes[k], g2.nodes[k]))
    idx1, idx2 = _get_edge_index(g1), _get_edge_index(g2)
    ekeys1, ekeys2 = set(idx1), set(idx2)
    ed = EdgeDiff(added=[idx2[k] for k in ekeys2 - ekeys1], removed=[idx1[k] for k in ekeys1 - ekeys2])
    for k in ekeys1 & ekeys2:
        ed.modified.extend(_compare_edge_properties(idx1[k], idx2[k]))
    return nd, ed

# ----- Aggregation -----
def aggregate_diff(nd: NodeDiff, ed: EdgeDiff) -> dict:
    proto_nodes_added, proto_nodes_removed = defaultdict(int), defaultdict(int)
    proto_edges_added, proto_edges_removed = defaultdict(int), defaultdict(int)
    cost_increases, cost_decreases = [], []
    area_edge_churn = defaultdict(lambda: {"added": 0, "removed": 0})
    protocol_migrations, area_migrations = [], []
    abr_flips, asbr_flips = {"to_abr": 0, "from_abr": 0}, {"to_asbr": 0, "from_asbr": 0}
    for n in nd.added:
        for p in n.protocol: proto_nodes_added[p] += 1
    for n in nd.removed:
        for p in n.protocol: proto_nodes_removed[p] += 1
    for pc in nd.modified:
        if pc.property_name == "protocol":
            protocol_migrations.append({"node": pc.entity_id, "from": sorted(pc.old_value), "to": sorted(pc.new_value)})
        elif pc.property_name == "areas":
            area_migrations.append({"node": pc.entity_id, "from": sorted(pc.old_value), "to": sorted(pc.new_value)})
        elif pc.property_name == "abr":
            abr_flips["to_abr" if pc.new_value else "from_abr"] += 1
        elif pc.property_name == "asbr":
            asbr_flips["to_asbr" if pc.new_value else "from_asbr"] += 1
    for e in ed.added:
        proto_edges_added[e.protocol] += 1
        if e.area: area_edge_churn[e.area]["added"] += 1
    for e in ed.removed:
        proto_edges_removed[e.protocol] += 1
        if e.area: area_edge_churn[e.area]["removed"] += 1
    for pc in ed.modified:
        if pc.property_name == "cost":
            delta = pc.new_value - pc.old_value
            entry = {"edge": pc.entity_id, "old": pc.old_value, "new": pc.new_value, "delta": delta}
            (cost_increases if delta > 0 else cost_decreases).append(entry)
    cost_stats = {}
    all_deltas = [c["delta"] for c in cost_increases] + [c["delta"] for c in cost_decreases]
    if all_deltas:
        abs_d = [abs(d) for d in all_deltas]
        cost_stats = {"count_increases": len(cost_increases), "count_decreases": len(cost_decreases),
                      "avg_abs_delta": round(np.mean(abs_d), 2), "max_abs_delta": int(max(abs_d)),
                      "std_abs_delta": round(float(np.std(abs_d)), 2)}
    all_protos = set(proto_nodes_added) | set(proto_nodes_removed) | set(proto_edges_added) | set(proto_edges_removed)
    pd_section = {p: {"nodes_added": proto_nodes_added.get(p, 0), "nodes_removed": proto_nodes_removed.get(p, 0),
                      "edges_added": proto_edges_added.get(p, 0), "edges_removed": proto_edges_removed.get(p, 0)}
                 for p in sorted(all_protos)}
    return {
        "protocol_domains": pd_section,
        "topology_changes": {"protocol_migrations": protocol_migrations, "area_migrations": area_migrations,
                            "abr_role_flips": abr_flips, "asbr_role_flips": asbr_flips},
        "config_drift": {"cost_changes": cost_stats, "cost_increases_detail": cost_increases[:20],
                         "cost_decreases_detail": cost_decreases[:20], "area_edge_churn": dict(area_edge_churn)}
    }

# ----- Structural (iterative Tarjan) -----
def build_undirected_adj(g: Graph) -> dict:
    adj = defaultdict(set)
    for e in get_all_edges(g):
        adj[e.source].add(e.target)
        adj[e.target].add(e.source)
    return dict(adj)

def find_bridges(adj: dict) -> list:
    disc, low, parent, timer, bridges = {}, {}, {}, [0], []
    stack = []
    for start in adj:
        if start in disc: continue
        stack.append((start, 0, None))
        while stack:
            u, phase, p = stack.pop()
            if phase == 0:
                if u in disc: continue
                disc[u] = low[u] = timer[0]
                timer[0] += 1
                parent[u] = p
                stack.append((u, 1, p))
                for v in adj.get(u, set()):
                    if v not in disc: stack.append((v, 0, u))
                    elif v != p: low[u] = min(low.get(u, disc[u]), disc[v])
            else:
                for v in adj.get(u, set()):
                    if parent.get(v) == u:
                        low[u] = min(low.get(u, disc[u]), low.get(v, disc[v]))
                        if low.get(v, disc[v]) > disc[u]: bridges.append((u, v))
    return bridges

def find_articulation_points(adj: dict) -> set:
    disc, low, parent, children_count, timer, aps = {}, {}, {}, defaultdict(int), [0], set()
    stack = []
    for start in adj:
        if start in disc: continue
        stack.append((start, 0, None))
        while stack:
            u, phase, p = stack.pop()
            if phase == 0:
                if u in disc: continue
                disc[u] = low[u] = timer[0]
                timer[0] += 1
                parent[u] = p
                stack.append((u, 1, p))
                for v in adj.get(u, set()):
                    if v not in disc:
                        children_count[u] += 1
                        stack.append((v, 0, u))
                    elif v != p: low[u] = min(low.get(u, disc[u]), disc[v])
            else:
                for v in adj.get(u, set()):
                    if parent.get(v) == u:
                        low[u] = min(low.get(u, disc[u]), low.get(v, disc[v]))
                        if p is None and children_count[u] > 1: aps.add(u)
                        elif p is not None and low.get(v, disc[v]) >= disc[u]: aps.add(u)
    return aps

def find_connected_components(adj: dict) -> list:
    visited, components = set(), []
    for start in adj:
        if start in visited: continue
        comp, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v in visited: continue
            visited.add(v)
            comp.add(v)
            stack.extend(adj.get(v, set()) - visited)
        components.append(comp)
    return components

def compute_structural_metrics(g: Graph) -> dict:
    adj = build_undirected_adj(g)
    V, E = len(adj), g.edge_count
    components = find_connected_components(adj)
    bridges = find_bridges(adj)
    aps = find_articulation_points(adj)
    density = (2 * E) / (V * (V - 1)) if V > 1 else 0.0
    return {
        "num_components": len(components),
        "largest_component_size": max(len(c) for c in components) if components else 0,
        "num_bridges": len(bridges), "bridges": bridges,
        "num_articulation_points": len(aps), "articulation_points": sorted(aps),
        "density": round(density, 6), "num_vertices": V, "num_edges": E
    }

def compute_structural_impact(g1: Graph, g2: Graph, ed: EdgeDiff) -> dict:
    m1, m2 = compute_structural_metrics(g1), compute_structural_metrics(g2)
    bridge_set_1 = {(min(a, b), max(a, b)) for a, b in m1["bridges"]}
    removed_norm = {(min(e.source, e.target), max(e.source, e.target)) for e in ed.removed}
    bridges_removed = bridge_set_1 & removed_norm
    return {
        "components_before": m1["num_components"], "components_after": m2["num_components"],
        "largest_component_before": m1["largest_component_size"], "largest_component_after": m2["largest_component_size"],
        "bridge_edges_before": m1["num_bridges"], "bridge_edges_after": m2["num_bridges"],
        "bridge_edges_removed": len(bridges_removed), "removed_bridges_list": [list(b) for b in bridges_removed],
        "articulation_points_before": m1["num_articulation_points"], "articulation_points_after": m2["num_articulation_points"],
        "articulation_points_delta": m2["num_articulation_points"] - m1["num_articulation_points"],
        "density_before": m1["density"], "density_after": m2["density"],
        "density_delta": round(m2["density"] - m1["density"], 6),
        "component_fragmentation_detected": m2["num_components"] > m1["num_components"]
    }

# ----- Anomaly detection -----
def detect_anomalies(g1: Graph, g2: Graph, nd: NodeDiff, ed: EdgeDiff, agg: dict, structural: dict) -> list:
    flags = []
    for bridge in structural.get("removed_bridges_list", []):
        flags.append({"type": "critical_bridge_removal", "confidence": "certain", "related_entities": bridge})
    for pc in ed.modified:
        if pc.property_name == "cost" and pc.old_value > 0:
            ratio = pc.new_value / pc.old_value
            if ratio > 10:
                flags.append({"type": "high_cost_spike", "confidence": "certain", "related_entities": [pc.entity_id],
                              "detail": {"old": pc.old_value, "new": pc.new_value, "ratio": round(ratio, 2)}})
    if g1.node_count > 0:
        proto_changes = sum(1 for pc in nd.modified if pc.property_name == "protocol")
        if proto_changes / g1.node_count > 0.30:
            flags.append({"type": "mass_protocol_migration", "confidence": "certain", "detail": {"count": proto_changes}})
    areas_g1, areas_g2 = defaultdict(int), defaultdict(int)
    for e in get_all_edges(g1):
        if e.area: areas_g1[e.area] += 1
    for e in get_all_edges(g2):
        if e.area: areas_g2[e.area] += 1
    for area, cnt in areas_g1.items():
        if cnt > 0 and areas_g2.get(area, 0) == 0:
            flags.append({"type": "area_partition", "confidence": "certain", "related_entities": [area]})
    nodes_g1 = set()
    nodes_g2 = set()
    for e in get_all_edges(g1):
        src, tgt = g1.ip_to_node.get(e.source), g1.ip_to_node.get(e.target)
        if src: nodes_g1.add(src)
        if tgt: nodes_g1.add(tgt)
    for e in get_all_edges(g2):
        src, tgt = g2.ip_to_node.get(e.source), g2.ip_to_node.get(e.target)
        if src: nodes_g2.add(src)
        if tgt: nodes_g2.add(tgt)
    for nid in sorted(nodes_g1 - nodes_g2):
        flags.append({"type": "node_isolation", "confidence": "certain", "related_entities": [nid]})
    d_before, d_after = structural.get("density_before", 0), structural.get("density_after", 0)
    if d_before > 0 and (d_before - d_after) / d_before > 0.20:
        flags.append({"type": "abrupt_density_drop", "confidence": "certain"})
    return flags

# ----- MST importance -----
def compute_mst_importance(g: Graph) -> dict:
    G = nx.Graph()
    adj = build_undirected_adj(g)
    for u, neighs in adj.items():
        for v in neighs:
            if u < v:
                cost = 1
                for e in get_all_edges(g):
                    if (e.source == u and e.target == v) or (e.source == v and e.target == u):
                        cost = max(e.cost, 1)
                        break
                G.add_edge(u, v, weight=cost)
    if G.number_of_edges() == 0:
        return {n: 0.0 for n in adj}
    mst = nx.minimum_spanning_tree(G, weight="weight")
    deg = dict(mst.degree())
    mx = max(deg.values()) if deg else 1
    return {n: round(deg.get(n, 0) / mx, 4) for n in adj}

# ----- Full pipeline -----
def run_pipeline(t1_raw, t2_raw, use_oid_key=True) -> tuple[dict, Graph, Graph, NodeDiff, EdgeDiff]:
    t0 = time.perf_counter()
    g1 = parse_snapshot(t1_raw, use_oid_key=use_oid_key)
    g2 = parse_snapshot(t2_raw, use_oid_key=use_oid_key)
    nd, ed = compute_diff(g1, g2)
    agg = aggregate_diff(nd, ed)
    struct = compute_structural_impact(g1, g2, ed)
    anomalies = detect_anomalies(g1, g2, nd, ed, agg, struct)
    elapsed = int((time.perf_counter() - t0) * 1000)
    raw_items = len(nd.added) + len(nd.removed) + len(nd.modified) + len(ed.added) + len(ed.removed) + len(ed.modified)
    tc = agg.get("topology_changes", {})
    cd = agg.get("config_drift", {})
    agg_items = (len(agg.get("protocol_domains", {})) + len(tc.get("protocol_migrations", []))
                 + len(tc.get("area_migrations", [])) + 2
                 + (1 if cd.get("cost_changes") else 0) + len(cd.get("area_edge_churn", {})))
    compression = 1 - (agg_items / max(raw_items, 1))
    mst_scores = compute_mst_importance(g1) if g1.node_count <= 50_000 else None
    output = {
        "metadata": {
            "total_nodes_before": g1.node_count, "total_nodes_after": g2.node_count,
            "total_edges_before": g1.edge_count, "total_edges_after": g2.edge_count,
            "raw_diff_items": raw_items, "aggregated_items": agg_items,
            "diff_compression_ratio": round(compression, 4), "execution_time_ms": elapsed
        },
        "aggregated_changes": agg, "structural_impact": struct, "flagged_anomalies": anomalies
    }
    if mst_scores:
        top = sorted(mst_scores.items(), key=lambda x: -x[1])[:20]
        output["mst_node_importance"] = {"top_critical": [{"node": n, "score": s} for n, s in top],
                                          "num_critical_ge_05": sum(1 for s in mst_scores.values() if s >= 0.5)}
    # Facts vs inference for LLM prompting
    facts = []
    if nd.added: facts.append(f"nodes_added:{len(nd.added)}")
    if nd.removed: facts.append(f"nodes_removed:{len(nd.removed)}")
    if nd.modified: facts.append(f"node_properties_changed:{len(nd.modified)}")
    if ed.added: facts.append(f"edges_added:{len(ed.added)}")
    if ed.removed: facts.append(f"edges_removed:{len(ed.removed)}")
    if ed.modified: facts.append(f"edge_properties_changed:{len(ed.modified)}")
    inferences = []
    if struct.get("component_fragmentation_detected"):
        inferences.append("component_fragmentation:reachability_impact_likely")
    if struct.get("bridge_edges_removed", 0) > 0:
        inferences.append(f"bridge_removal_count:{struct['bridge_edges_removed']}:connectivity_risk")
    for a in anomalies:
        if a.get("type") == "node_isolation":
            inferences.append(f"isolated_node:{a.get('related_entities', ['?'])[0]}:unreachable")
        elif a.get("type") == "mass_protocol_migration":
            inferences.append("mass_protocol_shift:convergence_risk")
    output["fact_vs_inference_ready"] = {"facts": facts, "inference_candidates": inferences}
    return output, g1, g2, nd, ed

# ----- Clustering -----
def build_change_vector(output: dict, max_proto: int = 8) -> np.ndarray:
    m, s = output["metadata"], output["structural_impact"]
    base = [m["total_nodes_before"], m["total_nodes_after"], m["total_edges_before"], m["total_edges_after"],
            s["components_before"], s["components_after"], s["bridge_edges_removed"], s["articulation_points_delta"],
            s["density_delta"], m["diff_compression_ratio"], len(output["flagged_anomalies"])]
    for p in sorted(output["aggregated_changes"].get("protocol_domains", {}).keys())[:max_proto]:
        v = output["aggregated_changes"]["protocol_domains"][p]
        base.extend([v["nodes_added"], v["nodes_removed"], v["edges_added"], v["edges_removed"]])
    arr = np.array(base, dtype=np.float64)
    return np.pad(arr, (0, max(0, 11 + max_proto * 4 - len(arr))), constant_values=0)[:11 + max_proto * 4]

def cluster_change_vectors(outputs: list[dict], n_clusters: int = 5) -> dict:
    try:
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {"error": "sklearn required", "assignments": [], "clusters": []}
    if len(outputs) < 2 or len(outputs) < n_clusters:
        return {"assignments": list(range(len(outputs))), "clusters": [], "n_vectors": len(outputs)}
    X = np.array([build_change_vector(o) for o in outputs])
    X_scaled = StandardScaler().fit_transform(X)
    km = MiniBatchKMeans(n_clusters=min(n_clusters, len(outputs)), random_state=42, batch_size=256)
    labels = km.fit_predict(X_scaled)
    cluster_profiles = []
    for c in range(len(km.cluster_centers_)):
        idx = np.where(labels == c)[0]
        cnt = Counter()
        for i in idx:
            for a in outputs[int(i)]["flagged_anomalies"]:
                cnt[a["type"]] += 1
        dom = cnt.most_common(3)
        cluster_profiles.append({"cluster_id": c, "size": int(len(idx)),
                                 "dominant_anomalies": [{"type": t, "count": c} for t, c in dom],
                                 "pattern_label": dom[0][0] if dom else "no_anomaly"})
    return {"assignments": labels.tolist(), "clusters": cluster_profiles, "n_vectors": len(outputs)}

# ----- Synthetic generator -----
def generate_synthetic(n_nodes: int = 10_000, avg_degree: int = 4, n_changes: int = 500, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    n_edges = n_nodes * avg_degree // 2
    def ip(i): return f"10.{(i >> 16) & 0xff}.{(i >> 8) & 0xff}.{i & 0xff}"
    nodes = [{"type": "node", "name": f"n{i}", "labels": {"protocol": ["ospf"], "areas": [f"0.0.0.{(i % 3) + 1}"]},
              "abr": "1" if i % 10 == 0 else "0", "asbr": "1" if i % 50 == 0 else "0", "ip_address": ip(i)}
              for i in range(n_nodes)]
    edge_set = set()
    while len(edge_set) < n_edges:
        u, v = random.randint(0, n_nodes - 1), random.randint(0, n_nodes - 1)
        if u != v: edge_set.add((min(u, v), max(u, v)))
    edges = [{"type": "edge", "source": ip(u), "target": ip(v), "cost": 10, "_id": {"$oid": f"{i:024x}"},
              "labels": {"protocol": "ospf"}} for i, (u, v) in enumerate(edge_set)]
    t1 = nodes + edges
    t2_edges = []
    changed = 0
    for i, (u, v) in enumerate(edge_set):
        e = {"type": "edge", "source": ip(u), "target": ip(v), "cost": 10, "_id": {"$oid": f"{i:024x}"}, "labels": {"protocol": "ospf"}}
        if changed < n_changes and random.random() < 0.2:
            e["cost"] = random.randint(1, 500)
            changed += 1
        t2_edges.append(e)
    t2 = nodes + t2_edges
    return t1, t2
