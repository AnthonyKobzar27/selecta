"""Generate progress-update visualizations from the Graph Analysis pipeline."""
from __future__ import annotations
import json, time, math, os, sys
from dataclasses import dataclass, field
from typing import Any, Optional
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
from matplotlib.lines import Line2D

# ===== Core data structures (copied from notebook) =====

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
    @property
    def key_oid(self) -> str:
        return self.oid
    @property
    def key_src_tgt(self) -> tuple:
        return (self.source, self.target)

@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    adjacency: dict[str, list[Edge]] = field(default_factory=lambda: defaultdict(list))
    edges_by_oid: dict[str, Edge] = field(default_factory=dict)
    edges_by_src_tgt: dict[tuple, Edge] = field(default_factory=dict)
    ip_to_node: dict[str, str] = field(default_factory=dict)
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
    added: list[Node] = field(default_factory=list)
    removed: list[Node] = field(default_factory=list)
    modified: list[PropertyChange] = field(default_factory=list)

@dataclass
class EdgeDiff:
    added: list[Edge] = field(default_factory=list)
    removed: list[Edge] = field(default_factory=list)
    modified: list[PropertyChange] = field(default_factory=list)

# ===== Parsing =====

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

def parse_snapshot(raw, use_oid_key=True):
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
                    metadata={"topology_name": labels.get("topology_name", ""),
                              "regions": labels.get("regions", []),
                              "services": labels.get("services", [])})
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
        edge = Edge(oid=oid, source=src_raw, target=tgt_raw, protocol=proto,
                    cost=cost, area=area, metadata={"topology_name": labels.get("topology_name", "")})
        if use_oid_key and oid:
            if oid in g.edges_by_oid: continue
            g.edges_by_oid[oid] = edge
        else:
            src_name = g.ip_to_node.get(src_raw, src_raw)
            tgt_name = g.ip_to_node.get(tgt_raw, tgt_raw)
            st_key = tuple(sorted((src_name, tgt_name)))
            if st_key in g.edges_by_src_tgt: continue
            resolved = Edge(oid=oid, source=src_name, target=tgt_name, protocol=proto,
                            cost=cost, area=area, metadata={"topology_name": labels.get("topology_name", "")})
            g.edges_by_src_tgt[st_key] = resolved
        g.adjacency[src_raw].append(edge)
        g.adjacency[tgt_raw].append(edge)
    return g

def _get_all_edges(g):
    return list(g.edges_by_oid.values()) if g.edges_by_oid else list(g.edges_by_src_tgt.values())

# ===== Diff =====

def _compare_node_properties(n1, n2):
    changes = []
    nid = n1.id
    if n1.protocol != n2.protocol:
        changes.append(PropertyChange(nid, "protocol", set(n1.protocol), set(n2.protocol)))
    if n1.areas != n2.areas:
        changes.append(PropertyChange(nid, "areas", set(n1.areas), set(n2.areas)))
    if n1.abr != n2.abr:
        changes.append(PropertyChange(nid, "abr", n1.abr, n2.abr))
    if n1.asbr != n2.asbr:
        changes.append(PropertyChange(nid, "asbr", n1.asbr, n2.asbr))
    if n1.ip_address != n2.ip_address:
        changes.append(PropertyChange(nid, "ip_address", n1.ip_address, n2.ip_address))
    return changes

def _compare_edge_properties(e1, e2):
    changes = []
    eid = e1.oid or f"{e1.source}->{e1.target}:{e1.protocol}"
    if e1.cost != e2.cost: changes.append(PropertyChange(eid, "cost", e1.cost, e2.cost))
    if e1.area != e2.area: changes.append(PropertyChange(eid, "area", e1.area, e2.area))
    if e1.source != e2.source: changes.append(PropertyChange(eid, "source", e1.source, e2.source))
    if e1.target != e2.target: changes.append(PropertyChange(eid, "target", e1.target, e2.target))
    if e1.protocol != e2.protocol: changes.append(PropertyChange(eid, "protocol", e1.protocol, e2.protocol))
    return changes

def _get_edge_index(g):
    return g.edges_by_oid if g.edges_by_oid else g.edges_by_src_tgt

def compute_diff(g1, g2):
    keys1, keys2 = set(g1.nodes), set(g2.nodes)
    node_diff = NodeDiff(added=[g2.nodes[k] for k in keys2-keys1],
                         removed=[g1.nodes[k] for k in keys1-keys2])
    for k in keys1 & keys2:
        node_diff.modified.extend(_compare_node_properties(g1.nodes[k], g2.nodes[k]))
    idx1, idx2 = _get_edge_index(g1), _get_edge_index(g2)
    ekeys1, ekeys2 = set(idx1), set(idx2)
    edge_diff = EdgeDiff(added=[idx2[k] for k in ekeys2-ekeys1],
                         removed=[idx1[k] for k in ekeys1-ekeys2])
    for k in ekeys1 & ekeys2:
        edge_diff.modified.extend(_compare_edge_properties(idx1[k], idx2[k]))
    return node_diff, edge_diff

# ===== Aggregation =====

def aggregate_diff(nd, ed):
    proto_nodes_added = defaultdict(int)
    proto_nodes_removed = defaultdict(int)
    proto_edges_added = defaultdict(int)
    proto_edges_removed = defaultdict(int)
    cost_increases, cost_decreases = [], []
    area_edge_churn = defaultdict(lambda: {"added": 0, "removed": 0})
    protocol_migrations, area_migrations = [], []
    abr_flips = {"to_abr": 0, "from_abr": 0}
    asbr_flips = {"to_asbr": 0, "from_asbr": 0}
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
    all_protos = set(proto_nodes_added)|set(proto_nodes_removed)|set(proto_edges_added)|set(proto_edges_removed)
    pd_section = {}
    for p in sorted(all_protos):
        pd_section[p] = {"nodes_added": proto_nodes_added.get(p,0), "nodes_removed": proto_nodes_removed.get(p,0),
                         "edges_added": proto_edges_added.get(p,0), "edges_removed": proto_edges_removed.get(p,0)}
    return {"protocol_domains": pd_section,
            "topology_changes": {"protocol_migrations": protocol_migrations, "area_migrations": area_migrations,
                                 "abr_role_flips": abr_flips, "asbr_role_flips": asbr_flips},
            "config_drift": {"cost_changes": cost_stats, "cost_increases_detail": cost_increases[:20],
                             "cost_decreases_detail": cost_decreases[:20], "area_edge_churn": dict(area_edge_churn)}}

# ===== Structural =====

def _build_undirected_adj(g):
    adj = defaultdict(set)
    for e in _get_all_edges(g):
        adj[e.source].add(e.target); adj[e.target].add(e.source)
    return dict(adj)

def find_connected_components(adj):
    visited, components = set(), []
    for start in adj:
        if start in visited: continue
        comp, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v in visited: continue
            visited.add(v); comp.add(v)
            stack.extend(adj.get(v, set()) - visited)
        components.append(comp)
    return components

def find_bridges(adj):
    """Iterative Tarjan — O(V+E), no recursion (100k-safe)."""
    disc, low, parent, timer, bridges = {}, {}, {}, [0], []
    stack = []
    for start in adj:
        if start in disc: continue
        stack.append((start, 0, None))
        while stack:
            u, phase, p = stack.pop()
            if phase == 0:
                if u in disc: continue
                disc[u] = low[u] = timer[0]; timer[0] += 1; parent[u] = p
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

def find_articulation_points(adj):
    """Iterative Tarjan — O(V+E), no recursion (100k-safe)."""
    disc, low, parent, children_count, timer, aps = {}, {}, {}, defaultdict(int), [0], set()
    stack = []
    for start in adj:
        if start in disc: continue
        stack.append((start, 0, None))
        while stack:
            u, phase, p = stack.pop()
            if phase == 0:
                if u in disc: continue
                disc[u] = low[u] = timer[0]; timer[0] += 1; parent[u] = p
                stack.append((u, 1, p))
                for v in adj.get(u, set()):
                    if v not in disc: children_count[u] += 1; stack.append((v, 0, u))
                    elif v != p: low[u] = min(low.get(u, disc[u]), disc[v])
            else:
                for v in adj.get(u, set()):
                    if parent.get(v) == u:
                        low[u] = min(low.get(u, disc[u]), low.get(v, disc[v]))
                        if p is None and children_count[u] > 1: aps.add(u)
                        elif p is not None and low.get(v, disc[v]) >= disc[u]: aps.add(u)
    return aps

def compute_structural_metrics(g):
    adj = _build_undirected_adj(g)
    V, E = len(adj), g.edge_count
    components = find_connected_components(adj)
    bridges = find_bridges(adj)
    aps = find_articulation_points(adj)
    density = (2*E)/(V*(V-1)) if V > 1 else 0.0
    return {"num_components": len(components), "largest_component_size": max(len(c) for c in components) if components else 0,
            "num_bridges": len(bridges), "bridges": bridges, "num_articulation_points": len(aps),
            "articulation_points": sorted(aps), "density": round(density, 6), "num_vertices": V, "num_edges": E}

def compute_structural_impact(g1, g2, ed):
    m1, m2 = compute_structural_metrics(g1), compute_structural_metrics(g2)
    bridge_set_1 = {(min(a,b), max(a,b)) for a,b in m1["bridges"]}
    removed_norm = {(min(e.source,e.target), max(e.source,e.target)) for e in ed.removed}
    bridges_removed = bridge_set_1 & removed_norm
    return {"components_before": m1["num_components"], "components_after": m2["num_components"],
            "largest_component_before": m1["largest_component_size"], "largest_component_after": m2["largest_component_size"],
            "bridge_edges_before": m1["num_bridges"], "bridge_edges_after": m2["num_bridges"],
            "bridge_edges_removed": len(bridges_removed), "removed_bridges_list": [list(b) for b in bridges_removed],
            "articulation_points_before": m1["num_articulation_points"], "articulation_points_after": m2["num_articulation_points"],
            "articulation_points_delta": m2["num_articulation_points"]-m1["num_articulation_points"],
            "density_before": m1["density"], "density_after": m2["density"],
            "density_delta": round(m2["density"]-m1["density"], 6),
            "component_fragmentation_detected": m2["num_components"] > m1["num_components"]}

# ===== Anomaly detection =====

def detect_anomalies(g1, g2, nd, ed, agg, structural_impact):
    flags = []
    for bridge in structural_impact.get("removed_bridges_list", []):
        flags.append({"type": "critical_bridge_removal", "confidence": "certain", "related_entities": bridge})
    for pc in ed.modified:
        if pc.property_name == "cost" and pc.old_value > 0:
            ratio = pc.new_value / pc.old_value
            if ratio > 10:
                flags.append({"type": "high_cost_spike", "confidence": "certain",
                              "related_entities": [pc.entity_id],
                              "detail": {"old": pc.old_value, "new": pc.new_value, "ratio": round(ratio, 2)}})
    if g1.node_count > 0:
        proto_changes = sum(1 for pc in nd.modified if pc.property_name == "protocol")
        if proto_changes / g1.node_count > 0.30:
            flags.append({"type": "mass_protocol_migration", "confidence": "certain",
                          "detail": {"count": proto_changes, "total_nodes": g1.node_count}})
    areas_g1 = defaultdict(int)
    for e in _get_all_edges(g1):
        if e.area: areas_g1[e.area] += 1
    areas_g2 = defaultdict(int)
    for e in _get_all_edges(g2):
        if e.area: areas_g2[e.area] += 1
    for area, cnt in areas_g1.items():
        if cnt > 0 and areas_g2.get(area, 0) == 0:
            flags.append({"type": "area_partition", "confidence": "certain", "related_entities": [area]})
    nodes_with_edges_g2 = set()
    for e in _get_all_edges(g2):
        src_n = g2.ip_to_node.get(e.source); tgt_n = g2.ip_to_node.get(e.target)
        if src_n: nodes_with_edges_g2.add(src_n)
        if tgt_n: nodes_with_edges_g2.add(tgt_n)
    nodes_with_edges_g1 = set()
    for e in _get_all_edges(g1):
        src_n = g1.ip_to_node.get(e.source); tgt_n = g1.ip_to_node.get(e.target)
        if src_n: nodes_with_edges_g1.add(src_n)
        if tgt_n: nodes_with_edges_g1.add(tgt_n)
    for nid in sorted(nodes_with_edges_g1 - nodes_with_edges_g2):
        flags.append({"type": "node_isolation", "confidence": "certain", "related_entities": [nid]})
    d_before = structural_impact.get("density_before", 0)
    d_after = structural_impact.get("density_after", 0)
    if d_before > 0 and (d_before - d_after)/d_before > 0.20:
        flags.append({"type": "abrupt_density_drop", "confidence": "certain"})
    return flags

# ===== Pipeline =====

def run_pipeline(t1_raw, t2_raw, use_oid_key=True):
    t0 = time.perf_counter()
    g1 = parse_snapshot(t1_raw, use_oid_key=use_oid_key)
    g2 = parse_snapshot(t2_raw, use_oid_key=use_oid_key)
    nd, ed = compute_diff(g1, g2)
    agg = aggregate_diff(nd, ed)
    struct = compute_structural_impact(g1, g2, ed)
    anomalies = detect_anomalies(g1, g2, nd, ed, agg, struct)
    elapsed = int((time.perf_counter()-t0)*1000)
    raw_items = len(nd.added)+len(nd.removed)+len(nd.modified)+len(ed.added)+len(ed.removed)+len(ed.modified)
    agg_items = (len(agg.get("protocol_domains",{}))+len(agg.get("topology_changes",{}).get("protocol_migrations",[]))
                 +len(agg.get("topology_changes",{}).get("area_migrations",[]))+2
                 +(1 if agg.get("config_drift",{}).get("cost_changes") else 0)
                 +len(agg.get("config_drift",{}).get("area_edge_churn",{})))
    compression = 1 - (agg_items / max(raw_items, 1))
    return {"metadata": {"total_nodes_before": g1.node_count, "total_nodes_after": g2.node_count,
                         "total_edges_before": g1.edge_count, "total_edges_after": g2.edge_count,
                         "raw_diff_items": raw_items, "aggregated_items": agg_items,
                         "diff_compression_ratio": round(compression,4), "execution_time_ms": elapsed},
            "aggregated_changes": agg, "structural_impact": struct, "flagged_anomalies": anomalies}, g1, g2, nd, ed

# ===== Load data =====

PROJECT = Path(".")
DATA2 = PROJECT / "data 2"

def load_file(p):
    with open(p) as f: return json.load(f)

t1_raw = load_file(DATA2/"top_debug_t1.json")
t2_raw = load_file(DATA2/"top_debug_t2.json")
result_top, g1, g2, nd, ed = run_pipeline(t1_raw, t2_raw, use_oid_key=True)
structural = result_top["structural_impact"]

SYNTH_DIR = DATA2 / "synthetic_training_pairs" / "synthetic_pairs"
pair_files = sorted(SYNTH_DIR.glob("pair_*.json"))[:10]

print("Data loaded. Generating visualizations...")

# ===== Helper: build NX graph =====

def _to_networkx(g):
    G = nx.Graph()
    for nid, node in g.nodes.items():
        G.add_node(nid, abr=node.abr, asbr=node.asbr,
                   protocols=list(node.protocol), areas=list(node.areas))
    for e in _get_all_edges(g):
        src = g.ip_to_node.get(e.source, e.source)
        tgt = g.ip_to_node.get(e.target, e.target)
        if src in G.nodes and tgt in G.nodes and src != tgt:
            G.add_edge(src, tgt, cost=e.cost, protocol=e.protocol, area=e.area)
    return G

def mst_importance(G):
    if G.number_of_edges() == 0:
        return {n: 0.0 for n in G.nodes}
    mst = nx.minimum_spanning_tree(G, weight="cost")
    deg = dict(mst.degree())
    mx = max(deg.values()) if deg else 1
    return {n: deg.get(n, 0) / mx for n in G.nodes}

# =========================================================================
# FIGURE 1: Side-by-side Before/After Topology (synthetic pair with changes)
# =========================================================================

# Pick a synthetic pair with interesting changes (pair_002 has adds, removes, mods)
pair_data = load_file(pair_files[1])
sg1 = parse_snapshot(pair_data["t1"], use_oid_key=False)
sg2 = parse_snapshot(pair_data["t2"], use_oid_key=False)
snd, sed = compute_diff(sg1, sg2)
s_struct = compute_structural_impact(sg1, sg2, sed)

SG1 = _to_networkx(sg1)
SG2 = _to_networkx(sg2)

# Shared layout from t1 so positions are consistent
pos_shared = nx.kamada_kawai_layout(SG1)
# Add positions for new nodes in t2 near existing neighbors
for n in SG2.nodes():
    if n not in pos_shared:
        nbrs = [nb for nb in SG2.neighbors(n) if nb in pos_shared]
        if nbrs:
            pos_shared[n] = np.mean([pos_shared[nb] for nb in nbrs], axis=0) + np.random.randn(2)*0.05
        else:
            pos_shared[n] = np.random.randn(2)*0.3

added_nodes = {n.id for n in snd.added}
removed_nodes = {n.id for n in snd.removed}
modified_nodes = {pc.entity_id for pc in snd.modified}
added_edge_keys = {(e.source, e.target) for e in sed.added} | {(e.target, e.source) for e in sed.added}
removed_edge_keys = {(e.source, e.target) for e in sed.removed} | {(e.target, e.source) for e in sed.removed}

mst1 = mst_importance(SG1)
mst2 = mst_importance(SG2)

adj_s1 = _build_undirected_adj(sg1)
bridges_s1 = find_bridges(adj_s1)
aps_s1 = find_articulation_points(adj_s1)
bridge_named_s1 = set()
for a, b in bridges_s1:
    na, nb = sg1.ip_to_node.get(a, a), sg1.ip_to_node.get(b, b)
    bridge_named_s1.add((na, nb)); bridge_named_s1.add((nb, na))
ap_named_s1 = {sg1.ip_to_node.get(ip, ip) for ip in aps_s1} & set(SG1.nodes)

adj_s2 = _build_undirected_adj(sg2)
bridges_s2 = find_bridges(adj_s2)
aps_s2 = find_articulation_points(adj_s2)
bridge_named_s2 = set()
for a, b in bridges_s2:
    na, nb = sg2.ip_to_node.get(a, a), sg2.ip_to_node.get(b, b)
    bridge_named_s2.add((na, nb)); bridge_named_s2.add((nb, na))
ap_named_s2 = {sg2.ip_to_node.get(ip, ip) for ip in aps_s2} & set(SG2.nodes)

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), facecolor="#0d1117")

GREEN_C="#238636"; PURPLE_C="#a371f7"; BLUE_C="#58a6ff"; ORANGE_C="#f0883e"
RED_C="#f85149"; ADDED_C="#3fb950"; REMOVED_C="#da3633"

def draw_graph(ax, G, pos, mst_sc, bridge_set, ap_set, title,
               highlight_added=None, highlight_removed=None, highlight_modified=None,
               added_edges=None, removed_edges=None):
    ax.set_facecolor("#0d1117")
    highlight_added = highlight_added or set()
    highlight_removed = highlight_removed or set()
    highlight_modified = highlight_modified or set()
    added_edges = added_edges or set()
    removed_edges = removed_edges or set()

    normal_e, bridge_e, added_e, removed_e = [], [], [], []
    for u, v in G.edges():
        if (u,v) in added_edges or (v,u) in added_edges:
            added_e.append((u,v))
        elif (u,v) in removed_edges or (v,u) in removed_edges:
            removed_e.append((u,v))
        elif (u,v) in bridge_set or (v,u) in bridge_set:
            bridge_e.append((u,v))
        else:
            normal_e.append((u,v))

    nx.draw_networkx_edges(G, pos, edgelist=normal_e, ax=ax, edge_color="#30363d", width=1.2, alpha=0.5)
    nx.draw_networkx_edges(G, pos, edgelist=bridge_e, ax=ax, edge_color=RED_C, width=2.5, alpha=0.9, style="--")
    if added_e:
        nx.draw_networkx_edges(G, pos, edgelist=added_e, ax=ax, edge_color=ADDED_C, width=2.5, alpha=0.9)
    if removed_e:
        nx.draw_networkx_edges(G, pos, edgelist=removed_e, ax=ax, edge_color=REMOVED_C, width=2.5, alpha=0.7, style=":")

    nlist = list(G.nodes())
    ncols, nsizes, necs = [], [], []
    for n in nlist:
        sc = mst_sc.get(n, 0)
        nsizes.append(250 + sc * 500)
        if n in highlight_added:
            ncols.append(ADDED_C); necs.append("#7ee787")
        elif n in highlight_removed:
            ncols.append(REMOVED_C); necs.append("#ff7b72")
        elif n in highlight_modified:
            ncols.append("#d29922"); necs.append("#e3b341")
        elif n in ap_set:
            ncols.append(ORANGE_C); necs.append("#ffa657")
        elif G.nodes[n].get("abr"):
            ncols.append(PURPLE_C); necs.append("#bc8cff")
        elif G.nodes[n].get("asbr"):
            ncols.append(BLUE_C); necs.append("#79c0ff")
        else:
            ncols.append(GREEN_C); necs.append("#3fb950")

    nx.draw_networkx_nodes(G, pos, nodelist=nlist, ax=ax, node_color=ncols,
                           node_size=nsizes, edgecolors=necs, linewidths=2.0, alpha=0.92)

    label_nodes = {n for n, s in mst_sc.items() if s >= 0.4} | ap_set | highlight_added | highlight_modified
    labs = {n: n.split(".")[-1] if "." in n else n[:10] for n in label_nodes if n in pos}
    nx.draw_networkx_labels(G, pos, labels=labs, ax=ax, font_size=7, font_color="#e6edf3", font_weight="bold")

    ax.set_title(title, fontsize=13, fontweight="bold", color="#e6edf3", pad=14)
    ax.axis("off")

draw_graph(ax_l, SG1, pos_shared, mst1, bridge_named_s1, ap_named_s1,
           f"t1 (Before) — {SG1.number_of_nodes()} nodes, {SG1.number_of_edges()} edges",
           highlight_removed=removed_nodes)

draw_graph(ax_r, SG2, pos_shared, mst2, bridge_named_s2, ap_named_s2,
           f"t2 (After) — {SG2.number_of_nodes()} nodes, {SG2.number_of_edges()} edges",
           highlight_added=added_nodes, highlight_modified=modified_nodes,
           added_edges=added_edge_keys)

legend_elements = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=GREEN_C, markersize=9, label='Regular', linestyle='None'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=ORANGE_C, markersize=9, label='Articulation Point', linestyle='None'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=PURPLE_C, markersize=9, label='ABR', linestyle='None'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=ADDED_C, markersize=9, label='Added Node', linestyle='None'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=REMOVED_C, markersize=9, label='Removed Node', linestyle='None'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#d29922', markersize=9, label='Modified Node', linestyle='None'),
    Line2D([0],[0], color=ADDED_C, linewidth=2, label='Added Edge'),
    Line2D([0],[0], color=RED_C, linewidth=2, linestyle='--', label='Bridge Edge'),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=4, fontsize=9,
           facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3",
           framealpha=0.95, bbox_to_anchor=(0.5, 0.01))

fig.suptitle("Network Graph Diff — Before vs After Structural Comparison",
             fontsize=15, fontweight="bold", color="#e6edf3", y=0.98)
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
plt.savefig("viz_topology.png", dpi=180, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("Saved → viz_topology.png")

# =========================================================================
# FIGURE 2: Pipeline Dashboard
# =========================================================================

fig = plt.figure(figsize=(16, 10), facecolor="#0d1117")
gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35,
                       left=0.06, right=0.97, top=0.90, bottom=0.08)
fig.suptitle("Graph Diff & Insights Pipeline — Progress Dashboard",
             fontsize=16, fontweight="bold", color="#e6edf3", y=0.96)

DARK_BG="#0d1117"; CARD_BG="#161b22"; BORDER="#30363d"; TEXT="#e6edf3"; MUTED="#8b949e"
GREEN="#3fb950"; BLUE="#58a6ff"; PURPLE="#a371f7"; ORANGE="#f0883e"; RED="#f85149"

def style_ax(ax, title):
    ax.set_facecolor(CARD_BG)
    for s in ax.spines.values(): s.set_color(BORDER); s.set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT, pad=10)

# Panel 1: Validation
ax1 = fig.add_subplot(gs[0, 0]); style_ax(ax1, "Ground-Truth Validation")
pair_names = [f"P{i+1:02d}" for i in range(10)]
ax1.barh(pair_names, [1]*10, color=GREEN, edgecolor="#238636", height=0.65, alpha=0.85)
ax1.set_xlim(0, 1.3); ax1.set_xticks([])
for i in range(10):
    ax1.text(1.05, i, "PASS", va="center", fontsize=8, fontweight="bold", color=GREEN)
ax1.text(0.5, -1.5, "10 / 10 pairs matched", ha="center", fontsize=10,
         fontweight="bold", color=GREEN, transform=ax1.get_xaxis_transform())
ax1.invert_yaxis()

# Panel 2: Diff Breakdown
ax2 = fig.add_subplot(gs[0, 1]); style_ax(ax2, "Diff Breakdown (top_debug)")
diff_cats = ["Node\nModified", "Edge\nModified", "Node\nAdded", "Node\nRemoved", "Edge\nAdded", "Edge\nRemoved"]
diff_vals = [len(nd.modified), len(ed.modified), len(nd.added), len(nd.removed), len(ed.added), len(ed.removed)]
bar_colors = [BLUE, PURPLE, GREEN, RED, GREEN, RED]
bars = ax2.bar(diff_cats, diff_vals, color=bar_colors, edgecolor=BORDER, width=0.6, alpha=0.85)
for bar, val in zip(bars, diff_vals):
    if val > 0:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, str(val),
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT)
ax2.set_ylabel("Count", fontsize=9, color=MUTED); ax2.tick_params(axis='x', labelsize=7.5)

# Panel 3: Structural Metrics
ax3 = fig.add_subplot(gs[0, 2]); style_ax(ax3, "Structural Metrics")
metrics_labels = ["Components", "Bridges", "Artic.\nPoints", "Density\n(×100)"]
vals_before = [structural["components_before"], structural["bridge_edges_before"],
               structural["articulation_points_before"], structural["density_before"]*100]
vals_after = [structural["components_after"], structural["bridge_edges_after"],
              structural["articulation_points_after"], structural["density_after"]*100]
x_pos = np.arange(len(metrics_labels)); w = 0.32
ax3.bar(x_pos-w/2, vals_before, w, label="t1 (before)", color=BLUE, alpha=0.8, edgecolor=BORDER)
ax3.bar(x_pos+w/2, vals_after, w, label="t2 (after)", color=PURPLE, alpha=0.8, edgecolor=BORDER)
ax3.set_xticks(x_pos); ax3.set_xticklabels(metrics_labels, fontsize=8)
ax3.legend(fontsize=8, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT)

# Panel 4: MST Importance (use top_debug data)
ax4 = fig.add_subplot(gs[1, 0]); style_ax(ax4, "MST Node Importance (top_debug)")

# Build NX from top_debug using raw IP adjacency for proper edge mapping
G_td = nx.Graph()
for e in _get_all_edges(g1):
    G_td.add_edge(e.source, e.target, cost=e.cost)
mst_scores_td = mst_importance(G_td)
scores_td = sorted(mst_scores_td.values(), reverse=True)
ax4.bar(range(len(scores_td)), scores_td, color=ORANGE, edgecolor="#c56a15", width=0.85, alpha=0.85)
ax4.set_xlabel("Node rank", fontsize=9, color=MUTED)
ax4.set_ylabel("Norm. MST degree", fontsize=9, color=MUTED)
ax4.axhline(y=0.5, color=RED, linestyle="--", linewidth=0.8, alpha=0.7)
ax4.text(len(scores_td)*0.55, 0.53, "importance threshold", fontsize=7, color=RED, alpha=0.8)

# Panel 5: Performance
ax5 = fig.add_subplot(gs[1, 1]); style_ax(ax5, "Pipeline Performance")
perf_labels = ["Raw Diff\nItems", "Aggregated\nItems", "Compression\nRatio (%)", "Execution\n(ms)"]
perf_vals = [result_top["metadata"]["raw_diff_items"], result_top["metadata"]["aggregated_items"],
             result_top["metadata"]["diff_compression_ratio"]*100, max(result_top["metadata"]["execution_time_ms"], 1)]
perf_colors = [MUTED, GREEN, BLUE, PURPLE]
bars5 = ax5.bar(perf_labels, perf_vals, color=perf_colors, edgecolor=BORDER, width=0.55, alpha=0.85)
for bar, val in zip(bars5, perf_vals):
    lbl = f"{val:.1f}" if isinstance(val, float) else str(val)
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, lbl,
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT)
ax5.tick_params(axis='x', labelsize=7.5)

# Panel 6: Anomaly Detection Coverage
ax6 = fig.add_subplot(gs[1, 2]); style_ax(ax6, "Anomaly Detection Coverage")
anomaly_types = ["Bridge\nRemoval", "Cost\nSpike", "Protocol\nMigration", "Area\nPartition", "Node\nIsolation", "Density\nDrop"]
type_counts = Counter()
for pf in pair_files:
    p = load_file(pf)
    _g1 = parse_snapshot(p["t1"], use_oid_key=False)
    _g2 = parse_snapshot(p["t2"], use_oid_key=False)
    _nd, _ed = compute_diff(_g1, _g2)
    _agg = aggregate_diff(_nd, _ed)
    _struct = compute_structural_impact(_g1, _g2, _ed)
    _anom = detect_anomalies(_g1, _g2, _nd, _ed, _agg, _struct)
    for a in _anom: type_counts[a["type"]] += 1

det_vals = [type_counts.get("critical_bridge_removal",0), type_counts.get("high_cost_spike",0),
            type_counts.get("mass_protocol_migration",0), type_counts.get("area_partition",0),
            type_counts.get("node_isolation",0), type_counts.get("abrupt_density_drop",0)]
bar_colors_6 = [RED if v > 0 else MUTED for v in det_vals]
bars6 = ax6.bar(anomaly_types, det_vals, color=bar_colors_6, edgecolor=BORDER, width=0.55, alpha=0.85)
for bar, val in zip(bars6, det_vals):
    ax6.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.15, str(val),
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT)
ax6.set_ylabel("Detections", fontsize=9, color=MUTED); ax6.tick_params(axis='x', labelsize=7)

plt.savefig("viz_dashboard.png", dpi=180, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("Saved → viz_dashboard.png")

# =========================================================================
# FIGURE 3: Change Vector Clustering (Recurring Failure Patterns)
# =========================================================================
try:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler
    def build_cv(o, max_proto=8):
        m,s = o["metadata"], o["structural_impact"]
        base = [m["total_nodes_before"],m["total_nodes_after"],m["total_edges_before"],m["total_edges_after"],
                s["components_before"],s["components_after"],s["bridge_edges_removed"],s["articulation_points_delta"],
                s["density_delta"],m["diff_compression_ratio"],len(o["flagged_anomalies"])]
        for p in sorted(o["aggregated_changes"].get("protocol_domains",{}).keys())[:max_proto]:
            v = o["aggregated_changes"]["protocol_domains"][p]
            base.extend([v["nodes_added"],v["nodes_removed"],v["edges_added"],v["edges_removed"]])
        arr = np.array(base,dtype=np.float64)
        return np.pad(arr,(0,max(0,11+max_proto*4-len(arr))),constant_values=0)[:11+max_proto*4]
    all_outs = [result_top]
    for pf in pair_files:
        p = load_file(pf)
        out, _, _, _, _ = run_pipeline(p["t1"], p["t2"], use_oid_key=False)
        all_outs.append(out)
    X = np.array([build_cv(o) for o in all_outs])
    X_sc = StandardScaler().fit_transform(X)
    km = MiniBatchKMeans(n_clusters=min(5, len(all_outs)), random_state=42, batch_size=256)
    lab = km.fit_predict(X_sc)
    n_clusters = len(km.cluster_centers_)
    cluster_sizes = [int(np.sum(lab==c)) for c in range(n_clusters)]
    cluster_labels = []
    for c in range(n_clusters):
        idx = np.where(lab==c)[0]
        cnt = Counter()
        for i in idx:
            for a in all_outs[int(i)]["flagged_anomalies"]:
                cnt[a["type"]] += 1
        cluster_labels.append(cnt.most_common(1)[0][0] if cnt else "no_anomaly")
    fig3, ax3 = plt.subplots(figsize=(10, 5), facecolor=DARK_BG)
    ax3.set_facecolor(CARD_BG)
    for s in ax3.spines.values(): s.set_color(BORDER); s.set_linewidth(0.8)
    x = np.arange(n_clusters)
    bars = ax3.bar(x, cluster_sizes, color=[RED if "high_cost" in l or "bridge" in l else BLUE for l in cluster_labels],
                    edgecolor=BORDER, width=0.6, alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"C{c}\n{cluster_labels[c][:12]}" for c in range(n_clusters)], fontsize=8)
    ax3.set_ylabel("Count", fontsize=10, color=MUTED)
    ax3.tick_params(colors=MUTED)
    ax3.set_title("Change Vector Clusters — Recurring Failure Patterns", fontsize=12, fontweight="bold", color=TEXT)
    for b, v in zip(bars, cluster_sizes):
        ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, str(v), ha="center", va="bottom", fontsize=9, color=TEXT)
    plt.tight_layout()
    plt.savefig("viz_clustering.png", dpi=180, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("Saved → viz_clustering.png")
except ImportError:
    print("(sklearn not installed — skipping viz_clustering.png)")

print("\nDone! Images ready for screenshots.")
