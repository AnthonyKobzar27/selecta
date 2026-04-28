"""
Change-induced subgraph extraction — single contract for graph model + hints.

Hard cap, deterministic neighbor order, truncation_ratio logging.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

import networkx as nx

from pipeline import Graph, NodeDiff, EdgeDiff, build_undirected_adj, get_all_edges


@dataclass
class ChangeSubgraphResult:
    """Result of build_change_subgraph — use everywhere graph structure is needed."""

    node_ids: list[str]
    truncation_ratio: float
    k_hop: int
    max_nodes: int
    g1_nx: nx.Graph
    g2_nx: nx.Graph
    n_edges_t1: int
    n_edges_t2: int


def _collect_seed_nodes(g1: Graph, g2: Graph, nd: NodeDiff, ed: EdgeDiff) -> set[str]:
    seeds: set[str] = set()
    for n in nd.added:
        seeds.add(n.id)
    for n in nd.removed:
        seeds.add(n.id)
    for n in nd.modified:
        seeds.add(n.entity_id)  # nd.modified contains PropertyChange objects
    for e in ed.added:
        seeds.add(e.source)
        seeds.add(e.target)
    for e in ed.removed:
        seeds.add(e.source)
        seeds.add(e.target)
    for pc in ed.modified:
        for e in get_all_edges(g1):
            oid = e.oid or f"{e.source}->{e.target}"
            if oid == pc.entity_id or pc.entity_id in (e.source, e.target):
                seeds.add(e.source)
                seeds.add(e.target)
                break
        for e in get_all_edges(g2):
            oid = e.oid or f"{e.source}->{e.target}"
            if oid == pc.entity_id or pc.entity_id in (e.source, e.target):
                seeds.add(e.source)
                seeds.add(e.target)
                break
    return seeds


def _union_adj(g1: Graph, g2: Graph) -> dict[str, set[str]]:
    a1, a2 = build_undirected_adj(g1), build_undirected_adj(g2)
    keys = set(a1) | set(a2)
    out: dict[str, set[str]] = {}
    for u in keys:
        s = set(a1.get(u, set())) | set(a2.get(u, set()))
        if s:
            out[u] = s
    return out


def build_change_subgraph(
    g1: Graph,
    g2: Graph,
    nd: NodeDiff,
    ed: EdgeDiff,
    *,
    k_hop: int = 2,
    max_nodes: int = 10_000,
    seed: int = 42,
) -> ChangeSubgraphResult:
    """
    Deterministic k-hop expansion from diff seeds; cap at max_nodes.
    truncation_ratio > 0 only when expansion was cut short by the cap.
    """
    _ = seed  # reserved for future stochastic sampling; BFS order is deterministic
    seeds = _collect_seed_nodes(g1, g2, nd, ed)
    if not seeds:
        # Fallback: sample up to 100 nodes from each graph
        seeds = set(list(g1.nodes.keys())[:50]) | set(list(g2.nodes.keys())[:50])

    adj = _union_adj(g1, g2)
    def k_hop_bfs_limited(max_nodes_limit: int | None) -> set[str]:
        """Multi-source BFS within k_hop; optional stop when len(nodes) reaches cap."""
        dist: dict[str, int] = {}
        dq: deque[str] = deque()
        for s in sorted(seeds):
            if s in adj and s not in dist:
                dist[s] = 0
                dq.append(s)
        while dq:
            if max_nodes_limit is not None and len(dist) >= max_nodes_limit:
                break
            u = dq.popleft()
            if dist[u] >= k_hop:
                continue
            for v in sorted(adj.get(u, ())):
                if v not in dist:
                    if max_nodes_limit is not None and len(dist) >= max_nodes_limit:
                        break
                    dist[v] = dist[u] + 1
                    if dist[v] <= k_hop:
                        dq.append(v)
        return set(dist.keys())

    all_reach = k_hop_bfs_limited(None)
    n_full = max(len(all_reach), 1)
    visited = k_hop_bfs_limited(max_nodes)
    node_ids = sorted(visited)
    truncation_ratio = round(max(0.0, 1.0 - (len(node_ids) / n_full)), 6) if n_full > len(node_ids) else 0.0

    node_set = set(node_ids)

    def induced_nx(g: Graph) -> nx.Graph:
        G = nx.Graph()
        for nid in node_ids:
            if nid in g.nodes:
                G.add_node(nid)
        for e in get_all_edges(g):
            u, v = e.source, e.target
            if u in node_set and v in node_set:
                G.add_edge(u, v, weight=float(max(e.cost, 1)), protocol=e.protocol)
        return G

    g1_nx = induced_nx(g1)
    g2_nx = induced_nx(g2)

    return ChangeSubgraphResult(
        node_ids=node_ids,
        truncation_ratio=truncation_ratio,
        k_hop=k_hop,
        max_nodes=max_nodes,
        g1_nx=g1_nx,
        g2_nx=g2_nx,
        n_edges_t1=g1_nx.number_of_edges(),
        n_edges_t2=g2_nx.number_of_edges(),
    )
