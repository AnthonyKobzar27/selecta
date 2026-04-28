"""
Versioned model_hints for LLM presummary — stable schema v1.
"""
from __future__ import annotations
from typing import Any

SCHEMA_VERSION = "v1"

# Machine-derived tags only (no free-form prose)
ALLOWED_TAGS = frozenset({
    "local_degree_increased_t2",
    "local_degree_decreased_t2",
    "fragmentation_increased",
    "protocol_mix_shifted",
    "embedding_truncated",
    "graph_signal_ok",
    "graph_signal_unavailable",
    "tabular_fallback",
})


def _avg_degree(g_nx) -> float:
    n = g_nx.number_of_nodes()
    if n == 0:
        return 0.0
    return 2.0 * g_nx.number_of_edges() / n


def build_model_hints_v1(
    pipeline_output: dict,
    subgraph_result: Any | None,
    graph_encode: dict | None,
    *,
    graph_signal_status: str,
) -> dict[str, Any]:
    """
    graph_signal_status: "ok" | "tabular_only" | "unavailable"
    """
    tags: list[str] = []
    struct = pipeline_output.get("structural_impact", {})
    meta = pipeline_output.get("metadata", {})

    if graph_signal_status == "ok":
        tags.append("graph_signal_ok")
    elif graph_signal_status == "tabular_only":
        tags.append("tabular_fallback")
    else:
        tags.append("graph_signal_unavailable")
        tags.append("tabular_fallback")

    if subgraph_result and subgraph_result.truncation_ratio > 0.001:
        tags.append("embedding_truncated")

    if struct.get("component_fragmentation_detected"):
        tags.append("fragmentation_increased")

    if subgraph_result:
        d1 = _avg_degree(subgraph_result.g1_nx)
        d2 = _avg_degree(subgraph_result.g2_nx)
        if d2 > d1 + 0.05:
            tags.append("local_degree_increased_t2")
        elif d2 < d1 - 0.05:
            tags.append("local_degree_decreased_t2")

    pd = pipeline_output.get("aggregated_changes", {}).get("protocol_domains", {})
    if len(pd) > 1:
        tags.append("protocol_mix_shifted")

    tags = [t for t in tags if t in ALLOWED_TAGS]
    seen: set[str] = set()
    tags_unique = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            tags_unique.append(t)

    hints: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "graph_signal_status": graph_signal_status,
        "tags": tags_unique,
        "tabular": {
            "anomaly_count": len(pipeline_output.get("flagged_anomalies", [])),
            "components_delta": struct.get("components_after", 0) - struct.get("components_before", 0),
            "density_delta": struct.get("density_delta", 0),
        },
    }

    if subgraph_result:
        hints["subgraph"] = {
            "truncation_ratio": subgraph_result.truncation_ratio,
            "n_nodes": len(subgraph_result.node_ids),
            "k_hop": subgraph_result.k_hop,
        }

    if graph_encode and "delta" in graph_encode:
        hints["graph_delta"] = {
            "method": graph_encode.get("method", "unknown"),
            "l2_norm": graph_encode.get("l2_delta", 0.0),
            "dim": len(graph_encode.get("delta", [])),
        }

    return hints
