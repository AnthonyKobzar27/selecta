"""
Graph-centric pipeline — significance-first (Selector): diff → atomic events → scored & ranked → LLM-ready.

Passive GCN is optional (default off); primary model path is per-event significance scoring.
"""
from __future__ import annotations
import time
from typing import Any, Optional

from pipeline import run_pipeline, Graph, NodeDiff, EdgeDiff
from change_subgraph import build_change_subgraph
from graph_model import encode_graph_pair
from model_hints import build_model_hints_v1
from significance_events import extract_atomic_events_pairwise, attach_significance_block
from significance_scorer import (
    apply_significance,
    rank_events_for_llm,
    attach_ranked_significance,
)


def run_graph_centric_pipeline(
    t1_raw: list,
    t2_raw: list,
    *,
    use_oid_key: bool = True,
    use_passive_gcn: bool = False,
    k_hop: int = 2,
    max_nodes: int = 10_000,
    graph_timeout_s: float = 120.0,
    significance_sklearn_model_path: Optional[str] = None,
    significance_min_score: float = 0.12,
    significance_top_k: int = 48,
) -> tuple[dict[str, Any], Graph, Graph, NodeDiff, EdgeDiff]:
    """
    Returns (merged_dict, g1, g2, nd, ed).

    Merged dict leads with model-driven **significance** (ranked events), then optional passive GCN block,
    then standard pipeline keys.
    """
    t_graph0 = time.perf_counter()
    output, g1, g2, nd, ed = run_pipeline(t1_raw, t2_raw, use_oid_key=use_oid_key)

    # --- Significance path (Tony: model scores before LLM) ---
    atomic = extract_atomic_events_pairwise(nd, ed, t2_raw=t2_raw, pair_id="pairwise")
    scorer_method = apply_significance(
        atomic,
        g1=g1,
        g2=g2,
        pipeline_output=output,
        sklearn_model_path=significance_sklearn_model_path,
    )
    ranked = rank_events_for_llm(
        atomic, min_score=significance_min_score, top_k=significance_top_k
    )

    merged: dict[str, Any] = {}
    merged["significance"] = {
        "schema_version": "1",
        "atomic_unit": "per_change_event",
        "events": [e.to_json_dict() for e in atomic],
    }
    attach_ranked_significance(
        merged["significance"],
        ranked,
        scorer_method=scorer_method,
        min_score=significance_min_score,
        top_k=significance_top_k,
    )

    # --- Optional passive GCN (not the product significance model) ---
    graph_encode: dict[str, Any] = {}
    graph_signal_status = "tabular_only"
    sub = None
    graph_ms = 0
    if use_passive_gcn:
        sub = build_change_subgraph(
            g1, g2, nd, ed, k_hop=k_hop, max_nodes=max_nodes, seed=42
        )
        try:
            if time.perf_counter() - t_graph0 > graph_timeout_s:
                raise TimeoutError("graph stage budget exceeded")
            graph_encode = encode_graph_pair(
                g1, g2, sub.node_ids, sub.g1_nx, sub.g2_nx
            )
            graph_signal_status = "ok"
        except Exception:
            graph_encode = {}
            graph_signal_status = "tabular_only"
        if not graph_encode or "delta" not in graph_encode:
            graph_signal_status = "tabular_only"
        graph_ms = int((time.perf_counter() - t_graph0) * 1000)
    else:
        # Light subgraph for hints only (no GCN forward)
        sub = build_change_subgraph(
            g1, g2, nd, ed, k_hop=k_hop, max_nodes=max_nodes, seed=42
        )

    hints = build_model_hints_v1(
        output,
        sub,
        graph_encode if graph_signal_status == "ok" else None,
        graph_signal_status=graph_signal_status,
    )

    graph_model_block: dict[str, Any] = {
        "version": "1",
        "role": "passive_context_encoder_optional",
        "enabled": use_passive_gcn,
        "encoder": graph_encode
        if use_passive_gcn and graph_signal_status == "ok"
        else {"status": "skipped" if not use_passive_gcn else graph_signal_status},
        "subgraph_contract": {
            "n_nodes": len(sub.node_ids),
            "n_edges_t1": sub.n_edges_t1,
            "n_edges_t2": sub.n_edges_t2,
            "truncation_ratio": sub.truncation_ratio,
            "k_hop": sub.k_hop,
            "max_nodes": sub.max_nodes,
        },
        "timing_ms_graph_stage": graph_ms,
    }

    merged["graph_model"] = graph_model_block
    merged["model_hints"] = hints
    merged.update(output)
    return merged, g1, g2, nd, ed
