"""
Repeatable baseline: measure_run_pipeline — runtime, memory, sizes, MST flag.
"""
from __future__ import annotations
import json
import sys
import time
import tracemalloc
from typing import Any, Callable

from pipeline import run_pipeline


def _peak_rss_mb() -> float:
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == "darwin":
            return ru.ru_maxrss / (1024 * 1024)
        return ru.ru_maxrss / 1024
    except Exception:
        return 0.0


def measure_run_pipeline(
    t1_raw: list,
    t2_raw: list,
    *,
    use_oid_key: bool = True,
    runner: Callable | None = None,
) -> dict[str, Any]:
    """
    Baseline metrics for diff (or graph-centric) runs.

    runner: if None, uses pipeline.run_pipeline. Pass graph_centric_pipeline.run_graph_centric_pipeline
            to measure the full graph-first pipeline.
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    run = runner or run_pipeline
    result = run(t1_raw, t2_raw, use_oid_key=use_oid_key)
    output = result[0] if isinstance(result, tuple) else result
    wall_ms = int((time.perf_counter() - t0) * 1000)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    m = output.get("metadata", {})
    ser = json.dumps(output, default=str)
    n_nodes = m.get("total_nodes_before", 0)
    mst_computed = "mst_node_importance" in output and n_nodes <= 50_000

    return {
        "wall_time_ms": wall_ms,
        "pipeline_reported_ms": m.get("execution_time_ms", wall_ms),
        "peak_tracemalloc_mb": round(peak / (1024 * 1024), 4),
        "peak_rss_mb_approx": round(_peak_rss_mb(), 4),
        "nodes_before": m.get("total_nodes_before"),
        "nodes_after": m.get("total_nodes_after"),
        "edges_before": m.get("total_edges_before"),
        "edges_after": m.get("total_edges_after"),
        "mst_computed": mst_computed,
        "serialized_output_bytes": len(ser.encode("utf-8")),
        "output": output,
    }
