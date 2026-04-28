"""
Per-event significance scoring — model-driven ranking before the LLM (Selector direction).

v1: **Heuristic scorer** — mirrors pipeline priorities (bridges, cost spikes, isolation) + anomaly overlap.
     Produces scores in [0, 1] so the same contract works when swapped for a trained model.

v2: Train `sklearn` or GNN on timestamped labels; call `predict_proba` and assign to `significance_score`.
"""
from __future__ import annotations
from typing import Any, Optional

import numpy as np

from pipeline import Graph, build_undirected_adj
from significance_events import AtomicChangeEvent


SCORER_VERSION_HEURISTIC = "heuristic_v1"


def _norm_edge_pair(loc: dict[str, Any]) -> Optional[tuple[str, str]]:
    s, t = loc.get("source"), loc.get("target")
    if s is None or t is None:
        return None
    return tuple(sorted((str(s), str(t))))


def _event_matches_anomaly(ev: AtomicChangeEvent, anomaly: dict[str, Any]) -> bool:
    at = anomaly.get("type", "")
    rel = list(anomaly.get("related_entities") or [])
    rel_set = {str(x) for x in rel}

    if ev.entity_kind == "node":
        if ev.entity_key in rel_set:
            return True
        if at == "node_isolation" and ev.change_type == "node_removed":
            return ev.entity_key in rel_set
        return False

    if ev.entity_kind == "edge":
        ek = str(ev.entity_key)
        if ek in rel_set:
            return True
        pair = _norm_edge_pair(ev.location)
        if at == "critical_bridge_removal" and len(rel) >= 2:
            bp = tuple(sorted((str(rel[0]), str(rel[1]))))
            if pair == bp:
                return True
        if at == "high_cost_spike" and ev.change_type == "edge_modified":
            return ek in rel_set or str(ev.location.get("edge_ref", "")) in rel_set
        if at == "area_partition" and ev.location.get("area") in rel_set:
            return True

    return False


def _degree(g: Graph, node_id: str) -> int:
    adj = build_undirected_adj(g)
    return len(adj.get(node_id, set()))


def heuristic_score_event(
    ev: AtomicChangeEvent,
    *,
    g1: Graph,
    g2: Graph,
    pipeline_output: dict[str, Any],
) -> float:
    """Single-event score in [0, 1] — interpretable baseline until trained model ships."""
    struct = pipeline_output.get("structural_impact", {})
    anomalies = pipeline_output.get("flagged_anomalies", [])

    s = 0.08
    ct = ev.change_type

    if ct == "edge_removed":
        s = 0.38
        pair = _norm_edge_pair(ev.location)
        for br in struct.get("removed_bridges_list", []):
            if len(br) >= 2 and pair == tuple(sorted((str(br[0]), str(br[1])))):
                s = 0.94
                break

    elif ct == "edge_added":
        s = 0.14
        src, tgt = ev.location.get("source"), ev.location.get("target")
        if src and tgt:
            d = max(_degree(g2, str(src)), _degree(g2, str(tgt)))
            s = min(0.35, 0.14 + 0.02 * min(d, 10))

    elif ct == "edge_modified":
        prop = ev.detail.get("property") or ev.location.get("property")
        if prop == "cost":
            s = 0.22
            old = ev.detail.get("old")
            new = ev.detail.get("new")
            try:
                if old and float(old) > 0 and float(new) / float(old) > 10:
                    s = 0.93
            except (TypeError, ValueError):
                pass
        elif prop in ("area", "protocol"):
            s = 0.28

    elif ct == "node_removed":
        s = 0.42

    elif ct == "node_added":
        s = 0.12

    elif ct == "node_modified":
        prop = ev.detail.get("property")
        if prop == "protocol":
            s = 0.48
        elif prop == "areas":
            s = 0.32
        else:
            s = 0.2

    for a in anomalies:
        if _event_matches_anomaly(ev, a):
            s = max(s, 0.88)
            break

    if struct.get("component_fragmentation_detected") and ct in ("edge_removed", "node_removed"):
        s = min(1.0, s + 0.08)

    return float(round(min(1.0, max(0.0, s)), 4))


def score_events_heuristic(
    events: list[AtomicChangeEvent],
    *,
    g1: Graph,
    g2: Graph,
    pipeline_output: dict[str, Any],
) -> None:
    """Mutates events in place — fills significance_score."""
    for ev in events:
        ev.significance_score = heuristic_score_event(ev, g1=g1, g2=g2, pipeline_output=pipeline_output)


def rank_events_for_llm(
    events: list[AtomicChangeEvent],
    *,
    min_score: float = 0.12,
    top_k: int = 48,
) -> list[AtomicChangeEvent]:
    """Pre-filter + sort descending by significance (Tony step 4)."""
    scored = [e for e in events if e.significance_score is not None and e.significance_score >= min_score]
    scored.sort(key=lambda e: float(e.significance_score or 0.0), reverse=True)
    return scored[:top_k]


def events_to_ranked_payload(events: list[AtomicChangeEvent]) -> list[dict[str, Any]]:
    """Compact records for LLM JSON."""
    out = []
    for e in events:
        d = e.to_json_dict()
        out.append(
            {
                "event_id": d["event_id"],
                "significance_score": d["significance_score"],
                "change_type": d["change_type"],
                "ts_unix": d["ts_unix"],
                "location": d["location"],
                "detail": d.get("detail") or {},
            }
        )
    return out


def attach_ranked_significance(
    significance_block: dict[str, Any],
    ranked: list[AtomicChangeEvent],
    *,
    scorer_method: str,
    min_score: float,
    top_k: int,
) -> None:
    significance_block["ranked_for_llm"] = events_to_ranked_payload(ranked)
    significance_block["scorer"] = {
        "method": scorer_method,
        "version": SCORER_VERSION_HEURISTIC if scorer_method == "heuristic" else scorer_method,
        "min_score": min_score,
        "top_k": top_k,
        "event_count_total": len(significance_block.get("events", [])),
        "event_count_ranked": len(ranked),
    }
    significance_block["note"] = (
        "significance_score from heuristic_v1 until trained model; LLM should prioritize ranked_for_llm."
    )


# --- Training hook: weak labels from existing anomaly engine (proxy until incident labels) ---


def weak_label_from_anomalies(
    events: list[AtomicChangeEvent],
    pipeline_output: dict[str, Any],
) -> np.ndarray:
    """1 if event matches any flagged anomaly, else 0 — for sklearn pre-training."""
    anoms = pipeline_output.get("flagged_anomalies", [])
    y = np.zeros(len(events), dtype=np.int64)
    for i, ev in enumerate(events):
        for a in anoms:
            if _event_matches_anomaly(ev, a):
                y[i] = 1
                break
    return y


def score_events_sklearn(
    events: list[AtomicChangeEvent],
    *,
    g1: Graph,
    g2: Graph,
    pipeline_output: dict[str, Any],
    model_path: str,
) -> bool:
    """
    Load sklearn model (joblib) with keys model:Classifier, feature_dim:int.
    Returns True if scores applied; False → caller should fall back to heuristic.
    """
    from pathlib import Path

    if not Path(model_path).is_file():
        return False
    try:
        import joblib
        from event_features import stack_event_features, FEATURE_DIM

        bundle = joblib.load(model_path)
        model = bundle.get("model")
        fd = bundle.get("feature_dim", FEATURE_DIM)
        if model is None:
            return False
        X = stack_event_features(events, g1=g1, g2=g2, pipeline_output=pipeline_output)
        if X.shape[0] == 0:
            return False
        if X.shape[1] != fd:
            return False
        proba = model.predict_proba(X)
        col = 1 if proba.shape[1] > 1 else 0
        for i, ev in enumerate(events):
            ev.significance_score = float(round(float(proba[i, col]), 4))
        return True
    except Exception:
        return False


def apply_significance(
    events: list[AtomicChangeEvent],
    *,
    g1: Graph,
    g2: Graph,
    pipeline_output: dict[str, Any],
    sklearn_model_path: Optional[str] = None,
) -> str:
    """
    Try sklearn model first; else heuristic. Returns method name for metadata.
    """
    if sklearn_model_path and score_events_sklearn(
        events, g1=g1, g2=g2, pipeline_output=pipeline_output, model_path=sklearn_model_path
    ):
        return "sklearn_trained"
    score_events_heuristic(events, g1=g1, g2=g2, pipeline_output=pipeline_output)
    return "heuristic"
