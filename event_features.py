"""
Fixed-size feature vectors per atomic event — for sklearn / future GNN input.
"""
from __future__ import annotations
import numpy as np

from pipeline import Graph, build_undirected_adj
from significance_events import AtomicChangeEvent

FEATURE_DIM = 16


def _degree(g: Graph, node_id: str) -> int:
    return len(build_undirected_adj(g).get(node_id, set()))


def _norm_edge_pair(loc: dict) -> tuple[str, str] | None:
    s, t = loc.get("source"), loc.get("target")
    if s is None or t is None:
        return None
    return tuple(sorted((str(s), str(t))))


def event_to_feature_vector(
    ev: AtomicChangeEvent,
    *,
    g1: Graph,
    g2: Graph,
    pipeline_output: dict,
) -> np.ndarray:
    """Dense vector for ML — keep in sync with training scripts."""

    v = np.zeros(FEATURE_DIM, dtype=np.float64)
    struct = pipeline_output.get("structural_impact", {})

    type_idx = {
        "node_added": 0,
        "node_removed": 1,
        "node_modified": 2,
        "edge_added": 3,
        "edge_removed": 4,
        "edge_modified": 5,
    }.get(ev.change_type, 6)
    v[0] = type_idx / 6.0
    v[1] = 1.0 if ev.entity_kind == "edge" else 0.0

    loc = ev.location
    src, tgt = loc.get("source"), loc.get("target")
    if src and tgt:
        v[2] = min(_degree(g1, str(src)) / 50.0, 1.0)
        v[3] = min(_degree(g1, str(tgt)) / 50.0, 1.0)
        v[4] = min(_degree(g2, str(src)) / 50.0, 1.0)
        v[5] = min(_degree(g2, str(tgt)) / 50.0, 1.0)

    pair: tuple[str, str] | None = _norm_edge_pair(loc)
    br_hit = 0.0
    if pair:
        for br in struct.get("removed_bridges_list", []):
            if len(br) >= 2 and pair == tuple(sorted((str(br[0]), str(br[1])))):
                br_hit = 1.0
                break
    v[6] = br_hit

    if ev.detail.get("property") == "cost":
        old, new = ev.detail.get("old"), ev.detail.get("new")
        try:
            if old and float(old) > 0:
                v[7] = min(float(new) / float(old) / 20.0, 1.0)
        except (TypeError, ValueError):
            pass

    v[8] = min(float(struct.get("components_after", 0)) / 100.0, 1.0)
    v[9] = min(abs(float(struct.get("density_delta", 0))) * 100.0, 1.0)
    v[10] = 1.0 if struct.get("component_fragmentation_detected") else 0.0

    proto = str(loc.get("protocol", "")).lower()
    v[11] = 1.0 if "ospf" in proto else 0.0
    v[12] = 1.0 if "isis" in proto or "is-is" in proto else 0.0
    v[13] = 1.0 if "bgp" in proto else 0.0

    return v


def stack_event_features(
    events: list[AtomicChangeEvent],
    *,
    g1: Graph,
    g2: Graph,
    pipeline_output: dict,
) -> np.ndarray:
    if not events:
        return np.zeros((0, FEATURE_DIM))
    rows = [event_to_feature_vector(e, g1=g1, g2=g2, pipeline_output=pipeline_output) for e in events]
    return np.vstack(rows)
