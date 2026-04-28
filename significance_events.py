"""
Per-event significance schema — aligned with Selector product direction.

- Atomic unit: one individual change (edge cost tick, node down, etc.).
- v1: pairwise snapshot diff → list of structured events (timestamp + graph location + score slot).
- Trained model fills significance_score in [0, 1]; until then score is None.
- Cluster/domain rollup for reports is a separate aggregation step (not scored at atomic level only).

Ground truth for training: timestamped external events (incidents, correlations) — not defined here.
"""
from __future__ import annotations
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional

from pipeline import NodeDiff, EdgeDiff


SCHEMA_VERSION = "1"


def _max_ts_from_snapshot_raw(raw: list[dict]) -> Optional[float]:
    """Best-effort observation time for t2 (for windowed / temporal v2 consumption)."""
    best: Optional[float] = None
    for obj in raw:
        if not isinstance(obj, dict):
            continue
        ts = obj.get("timestamp")
        if ts is None:
            continue
        try:
            v = float(ts)
        except (TypeError, ValueError):
            continue
        if best is None or v > best:
            best = v
    return best


def _stable_event_id(parts: tuple[str, ...]) -> str:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return f"evt_{h}"


@dataclass
class AtomicChangeEvent:
    """
    One scored (or to-be-scored) unit. Temporal models consume lists of these ordered by ts_unix.
    """

    event_id: str
    ts_unix: Optional[float]
    change_type: str
    entity_kind: str  # "node" | "edge"
    entity_key: str  # node name, or edge oid / src|tgt|proto key
    location: dict[str, Any]  # graph coordinates for joins — OSPF area, endpoints, protocol, etc.
    significance_score: Optional[float]  # [0, 1] once trained; None = not scored yet
    detail: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_json_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def extract_atomic_events_pairwise(
    nd: NodeDiff,
    ed: EdgeDiff,
    *,
    t2_raw: Optional[list] = None,
    pair_id: str = "pair",
    observation_ts_unix: Optional[float] = None,
) -> list[AtomicChangeEvent]:
    """
    Flatten NodeDiff/EdgeDiff into atomic events for per-event significance scoring.

    observation_ts_unix: defaults to max timestamp found in t2_raw if provided.
    """
    ts = observation_ts_unix
    if ts is None and t2_raw is not None:
        ts = _max_ts_from_snapshot_raw(t2_raw)

    events: list[AtomicChangeEvent] = []

    for n in nd.added:
        ek = n.id
        eid = _stable_event_id((pair_id, "node_added", ek))
        events.append(
            AtomicChangeEvent(
                event_id=eid,
                ts_unix=ts,
                change_type="node_added",
                entity_kind="node",
                entity_key=ek,
                location={"node_id": ek, "protocols": sorted(n.protocol), "areas": sorted(n.areas)},
                significance_score=None,
                detail={},
            )
        )

    for n in nd.removed:
        ek = n.id
        eid = _stable_event_id((pair_id, "node_removed", ek))
        events.append(
            AtomicChangeEvent(
                event_id=eid,
                ts_unix=ts,
                change_type="node_removed",
                entity_kind="node",
                entity_key=ek,
                location={"node_id": ek},
                significance_score=None,
                detail={},
            )
        )

    for pc in nd.modified:
        ek = pc.entity_id
        eid = _stable_event_id((pair_id, "node_modified", ek, pc.property_name))
        events.append(
            AtomicChangeEvent(
                event_id=eid,
                ts_unix=ts,
                change_type="node_modified",
                entity_kind="node",
                entity_key=ek,
                location={"node_id": ek, "property": pc.property_name},
                significance_score=None,
                detail={"old": pc.old_value, "new": pc.new_value, "property": pc.property_name},
            )
        )

    for e in ed.added:
        ek = e.oid or f"{e.source}|{e.target}|{e.protocol}"
        eid = _stable_event_id((pair_id, "edge_added", ek))
        events.append(
            AtomicChangeEvent(
                event_id=eid,
                ts_unix=ts,
                change_type="edge_added",
                entity_kind="edge",
                entity_key=ek,
                location={
                    "edge_id": e.oid,
                    "source": e.source,
                    "target": e.target,
                    "protocol": e.protocol,
                    "area": e.area,
                    "cost": e.cost,
                },
                significance_score=None,
                detail={},
            )
        )

    for e in ed.removed:
        ek = e.oid or f"{e.source}|{e.target}|{e.protocol}"
        eid = _stable_event_id((pair_id, "edge_removed", ek))
        events.append(
            AtomicChangeEvent(
                event_id=eid,
                ts_unix=ts,
                change_type="edge_removed",
                entity_kind="edge",
                entity_key=ek,
                location={
                    "edge_id": e.oid,
                    "source": e.source,
                    "target": e.target,
                    "protocol": e.protocol,
                    "area": e.area,
                    "cost": e.cost,
                },
                significance_score=None,
                detail={},
            )
        )

    for pc in ed.modified:
        eid = _stable_event_id((pair_id, "edge_modified", pc.entity_id, pc.property_name))
        events.append(
            AtomicChangeEvent(
                event_id=eid,
                ts_unix=ts,
                change_type="edge_modified",
                entity_kind="edge",
                entity_key=str(pc.entity_id),
                location={"property": pc.property_name, "edge_ref": pc.entity_id},
                significance_score=None,
                detail={"old": pc.old_value, "new": pc.new_value, "property": pc.property_name},
            )
        )

    return events


def events_to_jsonable(events: list[AtomicChangeEvent]) -> list[dict[str, Any]]:
    return [e.to_json_dict() for e in events]


def attach_significance_block(
    result_dict: dict[str, Any],
    events: list[AtomicChangeEvent],
) -> None:
    """Mutates result_dict in place — prefix-friendly block for API responses."""
    result_dict["significance"] = {
        "schema_version": SCHEMA_VERSION,
        "atomic_unit": "per_change_event",
        "events": events_to_jsonable(events),
        "note": "significance_score filled by trained model; None until then.",
    }


def aggregate_event_scores_by_key(
    events: list[AtomicChangeEvent],
    key_fn: Callable[[AtomicChangeEvent], str],
) -> list[dict[str, Any]]:
    """
    Separate summarization step: group events (e.g. by OSPF area) and roll scores up.
    key_fn: e.g. lambda e: e.location.get('area') or 'global'
    """
    buckets: dict[str, list[AtomicChangeEvent]] = defaultdict(list)
    for e in events:
        buckets[key_fn(e)].append(e)

    out = []
    for k, evs in sorted(buckets.items()):
        scores = [e.significance_score for e in evs if e.significance_score is not None]
        agg = max(scores) if scores else None
        out.append(
            {
                "group_key": k,
                "event_count": len(evs),
                "max_score": agg,
                "event_ids": [e.event_id for e in evs],
            }
        )
    return out
