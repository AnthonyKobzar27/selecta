"""
inference.py
------------
Rolling-window inference for RemovalPredictor.

How it works:
  1. Call score_snapshot(t1_raw) — the model assigns P(removed) to every
     node and edge currently in the graph.
  2. Call diff_and_rank(t1_raw, t2_raw) — runs the diff, fetches the
     pre-computed removal probabilities for each entity that actually changed,
     and returns them ranked by score.
  3. Call format_for_llm(scored_events) — produces the text block for the LLM.

The significance score for any change event is exactly the model's predicted
P(entity removed) computed from the graph state BEFORE the change. No rules.

Usage:
    scorer = RollingWindowInference.from_checkpoint("GNN/temporal_gnn.pt")
    report = scorer.run(t1_raw, t2_raw, timestamp=time.time())
    print(report)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from GNN.temporal_model import RemovalPredictor
from GNN.change_extractor import (
    extract_entity_samples,
    extract_scored_diff,
    extract_node_feat,
    extract_edge_feat,
    _build_nx,
    _structural_context,
    NODE_FEAT_DIM,
    EDGE_FEAT_DIM,
)
from pipeline import parse_snapshot, get_all_edges


# ─── Scorer ───────────────────────────────────────────────────────────────────

class RollingWindowInference:
    """
    Wraps RemovalPredictor for live inference over snapshot diffs.

    Args:
        model       : trained RemovalPredictor
        top_k       : max events to include in LLM report
        threshold   : minimum score to include
        device_str  : "cpu" or "cuda"
    """

    def __init__(
        self,
        model: RemovalPredictor,
        top_k: int       = 50,
        threshold: float = 0.15,
        device_str: str  = "cpu",
    ):
        self.model     = model
        self.top_k     = top_k
        self.threshold = threshold
        self.device    = torch.device(device_str)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        top_k: int       = 50,
        threshold: float = 0.15,
        device_str: str  = "cpu",
        **model_kwargs,
    ) -> "RollingWindowInference":
        model = RemovalPredictor(**model_kwargs)
        state = torch.load(checkpoint_path, map_location=device_str)
        model.load_state_dict(state)
        model.eval()
        return cls(model, top_k=top_k, threshold=threshold, device_str=device_str)

    # ── Score every entity in a snapshot ─────────────────────────────────────

    def score_snapshot(
        self,
        t_raw: list,
        timestamp: float | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """
        Run the model over all entities in a snapshot.

        Returns:
            node_scores : {node_id: P(removed)}
            edge_scores : {edge_id: P(removed)}
        """
        ts = timestamp or time.time()
        node_samples, edge_samples = extract_entity_samples(t_raw, t_raw, timestamp=ts)

        node_scores: dict[str, float] = {}
        edge_scores: dict[str, float] = {}

        if node_samples:
            nf = torch.tensor(
                np.stack([s["feat"] for s in node_samples]),
                dtype=torch.float32, device=self.device,
            )
            probs = self.model.predict_node_proba(nf).cpu().tolist()
            for s, p in zip(node_samples, probs):
                node_scores[s["node_id"]] = float(p)

        if edge_samples:
            ef = torch.tensor(
                np.stack([s["feat"] for s in edge_samples]),
                dtype=torch.float32, device=self.device,
            )
            probs = self.model.predict_edge_proba(ef).cpu().tolist()
            for s, p in zip(edge_samples, probs):
                edge_scores[s["edge_id"]] = float(p)

        return node_scores, edge_scores

    # ── Diff + rank ───────────────────────────────────────────────────────────

    def diff_and_rank(
        self,
        t1_raw: list,
        t2_raw: list,
        timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Score every entity in t1, compute diff, and return only the
        entities that actually changed — ranked by their pre-change
        removal probability.
        """
        ts = timestamp or time.time()
        node_scores, edge_scores = self.score_snapshot(t1_raw, timestamp=ts)
        events = extract_scored_diff(t1_raw, t2_raw, node_scores, edge_scores, timestamp=ts)
        return events

    # ── LLM formatting ────────────────────────────────────────────────────────

    def format_for_llm(
        self,
        events: list[dict[str, Any]],
        window_label: str = "",
    ) -> str:
        filtered = [e for e in events if e["score"] >= self.threshold]
        filtered = filtered[: self.top_k]

        def _tier(score):
            return "HIGH" if score >= 0.70 else ("MEDIUM" if score >= 0.30 else "LOW")

        high   = [e for e in filtered if _tier(e["score"]) == "HIGH"]
        medium = [e for e in filtered if _tier(e["score"]) == "MEDIUM"]
        low    = [e for e in filtered if _tier(e["score"]) == "LOW"]
        suppressed = len(events) - len(filtered)

        if not window_label and events:
            import datetime
            dt = datetime.datetime.fromtimestamp(events[0]["timestamp"], tz=datetime.timezone.utc)
            window_label = dt.strftime("%Y-%m-%d %H:%M UTC")

        def _fmt(e: dict) -> str:
            flags = []
            if e.get("is_bridge"): flags.append("bridge")
            if e.get("is_ap"):     flags.append("AP")
            flag_str = f"  ({', '.join(flags)})" if flags else ""
            entity = (f"{e['src_id']} ↔ {e['dst_id']}"
                      if e["src_id"] != e["dst_id"] else e["src_id"])
            extra = ""
            if "cost_before" in e and "cost_after" in e:
                delta = e["cost_after"] - e["cost_before"]
                extra = f"  cost {e['cost_before']}→{e['cost_after']} ({delta:+d})"
            return f"  [{e['score']:.2f}] {e['change_type']:<22} {entity}{flag_str}{extra}"

        lines = [
            f"Network changes [{window_label}]",
            f"Score = P(entity removed) predicted from structural features at t1. "
            f"No hand-coded rules.",
            "",
        ]

        if high:
            lines.append("HIGH — predicted removal probability ≥ 0.70:")
            lines.extend(_fmt(e) for e in high)
            lines.append("")

        if medium:
            lines.append("MEDIUM — 0.30 to 0.70:")
            lines.extend(_fmt(e) for e in medium)
            lines.append("")

        n_hidden = len(low) + suppressed
        if n_hidden:
            lines.append(f"LOW / suppressed: {n_hidden} event(s) below threshold {self.threshold:.2f}")
            lines.append("")

        if events:
            lines.append(f"Total: {len(events)} changed entities — "
                         f"HIGH={len(high)}  MED={len(medium)}  LOW/suppressed={n_hidden}")

        return "\n".join(lines)

    # ── One-call convenience ──────────────────────────────────────────────────

    def run(
        self,
        t1_raw: list,
        t2_raw: list,
        timestamp: float | None = None,
    ) -> str:
        events = self.diff_and_rank(t1_raw, t2_raw, timestamp=timestamp)
        return self.format_for_llm(events)


# ─── CLI demo ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    checkpoint = Path(__file__).parent / "temporal_gnn.pt"
    pairs_dir  = Path(__file__).parent.parent / "data 2" / "synthetic_training_pairs" / "synthetic_pairs"

    if not checkpoint.exists():
        print(f"No checkpoint at {checkpoint} — run temporal_train.py first.")
        raise SystemExit(1)

    scorer = RollingWindowInference.from_checkpoint(checkpoint)

    pair_file = sorted(pairs_dir.glob("pair_*.json"))[-1]
    with open(pair_file) as f:
        data = json.load(f)

    print(f"Running inference on {pair_file.name}\n")
    report = scorer.run(data["t1"], data["t2"], timestamp=time.time())
    print(report)
