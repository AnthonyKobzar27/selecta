"""
churn_summary.py
----------------
Finds the highest-churn snapshot pair from intra_churn.csv,
runs the full graph diff pipeline on it, and sends the result
to Claude for a natural language summary.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python churn_summary.py

    # Or pass key directly:
    python churn_summary.py --api-key sk-ant-...

    # Pick a specific pair instead of auto-selecting the highest churn:
    python churn_summary.py --pair pair_091.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

PAIRS_DIR    = _ROOT / "data 2" / "synthetic_training_pairs" / "synthetic_pairs"
CHURN_CSV    = _ROOT / "CHURN_ANALYSIS" / "output" / "intra_churn.csv"
MODEL        = "claude-sonnet-4-6"


# ─── Pipeline ────────────────────────────────────────────────────────────────

def run_pipeline_on_pair(pair_path: Path) -> tuple[dict, object, object]:
    from graph_centric_pipeline import run_graph_centric_pipeline
    with open(pair_path, encoding="utf-8") as f:
        data = json.load(f)
    output, g1, g2, nd, ed = run_graph_centric_pipeline(
        data["t1"], data["t2"], use_passive_gcn=False
    )
    return output, g1, g2


# ─── Build Claude prompt ─────────────────────────────────────────────────────

def _build_context(output: dict, churn_row: pd.Series | None) -> str:
    """Serialize pipeline output into a compact prompt context block."""
    sig     = output.get("significance", {})
    struct  = output.get("structural_impact", {})
    agg     = output.get("aggregated_changes", {})
    anomalies = output.get("flagged_anomalies", [])
    meta    = output.get("metadata", {})

    top_events = sig.get("ranked_for_llm", [])[:20]

    # Churn scores if available
    churn_block = {}
    if churn_row is not None:
        churn_block = {
            "composite_similarity_score": round(float(churn_row["composite_score"]), 4),
            "node_jaccard":   round(float(churn_row["node_jaccard"]), 4),
            "edge_jaccard":   round(float(churn_row["edge_jaccard"]), 4),
            "spectral_sim":   round(float(churn_row["spectral_sim"]), 4),
            "nodes_removed":  int(churn_row["nodes_removed"]),
            "edges_removed":  int(churn_row["edges_removed"]),
            "nodes_added":    int(churn_row["nodes_added"]),
            "edges_added":    int(churn_row["edges_added"]),
            "snapshot_date":  str(churn_row["date_t1"]),
        }

    context = {
        "churn_metrics": churn_block,
        "graph_scale": {
            "nodes_before": meta.get("n_nodes_t1"),
            "edges_before": meta.get("n_edges_t1"),
            "raw_changes":  meta.get("raw_items"),
        },
        "structural_impact": {
            "bridges_removed":     struct.get("bridge_edges_removed", 0),
            "articulation_points_delta": struct.get("articulation_points_delta", 0),
            "components_before":   struct.get("components_before"),
            "components_after":    struct.get("components_after"),
            "fragmentation":       struct.get("component_fragmentation_detected", False),
            "density_before":      struct.get("density_before"),
            "density_after":       struct.get("density_after"),
            "density_delta":       struct.get("density_delta"),
        },
        "topology_changes": agg.get("topology_changes", {}),
        "cost_changes":     agg.get("config_drift", {}).get("cost_changes", {}),
        "flagged_anomalies": [
            {"type": a["type"], "confidence": a.get("confidence"),
             "detail": a.get("detail", {})}
            for a in anomalies
        ],
        "top_ranked_events": [
            {
                "change_type":       e.get("change_type"),
                "significance_score": e.get("significance_score"),
                "entity_key":        e.get("entity_key"),
                "detail":            e.get("detail", {}),
            }
            for e in top_events
        ],
    }
    return json.dumps(context, indent=2, default=str)


def _build_prompt(context_str: str, pair_name: str) -> str:
    return f"""You are a network operations analyst reviewing a snapshot comparison for {pair_name}.

The data below comes from a graph diff pipeline that compares two consecutive network topology snapshots.
"composite_similarity_score" is a [0,1] measure — lower means more changed between snapshots.
"top_ranked_events" are pre-scored by a significance model (higher score = more operationally important).

Write a crisp, factual summary in three parts:

**1. HEADLINE (1 sentence)**
The single most important thing that happened in this snapshot window.

**2. DIGEST (4–6 sentences)**
What changed operationally? Focus on structural impact: bridge removals, fragmentation, cost spikes, protocol changes.
Distinguish observed facts from structural inferences. Mention the overall churn level.

**3. NOTABLE CHANGES (bullet list)**
Top 5–8 specific changes worth flagging, each labeled [HIGH] / [MEDIUM] / [LOW] based on significance_score.
Format: • [LEVEL] change_type — entity — one-line description of what this means operationally.

Be direct. No filler. If something is structurally critical (bridge removed, network fragmented), say so plainly.

---
{context_str}
---"""


# ─── Call Claude ─────────────────────────────────────────────────────────────

_CLAUDE_BIN = Path.home() / ".cursor" / "extensions"

def _find_claude_cli() -> str | None:
    """Find the claude CLI binary installed by Claude Code extension."""
    import glob
    patterns = [
        str(Path.home() / ".cursor" / "extensions" / "anthropic.claude-code-*" / "resources" / "native-binary" / "claude"),
        "/usr/local/bin/claude",
        "/opt/homebrew/bin/claude",
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    return None


def summarize_with_claude(prompt: str, api_key: str | None = None, stream: bool = True) -> str:
    """
    Call Claude and stream output to stdout as it arrives.
    Uses Claude Code CLI (no API key needed) or falls back to Anthropic SDK.
    """
    import subprocess

    cli = _find_claude_cli()
    if cli:
        proc = subprocess.Popen(
            [cli, "--print", "--output-format", "text"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        proc.stdin.write(prompt)
        proc.stdin.close()

        chunks: list[str] = []
        if stream:
            print()  # newline before streamed output
        for chunk in proc.stdout:
            if stream:
                print(chunk, end="", flush=True)
            chunks.append(chunk)
        proc.wait()
        if stream:
            print()  # final newline
        result = "".join(chunks).strip()
        if result:
            return result

    # Fall back to Anthropic SDK with API key
    if not api_key:
        raise RuntimeError("No Claude CLI found and no ANTHROPIC_API_KEY set.")
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    if stream:
        print()
        result_parts: list[str] = []
        with client.messages.stream(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        ) as s:
            for text in s.text_stream:
                print(text, end="", flush=True)
                result_parts.append(text)
        print()
        return "".join(result_parts)
    else:
        msg = client.messages.create(
            model=MODEL, max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair",    type=str, default=None,
                        help="Specific pair filename, e.g. pair_091.json")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)")
    parser.add_argument("--top-n",  type=int, default=1,
                        help="Which highest-churn pair to pick (1=highest, 2=second, ...)")
    args = parser.parse_args()

    import os
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY", "") or None

    # ── Find highest-churn pair ───────────────────────────────────────────────
    churn_row = None
    if args.pair:
        pair_name = args.pair
        if CHURN_CSV.exists():
            df = pd.read_csv(CHURN_CSV)
            rows = df[df["fname"] == pair_name]
            churn_row = rows.iloc[0] if not rows.empty else None
    else:
        if not CHURN_CSV.exists():
            print(f"No churn CSV at {CHURN_CSV} — run CHURN_ANALYSIS/run_churn.py first")
            sys.exit(1)
        df = pd.read_csv(CHURN_CSV)
        df_sorted = df.sort_values("composite_score")
        idx = min(args.top_n - 1, len(df_sorted) - 1)
        churn_row = df_sorted.iloc[idx]
        pair_name = churn_row["fname"]
        print(f"Selected highest-churn pair: {pair_name}  "
              f"(composite_score={churn_row['composite_score']:.4f}, "
              f"date={churn_row['date_t1']})")

    pair_path = PAIRS_DIR / pair_name
    if not pair_path.exists():
        print(f"Pair file not found: {pair_path}")
        sys.exit(1)

    # ── Run pipeline ──────────────────────────────────────────────────────────
    print(f"Running pipeline on {pair_name}...")
    output, g1, g2 = run_pipeline_on_pair(pair_path)

    anomalies = output.get("flagged_anomalies", [])
    sig        = output.get("significance", {})
    n_events   = len(sig.get("ranked_for_llm", []))
    print(f"  → {n_events} ranked events, {len(anomalies)} flagged anomalies")

    # ── Build prompt + call Claude ────────────────────────────────────────────
    context_str = _build_context(output, churn_row)
    prompt      = _build_prompt(context_str, pair_name)

    divider = "═" * 68
    header  = f"  CHURN SUMMARY — {pair_name}"
    if churn_row is not None:
        header += f"  [{churn_row['date_t1']}]"
    print(f"\n{divider}\n{header}\n{divider}")
    print(f"Calling Claude ({MODEL}) — streaming output:\n")

    summary = summarize_with_claude(prompt, api_key=api_key, stream=True)

    # ── Save ──────────────────────────────────────────────────────────────────
    output_text = f"\n{divider}\n{header}\n{divider}\n\n{summary}\n\n{divider}\n"

    out_path = _ROOT / "CHURN_ANALYSIS" / "output" / f"summary_{pair_name.replace('.json','')}.txt"
    out_path.write_text(output_text)
    print(f"Saved → {out_path}")

    return summary


if __name__ == "__main__":
    main()
