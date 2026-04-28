"""
Ollama-powered LLM summarization for Network Graph Diff output.
Requires: Ollama running locally with a model (e.g. ollama run llama3.2:3b)
"""
from __future__ import annotations
import json
from typing import Optional

OLLAMA_BASE = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"
MAX_PROMPT_CHARS = 12_000  # Stay under typical 4k token limit


def _serialize_for_prompt(output: dict) -> str:
    """LLM context: model-ranked events first, then hints / optional GCN, then diff summary."""
    sig = output.get("significance")
    gm = output.get("graph_model")
    mh = output.get("model_hints")
    m = output.get("metadata", {})
    agg = output.get("aggregated_changes", {})
    struct = output.get("structural_impact", {})
    anomalies = output.get("flagged_anomalies", [])
    facts = output.get("fact_vs_inference_ready", {}).get("facts", [])
    inferences = output.get("fact_vs_inference_ready", {}).get("inference_candidates", [])

    diff_block = {
        "metadata": m,
        "protocol_domains": agg.get("protocol_domains", {}),
        "topology_changes": agg.get("topology_changes", {}),
        "config_drift": agg.get("config_drift", {}),
        "structural_impact": struct,
        "anomaly_count": len(anomalies),
        "anomaly_types": [a.get("type") for a in anomalies[:10]],
        "facts": facts,
        "inference_candidates": inferences,
    }
    summary: dict = {}
    if sig:
        summary["significance_ranked_events"] = sig.get("ranked_for_llm", [])
        summary["significance_scorer"] = sig.get("scorer", {})
    if mh is not None:
        summary["model_hints"] = mh
    if gm is not None and gm.get("enabled"):
        summary["graph_model"] = gm
    summary["diff_evidence_summary"] = diff_block
    return json.dumps(summary, indent=0, default=str)[:MAX_PROMPT_CHARS]


def _build_prompt(data: str) -> str:
    return f"""You are a network engineering analyst. **significance_ranked_events** is pre-scored and pre-filtered: each row is one atomic change with significance_score in [0,1] — treat higher scores as more operationally important. Your job is to **summarize and explain** those items (and secondarily diff_evidence_summary), not to re-rank importance from scratch.

The graph has nodes (routers, switches) and edges (links) with properties like OSPF/IS-IS/BGP protocol, area, and cost.

FACTS are directly observed changes (e.g. "edge cost changed from X to Y"). INFERENCE CANDIDATES are structural implications we derive (e.g. "bridge removal may split connectivity").

Provide TWO sections:

1. DIGEST (5-8 sentences): A plain-language executive summary. What changed operationally? What matters most? Call out critical issues (bridge removals, cost spikes, protocol migrations) if any. Distinguish what we know for certain vs. what we infer.
   - Put each sentence on its own line (blank line between paragraphs).
   - End with complete sentences; do not trail off mid-sentence.

2. DETAILED BREAKDOWN: Group observations by:
   - Topology changes (nodes/edges added/removed, protocol migrations)
   - Config drift (cost changes, area churn)
   - Structural impact (component fragmentation, bridge removal)
   - Flagged anomalies
Label each observation as [FACT] or [INFERENCE].
Use "Section:" not "Section :". Do not add extra numbering (e.g. "2.") before section headers.

---
{data}
---
"""


def summarize_with_ollama(
    output: dict,
    model: str = DEFAULT_MODEL,
    timeout: int = 120,
) -> dict:
    """
    Call Ollama to generate digest + detailed breakdown.
    Returns: {"digest": str, "detailed": str, "raw": str, "error": str | None}
    """
    try:
        import ollama
    except ImportError:
        return {"digest": "", "detailed": "", "raw": "", "error": "pip install ollama"}

    data = _serialize_for_prompt(output)
    prompt = _build_prompt(data)

    try:
        response = ollama.generate(model=model, prompt=prompt)
        raw = response.get("response", "")
    except Exception as e:
        return {"digest": "", "detailed": "", "raw": "", "error": str(e)}

    # Simple split: assume DIGEST comes first, then DETAILED
    digest = ""
    detailed = ""
    if "DETAILED BREAKDOWN" in raw or "2." in raw:
        parts = raw.split("DETAILED BREAKDOWN", 1) if "DETAILED BREAKDOWN" in raw else raw.split("2.", 1)
        if len(parts) >= 2:
            digest = _clean_output(parts[0].replace("1.", "").replace("DIGEST", "").strip())
            rest = parts[1].strip()
            # Remove leading ":" or " :" or "2." from rest
            if rest.startswith(":"):
                rest = rest[1:].strip()
            elif rest.startswith("2."):
                rest = rest[2:].strip()
            detailed = _clean_output("DETAILED BREAKDOWN\n\n" + rest)
        else:
            digest = _clean_output(raw[:1500])
            detailed = _clean_output(raw[1500:]) if len(raw) > 1500 else ""
    else:
        digest = _clean_output(raw)

    digest = _finish_digest(digest)
    return {"digest": digest, "detailed": detailed, "raw": raw, "error": None}


def _clean_output(text: str) -> str:
    """Remove stray colons and numbering artifacts from LLM output."""
    if not text:
        return text
    import re
    # "Section :" or "DETAILED BREAKDOWN :" -> "Section:" (space before colon)
    text = re.sub(r"(\w)\s+:\s*", r"\1: ", text)
    return text.strip()


def _finish_digest(digest: str) -> str:
    """Fix trailing incomplete sentences and ensure paragraph breaks."""
    if not digest:
        return digest
    import re
    # Truncate at last complete sentence (avoids "increased by" etc.)
    incomplete_endings = r"\s+(by|to|and|or|from|with|that|which|when|as)\s*$"
    if re.search(incomplete_endings, digest, re.I):
        last_period = digest.rfind(". ")
        if last_period > 0:
            digest = digest[: last_period + 1]
    # Add double newline after each sentence if missing (one sentence per line)
    lines = digest.strip().split("\n")
    if len(lines) <= 1:
        digest = re.sub(r"\.\s+", ".\n\n", digest).strip()
    return digest.strip()


def check_ollama_running() -> bool:
    """Return True if Ollama is reachable."""
    try:
        import urllib.request
        req = urllib.request.Request(f"{OLLAMA_BASE}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as _:
            return True
    except Exception:
        return False


def list_available_models() -> list[str]:
    """Return model names from Ollama. Empty list if unreachable."""
    try:
        import urllib.request
        req = urllib.request.Request(f"{OLLAMA_BASE}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode())
        models = data.get("models", [])
        return [m.get("name", "") for m in models if m.get("name")]
    except Exception:
        return []
