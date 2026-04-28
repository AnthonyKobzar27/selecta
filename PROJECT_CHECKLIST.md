# Network Graph Diff & Insights — Project Checklist

**Selector.ai** — Comprehensive checklist mapping each task to implementation, code snippets, and verification.

---

## Overall Pipeline Structure (Step-by-Step)

1. **Load and parse** two topology snapshots (t1, t2) → nodes and edges with protocol, area, cost, ABR/ASBR. Resolve by OID or (src, tgt).
2. **Compute diff** via set ops → added, removed, modified nodes/edges. Full property comparison (protocol, cost, area). 100% accuracy, O(N+E).
3. **Aggregate diff** by protocol domain (OSPF, IS-IS, BGP) → protocol_domains, topology_changes, config_drift. Target ≥90% compression.
4. **Structural metrics** (BFS components, iterative Tarjan bridges/APs, density) for t1 and t2. Identify bridge removals; detect fragmentation.
5. **Anomaly detection** → critical_bridge_removal, high_cost_spike (>10×), mass_protocol_migration (>30%), area_partition, node_isolation, abrupt_density_drop.
6. **Fact vs inference** → facts (observable counts), inference_candidates (structural implications). Serialize to JSON, cap 12k chars.
7. **LLM (Llama 3.2 3B via Ollama)** → digest (5–8 sentences) + detailed breakdown by topology, config drift, structural, anomalies. [FACT]/[INFERENCE] labels.
8. **Validate** → 100% accuracy, ≥90% compression, <60s execution.

---

## Phase 1: Core Diff Computation and Aggregation

### Task 1: Develop Graph Diff Algorithm

**Requirement:** Compute differences between two graph snapshots — added/removed nodes and edges; changed properties (protocol, cost, OSPF area).

**Status:** ✅ Implemented

**Where:** `pipeline.py` lines 154–164

**Code Snippet:**
```python
def compute_diff(g1: Graph, g2: Graph) -> tuple[NodeDiff, EdgeDiff]:
    keys1, keys2 = set(g1.nodes), set(g2.nodes)
    nd = NodeDiff(added=[g2.nodes[k] for k in keys2 - keys1], removed=[g1.nodes[k] for k in keys1 - keys2])
    for k in keys1 & keys2:
        nd.modified.extend(_compare_node_properties(g1.nodes[k], g2.nodes[k]))
    idx1, idx2 = _get_edge_index(g1), _get_edge_index(g2)
    ekeys1, ekeys2 = set(idx1), set(idx2)
    ed = EdgeDiff(added=[idx2[k] for k in ekeys2 - ekeys1], removed=[idx1[k] for k in ekeys1 - ekeys2])
    for k in ekeys1 & ekeys2:
        ed.modified.extend(_compare_edge_properties(idx1[k], idx2[k]))
    return nd, ed
```

**How it works:** Set algebra: `keys2 - keys1` = added, `keys1 - keys2` = removed, `keys1 & keys2` = modified. Property comparison via `_compare_node_properties` and `_compare_edge_properties` checks protocol, areas, abr, asbr, cost, area.

**Why it works:** Deterministic set operations guarantee every node/edge is classified exactly once. O(N+E) complexity for linear scalability.

**Verification:** `raw_diff_items` in metadata equals `len(nd.added)+len(nd.removed)+len(nd.modified)+len(ed.added)+len(ed.removed)+len(ed.modified)` — full enumeration.

---

### Task 2: Implement Diff Aggregation Logic

**Requirement:** Aggregate raw diff data into summaries using node and edge properties.

**Status:** ✅ Implemented

**Where:** `pipeline.py` lines 166–215

**Code Snippet:**
```python
def aggregate_diff(nd: NodeDiff, ed: EdgeDiff) -> dict:
    proto_nodes_added, proto_nodes_removed = defaultdict(int), defaultdict(int)
    proto_edges_added, proto_edges_removed = defaultdict(int), defaultdict(int)
    cost_increases, cost_decreases = [], []
    # ... single pass over nd.added, nd.removed, nd.modified, ed.added, ed.removed, ed.modified ...
    return {
        "protocol_domains": pd_section,
        "topology_changes": {"protocol_migrations", "area_migrations", "abr_role_flips", "asbr_role_flips"},
        "config_drift": {"cost_changes", "cost_increases_detail", "cost_decreases_detail", "area_edge_churn"}
    }
```

**How it works:** Single O(D) pass over all diff items. Counts nodes/edges by protocol; collects protocol/area migrations; aggregates cost deltas; tracks area churn.

**Why it works:** Structured output maps directly to operational questions (what protocol changed?, which edges had cost spikes?).

**Verification:** `aggregated_items` in metadata computed from output keys; `diff_compression_ratio` = 1 − (agg_items / raw_items).

---

### Task 3: Group Changes by Protocol Domain

**Requirement:** Summaries grouped by routing protocol (OSPF, IS-IS, BGP) for operational relevance.

**Status:** ✅ Implemented

**Where:** `pipeline.py` lines 204–207

**Code Snippet:**
```python
all_protos = set(proto_nodes_added) | set(proto_nodes_removed) | set(proto_edges_added) | set(proto_edges_removed)
pd_section = {p: {"nodes_added": proto_nodes_added.get(p, 0), "nodes_removed": proto_nodes_removed.get(p, 0),
                  "edges_added": proto_edges_added.get(p, 0), "edges_removed": proto_edges_removed.get(p, 0)}
             for p in sorted(all_protos)}
return {"protocol_domains": pd_section, ...}
```

**How it works:** `protocol_domains` is a dict keyed by protocol name (OSPF, isis, BGP, etc.). Each entry has nodes_added, nodes_removed, edges_added, edges_removed.

**Why it works:** Operators can filter by protocol without re-processing raw diff.

**Verification:** Inspect `output["aggregated_changes"]["protocol_domains"]` — keys are protocol strings; values are numeric counts per domain.

---

### Task 4: Compute Structural Graph Metrics

**Requirement:** Calculate and compare structural metrics between snapshots (connected components, bridge edges).

**Status:** ✅ Implemented

**Where:** `pipeline.py` lines 290–320

**Code Snippet:**
```python
def compute_structural_metrics(g: Graph) -> dict:
    adj = build_undirected_adj(g)
    components = find_connected_components(adj)
    bridges = find_bridges(adj)
    aps = find_articulation_points(adj)
    density = (2 * E) / (V * (V - 1)) if V > 1 else 0.0
    return {"num_components", "largest_component_size", "num_bridges", "bridges", ...}

def compute_structural_impact(g1, g2, ed):
    m1, m2 = compute_structural_metrics(g1), compute_structural_metrics(g2)
    bridges_removed = bridge_set_1 & removed_norm  # intersection with removed edges
    return {"components_before/after", "bridge_edges_before/after", "bridge_edges_removed", ...}
```

**How it works:** Iterative Tarjan for bridges/APs (no recursion overflow). BFS for components. Compare t1 vs t2 metrics; identify which removed edges were bridges.

**Why it works:** Structural impact (fragmentation, critical link removal) is operationally critical. Iterative implementation scales to 100k+ nodes.

**Verification:** `structural_impact.component_fragmentation_detected` = true when `components_after > components_before`; `bridge_edges_removed` counts exact bridge removals.

---

### Task 5: Meet Core Constraints

| Constraint | Implementation | Verification |
|------------|----------------|--------------|
| **100% diff accuracy** | Set-based diff; no heuristics; exhaustive property comparison | `raw_diff_items` = sum of all diff list lengths; unit tests on known pairs |
| **≥90% data reduction** | Aggregation collapses raw items to protocol_domains + topology_changes + config_drift | `metadata.diff_compression_ratio` ≥ 0.9 |
| **<60 seconds** | Iterative algorithms; no deep recursion; O(V+E) per stage | `metadata.execution_time_ms` < 60000 |

**Code (from run_pipeline):**
```python
elapsed = int((time.perf_counter() - t0) * 1000)
compression = 1 - (agg_items / max(raw_items, 1))
output["metadata"] = {
    "raw_diff_items": raw_items, "aggregated_items": agg_items,
    "diff_compression_ratio": round(compression, 4), "execution_time_ms": elapsed
}
```

---

## Phase 2: Insight Generation

### Task 1: Address Open Questions (Early Decisions)

| Decision | Choice | Location |
|----------|--------|----------|
| **Embedding strategy** | Change-vector clustering (not embeddings) — `build_change_vector` + `cluster_change_vectors` | `pipeline.py` |
| **LLM** | Ollama (local) — llama3.2:3b | `ollama_summarize.py` |
| **Token constraints** | `MAX_PROMPT_CHARS = 12_000` (~3k tokens) to stay under 4k context | `ollama_summarize.py` line 12 |

---

### Task 2: Develop LLM Prompt

**Requirement:** Detailed prompt with sufficient routing protocol context for meaningful observations.

**Status:** ✅ Implemented

**Where:** `ollama_summarize.py` lines 37–56

**Code Snippet:**
```python
def _build_prompt(data: str) -> str:
    return f"""You are a network engineering analyst. Below is aggregated diff data from comparing two network topology snapshots (t1 vs t2). The graph has nodes (routers, switches) and edges (links) with properties like OSPF/IS-IS/BGP protocol, area, and cost.

FACTS are directly observed changes (e.g. "edge cost changed from X to Y"). INFERENCE CANDIDATES are structural implications we derive (e.g. "bridge removal may split connectivity").

Provide TWO sections:
1. DIGEST (5-8 sentences): A plain-language executive summary...
2. DETAILED BREAKDOWN: Group observations by: Topology changes, Config drift, Structural impact, Flagged anomalies. Label each as [FACT] or [INFERENCE].
---
{data}
---
"""
```

**How it works:** System prompt establishes role + domain; structured output format; data injected as JSON summary.

**Verification:** Run `summarize_with_ollama(output)` and inspect that output contains digest + detailed sections and protocol-aware language.

---

### Task 3: Implement Insight Generation

**Requirement:** Pass aggregated summary to LLM to generate plain-language insight report.

**Status:** ✅ Implemented

**Where:** `ollama_summarize.py` lines 61–98

**Code Snippet:**
```python
def summarize_with_ollama(output: dict, model: str = DEFAULT_MODEL, timeout: int = 120) -> dict:
    data = _serialize_for_prompt(output)  # compact JSON
    prompt = _build_prompt(data)
    response = ollama.generate(model=model, prompt=prompt)
    raw = response.get("response", "")
    # Parse into digest vs detailed
    return {"digest": digest, "detailed": detailed, "raw": raw, "error": None}
```

**How it works:** `_serialize_for_prompt` truncates to 12k chars; Ollama API generates text; simple split on "DETAILED BREAKDOWN" extracts sections.

**Verification:** Call `summarize_with_ollama(run_pipeline(t1, t2)[0])`; non-empty digest + detailed when Ollama is running.

---

### Task 4: Define Output Modes

**Requirement:** Two reports — (a) 5–8 sentence digest; (b) detailed breakdown by topology, config drift, structural impact, anomalies.

**Status:** ✅ Implemented

**Where:** `ollama_summarize.py` — prompt instructs both; return dict has `digest` and `detailed`.

**Code Snippet:**
```python
# Prompt instructs:
# 1. DIGEST (5-8 sentences)
# 2. DETAILED BREAKDOWN: Topology changes | Config drift | Structural impact | Flagged anomalies

# Return:
return {"digest": digest, "detailed": detailed, "raw": raw, "error": None}
```

**Verification:** Both keys present in return; dashboard can display digest in summary tab and detailed in expandable section.

---

### Task 5: Establish Certainty Distinction

**Requirement:** Model output distinguishes certain observations (cost changed) vs inferences (might indicate link failure).

**Status:** ✅ Implemented

**Where:** `ollama_summarize.py` (prompt) + `pipeline.py` (fact_vs_inference_ready)

**Code Snippet (pipeline):**
```python
facts = []
if nd.added: facts.append(f"nodes_added:{len(nd.added)}")
# ... similar for removed, modified ...
inferences = []
if struct.get("component_fragmentation_detected"):
    inferences.append("component_fragmentation:reachability_impact_likely")
if struct.get("bridge_edges_removed", 0) > 0:
    inferences.append(f"bridge_removal_count:{struct['bridge_edges_removed']}:connectivity_risk")
output["fact_vs_inference_ready"] = {"facts": facts, "inference_candidates": inferences}
```

**Prompt instruction:** "Label each observation as [FACT] or [INFERENCE]."

**How it works:** Pipeline pre-populates facts (observable counts) and inference candidates (structural implications). LLM prompt instructs explicit [FACT]/[INFERENCE] labels in output.

**Verification:** Inspect LLM output for [FACT] and [INFERENCE] tags; ensure facts match observable changes and inferences match structural/correlational claims.

---

## Summary Table

| Phase | Task | Status | File |
|-------|------|--------|------|
| 1.1 | Graph diff algorithm | ✅ | pipeline.py:154 |
| 1.2 | Diff aggregation | ✅ | pipeline.py:166 |
| 1.3 | Group by protocol | ✅ | pipeline.py:204 |
| 1.4 | Structural metrics | ✅ | pipeline.py:290, 305 |
| 1.5 | 100% accuracy, 90% compression, <60s | ✅ | pipeline.py:383–414 |
| 2.1 | Embedding + LLM decisions | ✅ | ollama_summarize.py, pipeline.py |
| 2.2 | LLM prompt | ✅ | ollama_summarize.py:37 |
| 2.3 | Insight generation | ✅ | ollama_summarize.py:61 |
| 2.4 | Digest + detailed output modes | ✅ | ollama_summarize.py |
| 2.5 | Fact vs inference distinction | ✅ | pipeline.py:419–421, ollama_summarize.py |
