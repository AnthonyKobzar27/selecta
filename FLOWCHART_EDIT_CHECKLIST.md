# Flowchart Replacement Guide — Network Graph Diff Pipeline

**Use this to manually replace your flowchart** so it matches the Selector.ai Network Graph Diff & Insights pipeline. Each OLD node → NEW node mapping tells you exactly what to change.

---

## YOUR ACTUAL PIPELINE (correct flow)

```
Raw pair JSONs → Parse snapshots → Compute diff → Aggregate diff → Structural metrics → Anomaly detection → Fact vs inference → Prompt builder → LLM (Ollama) → Digest output
```

---

## NODE-BY-NODE REPLACEMENT TABLE

| OLD NODE (log clustering example) | REPLACE WITH (your pipeline) |
|-----------------------------------|------------------------------|
| **Raw pair JSONs** | **Raw pair JSONs** (pair_*.json or top_debug) — *keep name, add sub-label below* |
| | *Sub-label:* `(t1, t2 topology snapshots; nodes + edges)` |

| **DBSCAN (Semantic log clustering)** | **Change-vector clustering** *(optional, dashboard only)* |
| | *Sub-label:* `(K-Means on build_change_vector; multi-pair comparison)` |
| **Representative Messages (...)** | **Aggregate diff output** |
| | *Sub-label:* `(protocol_domains, topology_changes, config_drift; ≥90% compression target)` |
| **Anomaly Detection (Noise points, small clusters...)** | **Anomaly detection** |
| | *Sub-label:* `(critical_bridge_removal, high_cost_spike >10×, mass_protocol_migration >30%, area_partition, node_isolation, abrupt_density_drop)` |
| **Reduced Cluster Dataset (final_reduced_clustered_logs.csv)** | **Pipeline output (in-memory)** |
| | *Sub-label:* `(metadata, aggregated_changes, structural_impact, flagged_anomalies, fact_vs_inference_ready)` |
| **Overall Prompt Builder (Aggregate dominant pattern + anomaly context)** | **Prompt builder** |
| | *Sub-label:* `(serialize metadata + agg + struct + anomalies + facts + inferences; cap 12k chars)` |
| **Gemma3 via Ollama** | **Llama 3.2 3B via Ollama** |
| | *Sub-label:* `(ollama.generate, model=llama3.2:3b)` |
| **Overall Summary Output (overall_summary_gemma3.csv/.json)** | **LLM digest output** |
| | *Sub-label:* `(digest 5–8 sentences + detailed breakdown by topology, config drift, structural, anomalies; [FACT]/[INFERENCE] labels)` |

---

## STEPS TO ADD (your pipeline has these; the example doesn’t)

Add these nodes in order between Parse and Anomaly detection:

| Step | Node label | Sub-label |
|------|------------|-----------|
| 1 | **Compute diff** | `(set ops: added, removed, modified nodes/edges; full property comparison; O(N+E))` |
| 2 | **Aggregate diff** | `(by protocol domain OSPF/IS-IS/BGP → protocol_domains, topology_changes, config_drift)` |
| 3 | **Structural metrics** | `(BFS components, iterative Tarjan bridges/APs, density; bridge removals, fragmentation)` |
| 4 | *Optional parallel* | **MST importance** (when ≤50k nodes) → `(compute_mst_importance; critical node scores for viz)` |

---

## CORRECT ARROW FLOW (replace old flow)

```
[Raw pair JSONs] 
    → [Parse snapshots] 
    → [Compute diff] 
    → [Aggregate diff] 
    → [Structural metrics] 
    → [Anomaly detection]
    ↘ [MST importance] (parallel, from g1; feeds viz only)
    → [Pipeline output] (= metadata + agg + struct + anomalies + fact_vs_inference)
    → [Prompt builder]
    → [Llama 3.2 3B via Ollama]
    → [LLM digest output]
```

- **Single linear path** from Parse → Compute diff → Aggregate → Structural → Anomalies → Output
- **MST** branches from Parse/g1 (optional) and feeds topology viz, not the LLM
- **Prompt builder** reads from Pipeline output
- **Change-vector clustering** is separate (dashboard multi-pair mode); not in the main flowchart unless you show a "Dashboard" branch

---

## WHAT TO DELETE ENTIRELY

- Regex cleaning
- Sentence embeddings / all-MiniLM-L6-v2
- ChromaDB
- UMAP
- DBSCAN (or replace with "Change-vector clustering" only if you show dashboard multi-pair mode)
- Representative Messages (as a distinct node — your equivalent is Aggregate diff output)
- Gemma3 → use Llama 3.2 3B
- File outputs like `final_reduced_clustered_logs.csv` — your output is in-memory dict, displayed in dashboard/notebook

---

## INFORMATIVE SUB-LABELS (copy-paste ready)

| Node | Full descriptive label |
|------|-------------------------|
| Input | `Raw pair JSONs (pair_*.json; t1, t2 topology snapshots)` |
| Parse | `Parse snapshots (nodes, edges, protocol, area, cost, ABR/ASBR)` |
| Compute diff | `Compute diff (set ops: added/removed/modified nodes & edges)` |
| Aggregate | `Aggregate diff (protocol_domains, topology_changes, config_drift)` |
| Structural | `Structural metrics (BFS components, Tarjan bridges/APs, density)` |
| Anomalies | `Anomaly detection (bridge removal, cost spike, protocol migration, etc.)` |
| Prompt | `Prompt builder (serialize to JSON, cap 12k chars)` |
| LLM | `Llama 3.2 3B via Ollama (local)` |
| Output | `LLM digest (5–8 sentence summary + detailed breakdown)` |

---

## CLUSTERS (group related steps in boxes)

Draw a **rounded rectangle** around each cluster to group steps visually.

| Cluster | Contains | Purpose |
|---------|----------|---------|
| **1. INPUT** | Network snapshot pairs | Data source |
| **2. PARSING** | Parse snapshots | Extract graphs from raw JSON |
| **3. DIFF & AGGREGATION** | Compute diff, Aggregate diff | Raw diff → summarized changes |
| **4. STRUCTURAL ANALYSIS** | Structural metrics, Anomaly detection | Graph theory + anomaly flags |
| **5. OUTPUT ASSEMBLY** | Pipeline output (includes facts & inference) | Consolidate for LLM |
| **6. LLM GENERATION** | Prompt builder, Llama 3.2 3B, Digest output | Build prompt → call LLM → get report |
| **7. (OPTIONAL) VISUALIZATION** | MST importance | Feeds topology viz in dashboard |
| **8. (OPTIONAL) DASHBOARD CLUSTERING** | Change-vector clustering | Multi-pair comparison, K-Means |

---

## ARROW LABELS (what flows on each connection)

| From → To | Label to put on arrow |
|-----------|------------------------|
| Input → Parse | `raw JSON (t1, t2)` |
| Parse → Compute diff | `g1, g2` |
| Compute diff → Aggregate | `nd, ed` |
| Aggregate → Structural | `nd, ed, agg` |
| Structural → Anomaly detection | `struct` |
| Anomaly detection → Pipeline output | `nd, ed, agg, struct, anomalies` |
| Pipeline output → Prompt builder | `output dict` |
| Prompt builder → LLM | `prompt (≤12k chars)` |
| LLM → Digest output | `raw response` |
| Parse → MST (optional, dashed) | `g1` |
| MST → Topology viz | `mst_scores` |
| Multiple Pipeline outputs → Change-vector clustering (optional) | `[output_1, ..., output_n]` |

---

## HOW EACH THING CONNECTS (detailed)

### Main path (sequential)
- **Input** feeds **Parse** with raw JSON. Parse outputs `g1`, `g2` (Graph objects).
- **Parse** feeds **Compute diff** with `g1`, `g2`. Compute diff outputs `nd` (NodeDiff), `ed` (EdgeDiff).
- **Compute diff** feeds **Aggregate diff** with `nd`, `ed`. Aggregate outputs `agg` (dict).
- **Aggregate** feeds **Structural metrics** with `nd`, `ed`, `agg`. Structural also needs `g1`, `g2`, `ed` (from Parse/Compute diff). Outputs `struct`.
- **Structural** feeds **Anomaly detection** with `struct`. Anomaly also receives `g1`, `g2`, `nd`, `ed`, `agg` (all flow through). Outputs `anomalies`.
- **Anomaly detection** feeds **Pipeline output**. Pipeline merges everything into one `output` dict (metadata + agg + struct + anomalies + fact_vs_inference_ready).
- **Pipeline output** feeds **Prompt builder**. Prompt builder serializes to JSON, caps at 12k chars, builds prompt string.
- **Prompt builder** feeds **Llama 3.2 3B**. LLM returns raw text.
- **LLM** feeds **Digest output**. Parsed into `digest` (5–8 sentences) + `detailed` (breakdown).

### Optional branches
- **Parse (g1)** → **MST importance** (dashed): only when g1 has ≤50k nodes. MST outputs `mst_scores` for topology viz. Does NOT feed LLM.
- **Multiple Pipeline outputs** → **Change-vector clustering** (dashed): only in dashboard when comparing many pairs. Uses `build_change_vector` + MiniBatchKMeans.

### Facts & inference
- **Not a separate step.** Pipeline output includes `fact_vs_inference_ready` (facts + inference_candidates). This is part of the output dict that Prompt builder serializes. Do NOT draw Facts VS Inference as a separate box—it's inside Pipeline output.

---

## DATA FLOW (what each step produces)

| Step | Produces |
|------|----------|
| Parse | `g1: Graph`, `g2: Graph` |
| Compute diff | `nd: NodeDiff`, `ed: EdgeDiff` (added, removed, modified lists) |
| Aggregate diff | `agg: dict` (protocol_domains, topology_changes, config_drift) |
| Structural metrics | `struct: dict` (components, bridges, APs, density, bridge_edges_removed, fragmentation) |
| Anomaly detection | `anomalies: list` (critical_bridge_removal, high_cost_spike, etc.) |
| Pipeline output | `output: dict` (metadata, aggregated_changes, structural_impact, flagged_anomalies, fact_vs_inference_ready, optional mst_node_importance) |
| Prompt builder | `prompt: str` (JSON + instructions, ≤12k chars) |
| LLM | `raw: str` |
| Digest output | `digest: str`, `detailed: str` |
| MST importance | `mst_scores: dict` (node → score) |
| Change-vector clustering | `assignments`, `cluster_profiles`, `pattern_labels` |

---

## ASCII LAYOUT (reference)

```
┌─ INPUT ──────────────────────────────────────────────────────────────┐
│  [Network Snapshot Pairs (t1, t2)]                                    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ raw JSON
                               ▼
┌─ PARSING ───────────────────────────────────────────────────────────┐
│  [Parse snapshots]                                                   │
└─────┬───────────────────────────────────────────────────────────────┘
      │ g1, g2
      ├────────────────────────────────┐
      ▼                                │ (optional, dashed)
┌─ DIFF & AGGREGATION ────────────────┐  ┌─ VISUALIZATION ────────────┐
│  [Compute diff] → [Aggregate diff]   │  │  [MST importance] → viz   │
└─────┬───────────────────────────────┘  └────────────────────────────┘
      │ nd, ed, agg
      ▼
┌─ STRUCTURAL ANALYSIS ───────────────────────────────────────────────┐
│  [Structural metrics] → [Anomaly detection]                           │
└─────┬───────────────────────────────────────────────────────────────┘
      │ struct, anomalies
      ▼
┌─ OUTPUT ASSEMBLY ───────────────────────────────────────────────────┐
│  [Pipeline output] (includes facts & inference_ready)                 │
└─────┬───────────────────────────────────────────────────────────────┘
      │ output dict
      ▼
┌─ LLM GENERATION ────────────────────────────────────────────────────┐
│  [Prompt builder] → [Llama 3.2 3B via Ollama] → [Digest output]      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## LEGEND (add to corner)

| Symbol | Meaning |
|--------|---------|
| Rectangle | Processing step |
| Oval | Input / final output |
| Dashed arrow | Optional / secondary path |
| Solid arrow | Primary data flow |
| Cluster box | Logical grouping |

---

## TITLE & FOOTER

- **Title:** `Network Graph Diff & Insights Pipeline — Selector.ai`
- **Footer:** `Target: 100% accuracy, ≥90% compression, <60s`

---

## QUICK SCAN AFTER EDITING

- [ ] All clusters labeled (Input, Parsing, Diff & Aggregation, Structural, Output Assembly, LLM)
- [ ] Arrows labeled with data flowing (g1/g2, nd/ed, agg, struct, etc.)
- [ ] MST branch shown as optional (dashed), from Parse, to viz only
- [ ] Facts & inference inside Pipeline output, NOT a separate box
- [ ] LLM = Llama 3.2 3B via Ollama
- [ ] Linear path: Parse → Diff → Aggregate → Structural → Anomalies → Pipeline output → Prompt → LLM → Digest
