# Network Graph Diff & Insights — Midterm Deliverable Bullet Points

**Selector.ai** — Use these bullets in your midterm presentation or report. Style: specific, step-by-step, acceptable for internal/customer-facing deliverables.

---

## Overall Pipeline Structure

1. **Load and parse two topology snapshots** (t1 and t2) from JSON. Each snapshot contains nodes (routers, switches) and edges (links) with labels including protocol (OSPF, IS-IS, BGP), area, cost, ABR/ASBR roles, and IP addresses. Resolve edges by OID when available, otherwise by (source, target) tuple to support both persistent and stateless snapshot formats.

2. **Compute the graph diff** between the two snapshots using set-based operations. Identify:
   - **Added nodes and edges** (present in t2 but not t1)
   - **Removed nodes and edges** (present in t1 but not t2)
   - **Modified properties** on existing nodes and edges: protocol, areas, cost, OSPF area, ABR/ASBR flags
   Ensure 100% diff accuracy by exhaustive comparison — every node and edge is classified exactly once. O(N+E) complexity for linear scalability.

3. **Aggregate the raw diff** into structured summaries grouped by routing protocol domain. For each protocol (OSPF, IS-IS, BGP), produce counts of nodes_added, nodes_removed, edges_added, edges_removed. Extract topology changes: protocol migrations, area migrations, ABR/ASBR role flips. Extract config drift: cost increases/decreases with delta statistics (avg, max, std), area-edge churn per OSPF area. Target at least 90% reduction in data volume (raw diff items → aggregated items).

4. **Compute structural graph metrics** for both snapshots: connected components (BFS), bridge edges (iterative Tarjan), articulation points (iterative Tarjan), graph density. Compare before vs after to detect component fragmentation. Identify which removed edges were bridges — critical for connectivity impact. Use iterative (stack-based) implementations to avoid recursion overflow on graphs up to 100k nodes.

5. **Detect anomalies** based on the diff and structural impact: critical bridge removal, high cost spike (>10× ratio), mass protocol migration (>30% of nodes), area partition (area loses all edges), node isolation (node present in t1 but unreachable in t2), abrupt density drop (>20%). Flag each with confidence (certain) and related entities.

6. **Prepare fact vs inference metadata** for the LLM: facts are directly observable (e.g., `nodes_added:5`, `edges_removed:12`, `edge_properties_changed:3`); inference candidates are structural implications (e.g., `component_fragmentation:reachability_impact_likely`, `bridge_removal_count:2:connectivity_risk`).

7. **Serialize the aggregated summary** (metadata, protocol_domains, topology_changes, config_drift, structural_impact, anomaly types, facts, inference_candidates) into compact JSON. Cap at 12,000 characters to stay under typical 4k token context.

8. **Pass the serialized data** into **Llama 3.2 3B** (via Ollama) with a structured prompt. The prompt instructs the model to act as a network engineering analyst, use protocol context (OSPF/IS-IS/BGP, areas, cost), and produce two distinct outputs.

9. **Generate two report modes:**
   - **Digest (5–8 sentences):** Plain-language executive summary. What changed operationally? What matters most? Call out critical issues (bridge removals, cost spikes, protocol migrations). Distinguish what we know for certain vs what we infer.
   - **Detailed breakdown:** Group observations by topology changes, config drift, structural impact, flagged anomalies. Label each observation as **[FACT]** or **[INFERENCE]** so operators can distinguish certain observations (e.g., “cost changed from 10 to 500”) from inferences (e.g., “bridge removal may indicate connectivity risk”).

10. **Validate constraints:** 100% diff accuracy (no missed or duplicate classifications), ≥90% compression (diff_compression_ratio), <60 seconds end-to-end (execution_time_ms in metadata, 100k benchmark).

---

## Quick Copy-Paste Summary (coworker-style)

**Overall pipeline structure**

Load two topology snapshots (t1, t2), compute a set-based diff with full property comparison, and aggregate by protocol domain (OSPF, IS-IS, BGP) into topology changes, config drift, and structural impact using iterative Tarjan for bridges (scales to 100k nodes) and anomaly detection. Pass the aggregated summary into Llama 3.2 3B to generate a 5–8 sentence digest and a detailed breakdown grouped by topology, config drift, structural impact, and anomalies, with [FACT]/[INFERENCE] labels.

---

## 2–3 Slides: What to Screenshot & Bullet Points

### Slide 1: Pipeline Overview

**Screenshot:** `network_graph_diff_pipeline.png` (the Selector.ai branded pipeline diagram in your project folder)

**Bullets:**
- Network Graph Diff & Insights: load two topology snapshots (t1, t2), compute a set-based diff, and aggregate by protocol domain (OSPF, IS-IS, BGP).
- Structural metrics use iterative Tarjan for bridges and articulation points (scales to 100k nodes); anomaly detection flags critical bridge removal, cost spikes >10×, mass protocol migration, node isolation.
- Aggregated summary → Llama 3.2 3B → digest (5–8 sentences) + detailed breakdown with [FACT]/[INFERENCE] labels.

**Speaker notes:** **Data:** One JSON with two topology snapshots (t1, t2)—nodes (routers, switches), edges (links), labels like protocol (OSPF/IS-IS/BGP), area, cost. **What we do:** Load it → set-based diff (added/removed/modified) → aggregate by protocol domain → structural metrics (components, bridges, Tarjan) → anomaly detection → LLM summarization. **Goal:** Turn raw topology drift into plain-language insight so operators know what changed and what matters, without sifting through thousands of diff items.

---

### Slide 2: Dashboard — Diff, Topology & Anomalies

**Screenshot:** `streamlit run dashboard.py` — capture the main view with:
1. **KPI row** (Nodes, Edges, Compression, Execution, Anomalies) visible at the top
2. **Overview** tab: Diff breakdown bar chart + Structural metrics (before vs after) bar chart
3. **Topology** tab: Network graph visualization (t1 vs t2 side-by-side or the graph with bridge/AP coloring)
4. **Anomalies** tab: At least one anomaly expander (if any exist for your dataset)

*Tip: Use "top_debug (t1 vs t2)" or a synthetic pair. For best visuals, pick a dataset that has some anomalies and protocol changes.*

**Bullets:**
- Interactive dashboard shows KPIs (compression %, execution time ms), diff breakdown (added/removed/modified nodes and edges), and structural comparison (components, bridges, articulation points, density).
- Topology viz: nodes colored by role (ABR, ASBR, articulation point) and change type (added/removed/modified); bridge edges highlighted in red.
- Anomaly detection surfaces critical bridge removal, cost spikes, mass protocol migration, area partition, and node isolation with confidence and related entities.

**Speaker notes:** **Data:** Same topology snapshots—nodes with protocol/area/ABR/ASBR, edges with cost. **What we do:** Run pipeline → show KPIs (compression, execution time) → diff bar chart (added/removed/modified) → structural before/after (components, bridges, density) → topology viz (colors = role + change type, red = bridge) → anomaly list. **Goal:** Let operators inspect the diff and structural impact visually, spot critical changes (bridge removal, cost spikes) without querying raw data.

---

### Slide 3: LLM Insight Generation

**Screenshot:** `streamlit run dashboard.py` → **LLM Digest** tab after clicking "Generate digest" (requires Ollama + `ollama run llama3.2:3b`). Capture the digest text and detailed breakdown.

*If Ollama isn't running:* Screenshot the tab with the "Generate digest" button and the instructions (Ollama install, model pull), or use `ollama_summarize.py` prompt structure in your editor.

**Bullets:**
- Llama 3.2 3B (via Ollama) receives aggregated diff JSON (capped at 12k chars) and generates two outputs: a 5–8 sentence digest and a detailed breakdown by topology, config drift, structural impact, and anomalies.
- Each observation is labeled [FACT] (directly observed) or [INFERENCE] (structural implication) so operators distinguish certainty from inference.
- Extends Selector's LLM-powered copilot: plain-language insight from graph diff data for faster operational decisions.

**Speaker notes:** **Data:** Aggregated diff (protocol domains, topology changes, config drift, structural impact, anomalies, facts, inference candidates)—capped at 12k chars. **What we do:** Pass to Llama 3.2 3B via Ollama → generate digest (5–8 sentences) + detailed breakdown by category → label each [FACT] or [INFERENCE]. **Goal:** Turn structured diff into plain-language insight; operators get executive summary + actionable detail, and can tell what’s certain vs inferred. Fits Selector’s LLM copilot—answer in English, not JSON.

---

### Alternative Slide 3: Notebook (if no Ollama)

**Screenshot:** `Graph_Analysis.ipynb` — run and capture: `compute_diff`/`aggregate_diff` output, structural metrics comparison, or a visualization cell.

**Bullets:**
- Notebook walks through parse → diff → aggregate → structural metrics → anomaly detection step-by-step.
- Demonstrates 100% diff accuracy (set-based ops), ≥90% compression, and iterative Tarjan for scalability.
- Output feeds into LLM summarization; facts vs inference metadata prepared for [FACT]/[INFERENCE] labeling.

**Speaker notes:** **Data:** Same topology snapshots (nodes/edges, protocol, cost). **What we do:** Notebook runs parse → diff → aggregate → structural metrics → anomaly detection step-by-step; shows raw output at each stage. **Goal:** Prove 100% diff accuracy, 90% compression, scalable Tarjan; prep facts + inferences for LLM. Use if Ollama isn’t available—shows the pipeline without the digest step.

---

## Selector.ai Positioning

- Extends Selector’s **operational digital twin** by diffing topology snapshots and surfacing what changed between time windows.
- Feeds into Selector’s **AI correlation & insights** — structural metrics and anomaly flags support cause-and-effect reasoning.
- Aligns with **LLM-powered copilot** — plain-language digest and detailed breakdown translate graph diff output into actionable insight for operators.
