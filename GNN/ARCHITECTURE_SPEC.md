# Temporal GNN Architecture Spec
## Network Change Significance Scoring

**Status:** Draft — for review before implementation  
**Authors:** Datastory team  
**Last updated:** 2026-04-27

---

## 1. Problem Reframing

### What the current model does
The existing `AnomalyGNN` is a static two-layer GCN that takes a single snapshot (`t1`) and outputs a **graph-level binary label**: anomaly (1) or not (0) for the `t1→t2` transition. Each pair is processed independently — no memory of prior states.

### What we actually need
A **temporal GNN** that:
- Scores **each individual change** (edge add/remove, cost shift, node down) on a 0–1 significance scale
- Reasons across **a rolling window of changes** (e.g., last 6 hours), not just two snapshots
- Handles **both input modes**: periodic snapshot diffs (4×/day) and continuous event-stream updates (OSPF cost changes, router events)
- Produces a **pre-ranked, pre-filtered summary** that the LLM receives — LLM writes the report, not decides what matters

The shift: significance scoring is **model-driven**, not LLM-driven.

---

## 2. Overall Pipeline

```
[Snapshot diff OR event stream]
          │
          ▼
  [Feature Extraction]
  Structural + protocol-aware
  per change event
          │
          ▼
  [Temporal GNN]
  Maintains per-node memory across time.
  Scores each change: significance ∈ [0, 1]
          │
          ▼
  [Window Aggregation]
  Rolling N-hour window.
  Rank + filter by score.
  Group by change type.
          │
          ▼
  [LLM Input]
  Pre-ranked, pre-filtered change list
  with scores and context.
  LLM summarizes and explains.
```

---

## 3. Input Data Layer

### 3a. Change Event Schema

Every atomic change in the network is represented as a single event record:

```python
ChangeEvent = {
    "event_id":    str,       # unique ID
    "timestamp":   float,     # unix seconds
    "source":      str,       # "snapshot_diff" | "ospf_event" | "bgp_event" | "router_event"
    "change_type": str,       # see taxonomy below
    "entity_type": str,       # "node" | "edge"
    "entity_id":   str,       # node_id or "{src}::{dst}"
    "before":      dict,      # entity state before (None if addition)
    "after":       dict,      # entity state after (None if removal)
    "delta":       dict,      # pre-computed diff fields (cost_delta, etc.)
    "context":     dict,      # neighborhood context at time of event
}
```

**Change type taxonomy:**
```
edge_removed          # bridge/non-bridge distinction matters
edge_added
edge_cost_increase    # OSPF cost went up
edge_cost_decrease
node_down
node_up
protocol_changed      # OSPF → IS-IS, etc.
area_change           # node moved between OSPF areas
abr_status_changed    # became/stopped being area border router
asbr_status_changed
prefix_count_change   # significant routing table shift
```

### 3b. Node State Features (14 → 20 dims, extended from current)

Current 14 dims kept as-is, plus 6 new temporal/protocol dims:

| Index | Feature | Notes |
|-------|---------|-------|
| 0–3 | protocol hash encoding | same as current |
| 4 | ABR flag | same |
| 5 | ASBR flag | same |
| 6 | area count normalized | same |
| 7 | degree normalized | same |
| 8 | log1p(degree)/5 | same |
| 9 | clustering coefficient | same |
| 10 | is articulation point | same |
| 11 | avg neighbor degree normalized | same |
| 12 | edge cost mean in neighborhood | same |
| 13 | is low-degree node | same |
| 14 | **time since last change** (log-scaled) | new |
| 15 | **change frequency** over last 24h | new |
| 16 | **n_neighbors_recently_changed** | new |
| 17 | **is on known critical path** | new — precomputed from topology |
| 18 | **reachability impact estimate** | new — % of nodes losing a path |
| 19 | **protocol diversity** of neighbors | new |

### 3c. Edge Change Features (per-event, 12 dims)

```python
edge_change_features = [
    cost_delta_normalized,          # (after_cost - before_cost) / max_cost
    abs_cost_delta_normalized,
    cost_pct_change,                # relative change
    is_bridge,                      # 0/1 — was this edge a bridge?
    src_articulation_point,         # 0/1
    dst_articulation_point,         # 0/1
    log1p(src_degree) / 5,
    log1p(dst_degree) / 5,
    shared_area_fraction,           # overlap in OSPF areas
    time_since_last_change_on_edge, # log-scaled
    n_parallel_changes_in_window,   # how many other edges changed nearby?
    is_cross_protocol,              # edge spans protocol boundary?
]
```

### 3d. Graph-Level Context Features (13 dims — unchanged from current)

Same as `extract_graph_features()` in [dataset.py](dataset.py). These become part of the window-level summary fed to the LLM, not per-change features.

---

## 4. Model Architecture: Temporal Graph Network (TGN)

### Why TGN over the current static GCN

| Dimension | Current GCN | Proposed TGN |
|-----------|-------------|--------------|
| Time | Single snapshot pair | Continuous event stream + snapshots |
| Granularity | Graph-level binary | Per-change score 0–1 |
| Memory | None | Per-node memory module |
| Input mode | Batch only | Batch + streaming events |
| Output | "Was there an anomaly?" | "How significant is this specific change?" |

TGN ([Rossi et al. 2020](https://arxiv.org/abs/2006.10637)) is the right fit because it was designed for exactly this: continuous-time dynamic graphs where both batch updates and individual events need to be handled.

### 4a. Architecture Components

```
┌─────────────────────────────────────────────────────┐
│                    TGN Model                        │
│                                                     │
│  ┌──────────┐   ┌──────────┐   ┌────────────────┐  │
│  │  Memory  │   │  Message │   │   Aggregator   │  │
│  │  Module  │◄──│  Module  │◄──│   (last/mean)  │  │
│  │ (s_i(t)) │   │          │   │                │  │
│  └────┬─────┘   └──────────┘   └────────────────┘  │
│       │                                             │
│       ▼                                             │
│  ┌──────────────────────────────────────────────┐   │
│  │  Embedding Module (GNN layer over neighbors) │   │
│  │  GraphAttentionLayer × 2                     │   │
│  │  Input: node memory + temporal encoding      │   │
│  └──────────────────────────────────────────────┘   │
│       │                                             │
│       ▼                                             │
│  ┌──────────────────────────────────────────────┐   │
│  │  Significance Head (per change event)        │   │
│  │  MLP: [src_emb ‖ dst_emb ‖ edge_feats] → σ  │   │
│  │  Output: significance score ∈ [0, 1]         │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

### 4b. Memory Module

Each node `i` maintains a memory state `s_i(t) ∈ R^d` that is updated when the node is involved in an event:

```
m_i(t) = agg({ msg(s_i(t⁻), s_j(t⁻), Δt, e_ij) for j in neighbors })
s_i(t) = GRU(m_i(t), s_i(t⁻))
```

- `d = 64` (memory dimension)
- Memory is initialized to zeros at the start of each training sequence
- During inference, memory persists across the rolling window

### 4c. Embedding Module

Two-layer Graph Attention Network (GAT) operating over the 1-hop neighborhood at time `t`:

```
Input per node:  [s_i(t) ‖ x_i(t) ‖ Φ(t - t_last)]
                  64        20        time_encoding

GAT layer 1:  (64+20+time_enc) → 64   [ReLU + LayerNorm]
GAT layer 2:  64               → 128  [ReLU + LayerNorm]
```

Temporal encoding `Φ(t)`: Bochner-style time2vec with 16 learnable frequencies.

### 4d. Significance Scoring Head

For each change event `(src, dst, edge_feats, change_type)`:

```
emb_src = embedding(src, t)          # (128,)
emb_dst = embedding(dst, t)          # (128,)  [zeros if node event]
type_emb = type_embedding(change_type)  # (16,) learned, 10 change types

concat = [emb_src ‖ emb_dst ‖ edge_feats ‖ type_emb]
       = (128 + 128 + 12 + 16) = 284 dims

MLP: 284 → 128 → 64 → 32 → 1 [ReLU, Dropout(0.2), final: Sigmoid]
```

Output: `significance ∈ [0, 1]`

### 4e. Full Model Dimensions Summary

```python
NODE_FEAT_DIM     = 20    # extended from 14
EDGE_FEAT_DIM     = 12    # new: per-change features
MEMORY_DIM        = 64
TIME_ENC_DIM      = 16
GAT_HIDDEN        = 64
GAT_OUT           = 128
N_CHANGE_TYPES    = 10
TYPE_EMB_DIM      = 16
SIGNIFICANCE_HEAD = [284, 128, 64, 32, 1]
```

---

## 5. Training Data Schema

### 5a. Data Sources

**Primary source:** historical snapshot pairs (already in `pairs/pair_*.json` format)  
**Extended source:** raw OSPF/BGP event logs if available (not required for v1)

### 5b. Training Sample Construction

Each training sample is a **temporal sequence** of change events, not a single snapshot pair:

```python
TrainSequence = {
    "window_id":   str,
    "t_start":     float,
    "t_end":       float,
    "events":      List[ChangeEvent],   # ordered by timestamp
    "labels":      List[float],         # significance score per event, 0–1
    "snapshots":   List[str],           # snapshot IDs in this window
}
```

### 5c. Label Generation (3-tier approach)

**Tier 1 — Bootstrap labels from existing pipeline (available now):**  
Run the current `run_pipeline()` on all snapshot pairs. Use the `flagged_anomalies` output to assign weak labels per change event:
- Change event is involved in a flagged anomaly → significance = 0.8
- Change event in same neighborhood as flagged anomaly → significance = 0.4
- No nearby anomaly → significance = 0.1
- Bridge removal or articulation point loss → floor at 0.7 (structural rule override)

These are **noisy labels** — good enough to pretrain, not good enough for final production scoring.

**Tier 2 — Operational signal (add when available):**  
Map change events to known incidents (SLA violations, outage tickets, operator escalations). Events within a configurable time window before an incident get elevated scores. This gives a signal grounded in actual operational impact.

**Tier 3 — Operator annotation (for fine-tuning):**  
A lightweight annotation UI (or simple JSON file) where network engineers review 200–500 sampled change events and adjust scores. Even a small annotated set dramatically improves calibration.

**Recommended order:**  
Train on Tier 1 → evaluate on held-out periods → collect Tier 2 when incident data is available → fine-tune with Tier 3 annotations.

### 5d. Training Split

Same temporal split logic as current `temporal_split()` in [dataset.py](dataset.py):
- **Train:** earliest 70% of sequences by timestamp
- **Val:** next 15%
- **Test:** most recent 15%

Never shuffle across time boundaries — this prevents leakage from future snapshots into training.

### 5e. Class Imbalance

Most changes are low-significance (score < 0.2). Expect roughly:
- ~5% high-significance events (score > 0.7)
- ~20% medium (0.3–0.7)
- ~75% low (< 0.3)

Mitigations:
- Weighted MSE loss: `loss = weight(label) * (pred - label)²` where weight is inversely proportional to label frequency bucket
- Alternatively: focal loss with `γ = 2` to focus on hard/high-significance examples

---

## 6. Loss Function

Regression formulation (not binary classification):

```python
# Weighted MSE
weight = 1.0 + 4.0 * label   # high-significance events get 5× weight
loss = (weight * (pred - label) ** 2).mean()
```

Optionally add a ranking loss term to ensure high-significance changes rank above low-significance ones within the same window:
```python
loss_total = loss_mse + 0.1 * loss_pairwise_rank
```

---

## 7. Inference Pipeline (Rolling Window)

At inference time, the model operates over a **configurable rolling window** (default: 6 hours):

```
Step 1: Collect all events in [t_now - window, t_now]
        Sources: snapshot diffs + OSPF event stream

Step 2: Sort by timestamp, feed through TGN sequentially
        (memory updates after each event)

Step 3: Score each event → significance ∈ [0, 1]

Step 4: Aggregate
        - Deduplicate: if same entity changed multiple times, keep highest score
        - Group by change_type
        - Rank descending by significance

Step 5: Filter
        - Discard events with score < threshold (default: 0.15)
        - Cap output at top-K (default: K=50) for LLM input

Step 6: Format for LLM
        - Each event: entity, change_type, score, before/after summary, context
        - Window-level stats: n_events, n_high_significance, most affected areas
```

### 7a. LLM Input Format (example)

```
Network changes — last 6 hours (2026-04-27 06:00–12:00 UTC)
Scored by significance model. High = operationally impactful.

HIGH (score ≥ 0.7):
  [0.91] edge_removed       router-A :: router-B   (was bridge, 47 nodes affected)
  [0.84] node_down          router-C               (ASBR, cross-protocol boundary)
  [0.78] protocol_changed   router-D               OSPF → IS-IS

MEDIUM (0.3–0.7):
  [0.54] edge_cost_increase router-E :: router-F   cost 100 → 900 (+800%)
  [0.41] area_change        router-G               area 0 → area 1

LOW (< 0.3): 12 events suppressed (show? y/n)

Window stats: 47 total events, 3 high, 2 medium, 42 low
Most affected OSPF area: area-2 (6 events)
```

---

## 8. Files to Build

### New files (in `GNN/`)

| File | Purpose |
|------|---------|
| `change_extractor.py` | Extract `ChangeEvent` records from snapshot pairs and event logs |
| `temporal_dataset.py` | Build training sequences with Tier 1 bootstrap labels |
| `temporal_model.py` | TGN implementation (memory + GAT embedding + significance head) |
| `temporal_train.py` | Training loop for regression task with weighted MSE |
| `inference.py` | Rolling-window inference + aggregation + LLM formatting |

### Modified files

| File | Change |
|------|--------|
| `dataset.py` | Extend node features 14→20, add edge change feature extraction |
| `model.py` | Keep for now (graph-level anomaly detection remains a useful signal) |

### Files to keep unchanged
- `train.py` — reuse training loop patterns, adapt for regression
- All existing pipeline code

---

## 9. Migration Path from Current Code

The current static GCN and the new temporal model are **complementary**, not replacements (at least initially):

```
Phase 1 (now):    Temporal dataset construction + label generation
                  Run change_extractor.py on all existing pairs/
                  Generate Tier 1 labels using existing pipeline

Phase 2:          Build temporal_model.py and train on extracted data
                  Validate: do high-scored changes match known incidents?

Phase 3:          Wire inference.py into the live snapshot ingestion path
                  A/B: compare LLM output quality with vs. without pre-scoring

Phase 4:          Collect operator feedback (Tier 3 labels), fine-tune
```

The existing GCN binary anomaly flag can be used as an **additional input feature** to the significance head during Phase 3 and beyond.

---

## 10. Open Questions

1. **Incident data availability:** Do we have structured logs of past outages/escalations to use as Tier 2 labels? If yes, this significantly improves model calibration.

2. **Event stream format:** What does the raw OSPF event feed look like? Is it structured (e.g., BGP MRT dumps, OSPF LSA logs) or parsed from syslog? This determines `change_extractor.py` complexity.

3. **100k node graph memory footprint:** TGN memory module requires storing a state vector per node. At `d=64`, that's 100k × 64 × 4 bytes ≈ 25 MB — fine. But the GAT attention over 1-hop neighborhoods on a dense 100k graph may be expensive. We may need sparse attention or neighbor sampling (e.g., top-10 neighbors by edge cost) at that scale.

4. **Window size:** 6 hours is a reasonable default for "what happened recently" but may be too long/short depending on operational patterns. Should be configurable and potentially learned.

5. **Snapshot vs. event stream weighting:** If we only have snapshots (4×/day) and no continuous event stream for training, we can still train — we just treat each inter-snapshot diff as a batch of events with equal timestamps. The model still learns temporal patterns at the snapshot granularity.

---

## Appendix: Key Differences from Current Design

| | Current (`model.py`) | Proposed |
|---|---|---|
| Task | Binary anomaly classification | Continuous significance regression |
| Granularity | Graph-level (one label per snapshot pair) | Change-level (one score per event) |
| Architecture | Static 2-layer GCN | Temporal GNN with per-node memory |
| Time handling | None — each pair is independent | Explicit: memory carries state across events |
| Input streams | Snapshot pairs only | Snapshot diffs + OSPF/BGP event stream |
| Output to LLM | Binary flag + graph summary | Ranked, scored change list |
| LLM role | Determine what matters + write report | Write report only |
| Training labels | Binary from `run_pipeline()` | Continuous 0–1 (3-tier bootstrap) |
| Scalability concern | Dense N×N adjacency (fine at small N) | Neighbor sampling needed at 100k nodes |
