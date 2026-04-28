# Synthetic topology pair generator

## Pair file structure

Each output file (e.g. `pair_001.json`) is a single JSON object:

| Key | Contents |
|-----|----------|
| **t1** | Full graph at earlier time: array of objects with `type` `"node"` or `"edge"` (nodes first, then edges). Same schema as starter topo JSON. |
| **t2** | Full graph at later time: same shape as `t1`. |
| **_diff_summary** | Counts: `nodes_added`, `nodes_deleted`, `nodes_updated`, `edges_added`, `edges_deleted`, `edges_updated`, plus `t1_nodes`, `t1_edges`, `t2_nodes`, `t2_edges`. |
| **_diff** | *(Only if generated with `--with-diff`.)* Ground-truth diff: `nodes_added`, `nodes_deleted`, `nodes_updated`, `edges_added`, `edges_deleted`, `edges_updated`. Updated entries list only **changed** labels (`{name, changes}` or `{key, changes}` with `{old, new}` per key). Add/delete entries are compact: `{name, labels}` or `{key, cost, labels}` (semantic fields only). |

**Identity:** Nodes by `name` (e.g. NODE0). Edges by `(source_name, target_name)`.

**Load in Python:** `data = json.load(f)` then `t1, t2 = data["t1"], data["t2"]`.
