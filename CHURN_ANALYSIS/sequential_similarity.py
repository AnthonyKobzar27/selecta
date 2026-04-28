"""
sequential_similarity.py
------------------------
Computes a composite graph-similarity score for every consecutive timestep in a
sequence of network snapshots.  Builds on four metrics (Jaccard node, Jaccard
edge, degree-distribution cosine, Laplacian spectral) and adds a drift-detection
layer that flags structurally significant transitions.

Self-contained: generates a synthetic evolving graph if no external data is
supplied, so results are immediately reproducible.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap


# ─────────────────────────────────────────────────────────────────────────────
# Similarity metrics
# ─────────────────────────────────────────────────────────────────────────────

def _edge_set(graph: dict) -> set[frozenset]:
    edges: set[frozenset] = set()
    for u, neighbors in graph.items():
        for v in neighbors:
            edges.add(frozenset((u, v)))
    return edges


def jaccard_similarity(g1: dict, g2: dict) -> dict[str, Any]:
    nodes1, nodes2 = set(g1.keys()), set(g2.keys())
    edges1, edges2 = _edge_set(g1), _edge_set(g2)
    node_union = nodes1 | nodes2
    edge_union = edges1 | edges2
    node_j = len(nodes1 & nodes2) / len(node_union) if node_union else 1.0
    edge_j = len(edges1 & edges2) / len(edge_union) if edge_union else 1.0
    return {
        "node_jaccard":  round(node_j, 4),
        "edge_jaccard":  round(edge_j, 4),
        "nodes_added":   len(nodes2 - nodes1),
        "nodes_removed": len(nodes1 - nodes2),
        "edges_added":   len(edges2 - edges1),
        "edges_removed": len(edges1 - edges2),
    }


def degree_distribution_similarity(g1: dict, g2: dict) -> float:
    def deg_seq(g):
        return sorted(len(nbrs) for nbrs in g.values())
    d1, d2 = deg_seq(g1), deg_seq(g2)
    max_len = max(len(d1), len(d2), 1)
    d1 = np.array(d1 + [0] * (max_len - len(d1)), dtype=float)
    d2 = np.array(d2 + [0] * (max_len - len(d2)), dtype=float)
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    if n1 == 0 and n2 == 0:
        return 1.0
    if n1 == 0 or n2 == 0:
        return 0.0
    return round(float(np.dot(d1, d2) / (n1 * n2)), 4)


def laplacian_spectral_similarity(g1: dict, g2: dict, k: int = 10) -> float:
    all_nodes = sorted(set(g1.keys()) | set(g2.keys()))
    n = len(all_nodes)
    if n == 0:
        return 1.0
    idx = {node: i for i, node in enumerate(all_nodes)}

    def laplacian_eigs(g):
        L = np.zeros((n, n))
        for u, nbrs in g.items():
            i = idx[u]
            for v in nbrs:
                j = idx[v]
                L[i][j] -= 1
                L[i][i] += 1
        return np.sort(np.linalg.eigvalsh(L))

    e1, e2 = laplacian_eigs(g1), laplacian_eigs(g2)
    k = min(k, n)
    return round(1.0 / (1.0 + float(np.linalg.norm(e1[:k] - e2[:k]))), 4)


def graph_similarity(g1: dict, g2: dict, k_spectral: int = 10) -> dict[str, Any]:
    jac = jaccard_similarity(g1, g2)
    deg = degree_distribution_similarity(g1, g2)
    spec = laplacian_spectral_similarity(g1, g2, k=k_spectral)
    composite = round(
        0.35 * jac["node_jaccard"] +
        0.35 * jac["edge_jaccard"] +
        0.15 * deg +
        0.15 * spec,
        4,
    )
    return {
        "composite_score":         composite,
        "node_jaccard":            jac["node_jaccard"],
        "edge_jaccard":            jac["edge_jaccard"],
        "degree_distribution_sim": deg,
        "spectral_sim":            spec,
        "nodes_added":             jac["nodes_added"],
        "nodes_removed":           jac["nodes_removed"],
        "edges_added":             jac["edges_added"],
        "edges_removed":           jac["edges_removed"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic evolving graph generator (fallback)
# ─────────────────────────────────────────────────────────────────────────────

def _random_graph(n_nodes: int, edge_prob: float, rng: np.random.Generator) -> dict:
    nodes = [f"n{i}" for i in range(n_nodes)]
    graph: dict = {nd: {} for nd in nodes}
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_prob:
                graph[nodes[i]][nodes[j]] = 1
                graph[nodes[j]][nodes[i]] = 1
    return graph


def _evolve(graph: dict, rng: np.random.Generator,
            add_node_p: float = 0.04, remove_node_p: float = 0.03,
            add_edge_p: float = 0.06, remove_edge_p: float = 0.05,
            perturbation: str = "normal") -> dict:
    import copy
    g = copy.deepcopy(graph)
    nodes = list(g.keys())

    if perturbation == "cascade":
        if nodes:
            degrees = {nd: len(g[nd]) for nd in nodes}
            hub = max(degrees, key=degrees.get)
            nbrs = list(g[hub].keys())
            del g[hub]
            for nd in g:
                g[nd].pop(hub, None)
            for i, a in enumerate(nbrs[:len(nbrs) // 2]):
                for b in nbrs[i + 1: i + 3]:
                    if a in g and b in g:
                        g[a][b] = 1
                        g[b][a] = 1

    elif perturbation == "protocol_migration":
        subnet = [nd for nd in nodes if rng.random() < 0.25]
        rename = {nd: nd.replace("n", "m") for nd in subnet}
        for old, new in rename.items():
            if old not in g:
                continue
            nbrs = g.pop(old)
            g[new] = {}
            for nb, w in nbrs.items():
                real_nb = rename.get(nb, nb)
                if real_nb in g:
                    g[new][real_nb] = w
                    g[real_nb][new] = w
                    g[real_nb].pop(old, None)

    nodes = list(g.keys())

    for nd in list(nodes):
        if rng.random() < remove_node_p and len(g) > 5:
            nbrs = list(g.pop(nd).keys())
            for nb in nbrs:
                g.get(nb, {}).pop(nd, None)

    n_add = rng.binomial(3, add_node_p)
    new_ids = [f"n{len(g) + i + 1000 + rng.integers(9999)}" for i in range(n_add)]
    for nid in new_ids:
        g[nid] = {}
        if g:
            anchor = rng.choice(list(g.keys()))
            g[nid][anchor] = 1
            g[anchor][nid] = 1

    nodes = list(g.keys())

    for nd in nodes:
        for nb in list(g[nd].keys()):
            if rng.random() < remove_edge_p:
                g[nd].pop(nb, None)
                g.get(nb, {}).pop(nd, None)

    if len(nodes) >= 2:
        for _ in range(rng.binomial(len(nodes), add_edge_p)):
            a, b = rng.choice(nodes, size=2, replace=False)
            if b not in g[a]:
                g[a][b] = 1
                g[b][a] = 1

    return g


def generate_synthetic_sequence(
    n_timesteps: int = 60,
    initial_nodes: int = 30,
    edge_prob: float = 0.12,
    seed: int = 42,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    graphs = [_random_graph(initial_nodes, edge_prob, rng)]
    cascade_at = n_timesteps // 3
    migration_at = 2 * n_timesteps // 3
    for t in range(1, n_timesteps):
        if t == cascade_at:
            ptype = "cascade"
        elif t == migration_at:
            ptype = "protocol_migration"
        else:
            ptype = "normal"
        graphs.append(_evolve(graphs[-1], rng, perturbation=ptype))
    return graphs


# ─────────────────────────────────────────────────────────────────────────────
# Sequential similarity model
# ─────────────────────────────────────────────────────────────────────────────

def sequential_similarity(
    graphs: list[dict],
    labels: list[str] | None = None,
    k_spectral: int = 10,
) -> pd.DataFrame:
    """
    Compute pairwise similarity for every consecutive pair (t → t+1).

    Returns a DataFrame with columns:
        timestep, label, composite_score, node_jaccard, edge_jaccard,
        degree_distribution_sim, spectral_sim, nodes_added, nodes_removed,
        edges_added, edges_removed, drift_flag
    """
    if len(graphs) < 2:
        raise ValueError("Need at least 2 graphs for sequential similarity.")

    if labels is None:
        labels = [f"t{i}" for i in range(len(graphs))]

    rows = []
    for i in range(len(graphs) - 1):
        result = graph_similarity(graphs[i], graphs[i + 1], k_spectral=k_spectral)
        rows.append({
            "timestep": i + 1,
            "label":    f"{labels[i]}→{labels[i+1]}",
            **result,
        })

    df = pd.DataFrame(rows)

    rolling_mean = df["composite_score"].rolling(5, min_periods=1, center=True).mean()
    rolling_std  = df["composite_score"].rolling(5, min_periods=1, center=True).std().fillna(0)
    df["drift_flag"] = df["composite_score"] < (rolling_mean - 1.5 * rolling_std)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

_PALETTE = {
    "composite": "#2D6A9F",
    "node_j":    "#E07B39",
    "edge_j":    "#3BAB62",
    "degree":    "#9B59B6",
    "spectral":  "#C0392B",
    "drift":     "#E74C3C",
    "band":      "#D6EAF8",
}


def _make_custom_cmap():
    colors_list = ["#C0392B", "#E67E22", "#F1C40F", "#2ECC71", "#2980B9"]
    return LinearSegmentedColormap.from_list("seq_sim", colors_list[::-1], N=256)


def plot_results(
    df: pd.DataFrame,
    save_path: str | Path = "sequential_similarity.png",
    title_suffix: str = "",
    x_dates: list | None = None,
):
    """
    x_dates: optional list of datetime strings for x-axis labels (one per row in df).
    """
    fig = plt.figure(figsize=(16, 14))
    fig.patch.set_facecolor("#FAFAFA")

    gs = gridspec.GridSpec(
        4, 2,
        figure=fig,
        height_ratios=[2.5, 1.2, 1.2, 1.0],
        hspace=0.55,
        wspace=0.35,
    )

    x = np.arange(len(df))
    comp = df["composite_score"].values
    drift_mask = df["drift_flag"].values

    # ── Panel 1: Composite score timeline ──────────────────────────────────
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.set_facecolor("#F7F9FC")

    roll = df["composite_score"].rolling(5, min_periods=1, center=True)
    roll_mean = roll.mean().values
    roll_std  = roll.std().fillna(0).values
    ax_main.fill_between(x, roll_mean - roll_std, roll_mean + roll_std,
                         color=_PALETTE["band"], alpha=0.6, label="±1σ rolling band")
    ax_main.plot(x, comp, color=_PALETTE["composite"], linewidth=2.2,
                 zorder=3, label="Composite similarity")
    ax_main.plot(x, roll_mean, color=_PALETTE["composite"], linewidth=1,
                 linestyle="--", alpha=0.6, zorder=3, label="5-step rolling mean")

    drift_x = x[drift_mask]
    drift_v = comp[drift_mask]
    ax_main.scatter(drift_x, drift_v, color=_PALETTE["drift"], s=80,
                    zorder=5, label="Drift detected", edgecolors="white", linewidth=0.8)

    ax_main.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax_main.set_ylim(-0.02, 1.05)
    ax_main.set_ylabel("Composite Similarity Score", fontsize=11)
    title = f"Sequential Network Similarity{' — ' + title_suffix if title_suffix else ''}"
    ax_main.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax_main.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax_main.legend(fontsize=9, loc="lower right", framealpha=0.9)
    ax_main.grid(axis="y", linestyle="--", alpha=0.4)
    ax_main.spines[["top", "right"]].set_visible(False)

    if x_dates:
        tick_step = max(1, len(x) // 12)
        ax_main.set_xticks(x[::tick_step])
        ax_main.set_xticklabels(x_dates[::tick_step], rotation=30, ha="right", fontsize=7)

    worst_idx = int(np.argmin(comp))
    ax_main.annotate(
        f"Min: {comp[worst_idx]:.2f}",
        xy=(x[worst_idx], comp[worst_idx]),
        xytext=(min(x[worst_idx] + 3, x[-1] - 1), comp[worst_idx] - 0.08),
        fontsize=8.5, color=_PALETTE["drift"],
        arrowprops=dict(arrowstyle="->", color=_PALETTE["drift"], lw=1.2),
    )

    # ── Panel 2: Component scores ─────────────────────────────────────────
    ax_comp = fig.add_subplot(gs[1, :])
    ax_comp.set_facecolor("#F7F9FC")
    component_cols = {
        "node_jaccard":            ("Node Jaccard",         _PALETTE["node_j"]),
        "edge_jaccard":            ("Edge Jaccard",         _PALETTE["edge_j"]),
        "degree_distribution_sim": ("Degree Distribution",  _PALETTE["degree"]),
        "spectral_sim":            ("Spectral (Laplacian)", _PALETTE["spectral"]),
    }
    for col, (label, color) in component_cols.items():
        ax_comp.plot(x, df[col].values, linewidth=1.4, color=color, alpha=0.85, label=label)
    ax_comp.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax_comp.set_ylim(-0.02, 1.05)
    ax_comp.set_ylabel("Score", fontsize=10)
    ax_comp.set_title("Component Metrics per Timestep", fontsize=11, fontweight="bold")
    ax_comp.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax_comp.legend(fontsize=8, ncol=4, loc="lower center", framealpha=0.9)
    ax_comp.grid(axis="y", linestyle="--", alpha=0.4)
    ax_comp.spines[["top", "right"]].set_visible(False)

    # ── Panel 3a: Node / Edge change volume ──────────────────────────────
    ax_vol = fig.add_subplot(gs[2, 0])
    ax_vol.set_facecolor("#F7F9FC")
    width = 0.4
    ax_vol.bar(x - width / 2, df["nodes_added"],    width, color="#3BAB62", alpha=0.75, label="Nodes added")
    ax_vol.bar(x - width / 2, -df["nodes_removed"], width, color="#E74C3C", alpha=0.75, label="Nodes removed")
    ax_vol.bar(x + width / 2, df["edges_added"],    width, color="#2980B9", alpha=0.75, label="Edges added")
    ax_vol.bar(x + width / 2, -df["edges_removed"], width, color="#E07B39", alpha=0.75, label="Edges removed")
    ax_vol.axhline(0, color="black", linewidth=0.7)
    ax_vol.set_xlim(x[0] - 1, x[-1] + 1)
    ax_vol.set_ylabel("Count (removed = negative)", fontsize=9)
    ax_vol.set_title("Node & Edge Δ per Timestep", fontsize=10, fontweight="bold")
    ax_vol.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax_vol.grid(axis="y", linestyle="--", alpha=0.3)
    ax_vol.spines[["top", "right"]].set_visible(False)

    # ── Panel 3b: Score heatmap ───────────────────────────────────────────
    ax_heat = fig.add_subplot(gs[2, 1])
    heat_cols = ["composite_score", "node_jaccard", "edge_jaccard",
                 "degree_distribution_sim", "spectral_sim"]
    heat_data = df[heat_cols].values.T
    cmap = _make_custom_cmap()
    im = ax_heat.imshow(heat_data, aspect="auto", cmap=cmap, vmin=0, vmax=1,
                        interpolation="nearest")
    ax_heat.set_yticks(range(len(heat_cols)))
    ax_heat.set_yticklabels(
        ["Composite", "Node J.", "Edge J.", "Deg. Dist.", "Spectral"],
        fontsize=8,
    )
    tick_step = max(1, len(x) // 10)
    ax_heat.set_xticks(range(0, len(x), tick_step))
    ax_heat.set_xticklabels(x[::tick_step], fontsize=7)
    ax_heat.set_xlabel("Timestep index", fontsize=9)
    ax_heat.set_title("Score Heatmap", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax_heat, shrink=0.8, label="Similarity")

    # ── Panel 4: Summary stats table ──────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[3, :])
    ax_tbl.axis("off")
    metric_cols = ["composite_score", "node_jaccard", "edge_jaccard",
                   "degree_distribution_sim", "spectral_sim"]
    metric_names = ["Composite", "Node Jaccard", "Edge Jaccard", "Deg. Dist.", "Spectral"]
    summary = {
        "Metric":       metric_names,
        "Mean":         [f"{df[c].mean():.3f}" for c in metric_cols],
        "Std":          [f"{df[c].std():.3f}"  for c in metric_cols],
        "Min":          [f"{df[c].min():.3f}"  for c in metric_cols],
        "Max":          [f"{df[c].max():.3f}"  for c in metric_cols],
        "Drift events": [str(drift_mask.sum()), "-", "-", "-", "-"],
    }
    tbl_df = pd.DataFrame(summary).set_index("Metric")
    tbl = ax_tbl.table(
        cellText=tbl_df.values,
        colLabels=tbl_df.columns,
        rowLabels=tbl_df.index,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.5)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0 or col == -1:
            cell.set_facecolor("#2D6A9F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#EAF2FB" if row % 2 == 0 else "white")
    ax_tbl.set_title("Summary Statistics", fontsize=10, fontweight="bold", pad=4)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {save_path}")
    return fig
