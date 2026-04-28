"""
Graph-centric change encoder — primary learned representation of local topology shift.

Two-layer mean-pooled GCN on the change-induced subgraph (PyTorch, no PyG required).
"""
from __future__ import annotations
from typing import Any

import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline import Graph


def _node_feature_row(g: Graph, nid: str, dim: int = 16) -> np.ndarray:
    """Fixed-size features from Node; zeros if node absent."""
    vec = np.zeros(dim, dtype=np.float32)
    n = g.nodes.get(nid)
    if not n:
        return vec
    protos = list(n.protocol)[:4]
    for i, p in enumerate(protos):
        h = (hash(p) % 1000) / 1000.0
        vec[i] = h
    vec[4] = 1.0 if n.abr else 0.0
    vec[5] = 1.0 if n.asbr else 0.0
    vec[6] = min(len(n.areas), 5) / 5.0
    return vec


def _build_X_and_A(
    g: Graph,
    g_nx: nx.Graph,
    node_ids: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(node_ids)
    idx = {nid: i for i, nid in enumerate(node_ids)}
    X = np.stack([_node_feature_row(g, nid) for nid in node_ids])
    X_t = torch.from_numpy(X).to(device)
    A = torch.zeros(n, n, device=device)
    for u, v in g_nx.edges():
        iu, iv = idx.get(u), idx.get(v)
        if iu is not None and iv is not None:
            A[iu, iv] = 1.0
            A[iv, iu] = 1.0
    A = A + torch.eye(n, device=device)
    deg = A.sum(dim=1).clamp(min=1.0)
    d_inv_sqrt = deg.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    a_hat = d_inv_sqrt.unsqueeze(1) * A * d_inv_sqrt.unsqueeze(0)
    return X_t, a_hat


class _TwoLayerGCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.lin1(a_hat @ x))
        return self.lin2(a_hat @ h)


def encode_graph_pair(
    g1: Graph,
    g2: Graph,
    node_ids: list[str],
    g1_nx: nx.Graph,
    g2_nx: nx.Graph,
    *,
    hidden_dim: int = 32,
    out_dim: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Graph model forward: pooled embeddings for t1 and t2 + delta vector.
    """
    torch.manual_seed(seed)
    device = torch.device("cpu")
    if not node_ids:
        z = torch.zeros(out_dim)
        return {
            "method": "gcn_mean_pool",
            "emb_t1": z.tolist(),
            "emb_t2": z.tolist(),
            "delta": z.tolist(),
            "l2_delta": 0.0,
        }

    in_dim = 16
    X1, A1 = _build_X_and_A(g1, g1_nx, node_ids, device)
    X2, A2 = _build_X_and_A(g2, g2_nx, node_ids, device)
    model = _TwoLayerGCN(in_dim, hidden_dim, out_dim).to(device)
    with torch.no_grad():
        h1 = model(X1, A1).mean(dim=0)
        h2 = model(X2, A2).mean(dim=0)
    delta = h2 - h1
    return {
        "method": "gcn_mean_pool",
        "emb_t1": h1.cpu().tolist(),
        "emb_t2": h2.cpu().tolist(),
        "delta": delta.cpu().tolist(),
        "l2_delta": float(delta.norm().item()),
    }
