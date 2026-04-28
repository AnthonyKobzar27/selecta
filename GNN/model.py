"""
model.py
--------
Two-layer GCN with global mean+max pooling, graph-level feature fusion,
and a MLP classification head — all pure PyTorch, no PyG required.

Architecture:
    GCN layer 1:  (N, 14)  →  (N, 64)   [ReLU + BatchNorm1d]
    GCN layer 2:  (N, 64)  →  (N, 128)  [ReLU + BatchNorm1d]
    Readout:      [mean, max] → (256,)
    Fusion:       concat graph_feats (13,) → (269,)
    MLP head:     269 → 128 → 64 → 1     [ReLU, Dropout(0.3)]

Training output: raw logit (use BCEWithLogitsLoss).
Inference: sigmoid(logit) → P(anomaly).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), a_hat: (N, N)
        h = self.lin(a_hat @ x)       # (N, out_dim)
        if h.shape[0] > 1:
            h = self.bn(h)
        return F.relu(h)


class AnomalyGNN(nn.Module):
    """
    Graph-level binary classifier: t1 snapshot → P(anomaly in t1→t2).
    """

    def __init__(
        self,
        node_feat_dim: int = 14,
        graph_feat_dim: int = 13,
        hidden: int = 64,
        out_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gcn1 = GCNLayer(node_feat_dim, hidden)
        self.gcn2 = GCNLayer(hidden, out_dim)

        # Readout is [mean, max] → 2*out_dim
        readout_dim = 2 * out_dim
        fusion_dim = readout_dim + graph_feat_dim

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def encode(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        """GCN encode + global readout → (readout_dim,) graph embedding."""
        h = self.gcn1(x, a_hat)       # (N, hidden)
        h = self.gcn2(h, a_hat)       # (N, out_dim)
        mean_pool = h.mean(dim=0)     # (out_dim,)
        max_pool = h.max(dim=0).values
        return torch.cat([mean_pool, max_pool], dim=0)

    def forward(
        self,
        x: torch.Tensor,
        a_hat: torch.Tensor,
        graph_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        x          : (N, node_feat_dim)
        a_hat      : (N, N) normalized adjacency
        graph_feats: (graph_feat_dim,)
        Returns    : scalar logit
        """
        emb = self.encode(x, a_hat)
        fused = torch.cat([emb, graph_feats], dim=0)
        return self.head(fused).squeeze(-1)

    def predict_proba(
        self,
        x: torch.Tensor,
        a_hat: torch.Tensor,
        graph_feats: torch.Tensor,
    ) -> float:
        self.eval()
        with torch.no_grad():
            logit = self(x, a_hat, graph_feats)
            return float(torch.sigmoid(logit).item())
