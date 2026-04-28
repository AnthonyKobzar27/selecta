"""
temporal_model.py
-----------------
Two separate GNN heads — one for nodes, one for edges — each predicting
P(entity removed in next snapshot) from structural features.

Architecture:
    NodeScorer:  MLP(14) → sigmoid → P(node removed)
    EdgeScorer:  MLP(8)  → sigmoid → P(edge removed)

The temporal aspect is handled at the dataset level via feature dim 14
(see temporal_dataset.py) — features already encode recent history.
For v1 the model is deliberately simple: learn which structural positions
tend to be removed, purely from the data.

Upgrading to a full GCN or TGN layer is straightforward later — just replace
the MLP body with a GCN that aggregates neighbor states. The training and
inference interfaces stay the same.

Usage:
    model = RemovalPredictor()
    node_logits = model.score_nodes(node_feat_tensor)   # (N,)
    edge_logits = model.score_edges(edge_feat_tensor)   # (E,)
    # Apply sigmoid for probabilities at inference
"""
from __future__ import annotations

import torch
import torch.nn as nn

from GNN.change_extractor import NODE_FEAT_DIM, EDGE_FEAT_DIM


def _mlp(in_dim: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden // 2, 1),
    )


class RemovalPredictor(nn.Module):
    """
    Predicts P(removed in next snapshot) for nodes and edges independently.
    Input: structural feature vectors derived from the current snapshot.
    Output: logit (use BCEWithLogitsLoss during training, sigmoid at inference).
    """

    def __init__(
        self,
        node_feat_dim: int = NODE_FEAT_DIM,
        edge_feat_dim: int = EDGE_FEAT_DIM,
        hidden: int        = 64,
        dropout: float     = 0.2,
    ):
        super().__init__()
        self.node_net = _mlp(node_feat_dim, hidden, dropout)
        self.edge_net = _mlp(edge_feat_dim, hidden, dropout)

    def score_nodes(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, node_feat_dim) → logits (N,)"""
        return self.node_net(x).squeeze(-1)

    def score_edges(self, x: torch.Tensor) -> torch.Tensor:
        """x: (E, edge_feat_dim) → logits (E,)"""
        return self.edge_net(x).squeeze(-1)

    def predict_node_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns P(removed) ∈ [0,1] for each node. No grad."""
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.score_nodes(x))

    def predict_edge_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns P(removed) ∈ [0,1] for each edge. No grad."""
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.score_edges(x))
