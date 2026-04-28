"""
temporal_train.py
-----------------
Training loop for RemovalPredictor.

Task: binary classification — did this node/edge get removed?
Loss: BCEWithLogitsLoss with pos_weight to handle class imbalance
      (removals are typically 5-15% of entities per snapshot).

Trains node and edge heads jointly. Each epoch iterates all sequences,
processing node and edge samples together.

Metrics per epoch:
  - BCE loss
  - AUC (removal prediction)
  - Precision / Recall at 0.5 threshold
  - F1

Usage:
    python -m GNN.temporal_train
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    precision_recall_curve, roc_curve,
)

from GNN.temporal_model import RemovalPredictor
from GNN.temporal_dataset import (
    build_dataset, temporal_split,
    node_samples_to_tensors, edge_samples_to_tensors,
)


# ─── Epoch runner ─────────────────────────────────────────────────────────────

def _run_epoch(
    model: RemovalPredictor,
    sequences: list[dict],
    optimizer: optim.Optimizer | None,
    device: torch.device,
    train: bool,
    node_pos_weight: torch.Tensor,
    edge_pos_weight: torch.Tensor,
) -> dict[str, Any]:

    model.train(train)

    node_criterion = nn.BCEWithLogitsLoss(pos_weight=node_pos_weight)
    edge_criterion = nn.BCEWithLogitsLoss(pos_weight=edge_pos_weight)

    total_loss = 0.0
    n_batches  = 0

    all_node_logits: list[float] = []
    all_node_labels: list[float] = []
    all_edge_logits: list[float] = []
    all_edge_labels: list[float] = []

    for seq in sequences:
        node_samples = seq["node_samples"]
        edge_samples = seq["edge_samples"]

        loss = torch.tensor(0.0, device=device, requires_grad=train)

        if node_samples:
            nf, nl = node_samples_to_tensors(node_samples, device)
            with torch.set_grad_enabled(train):
                node_logits = model.score_nodes(nf)
                loss = loss + node_criterion(node_logits, nl)
            all_node_logits.extend(node_logits.detach().cpu().tolist())
            all_node_labels.extend(nl.cpu().tolist())

        if edge_samples:
            ef, el = edge_samples_to_tensors(edge_samples, device)
            with torch.set_grad_enabled(train):
                edge_logits = model.score_edges(ef)
                loss = loss + edge_criterion(edge_logits, el)
            all_edge_logits.extend(edge_logits.detach().cpu().tolist())
            all_edge_labels.extend(el.cpu().tolist())

        if train and optimizer is not None and (node_samples or edge_samples):
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += float(loss.item())
        n_batches  += 1

    def _metrics(logits, labels, tag):
        if not logits:
            return {f"{tag}_auc": 0.5, f"{tag}_f1": 0.0,
                    f"{tag}_prec": 0.0, f"{tag}_rec": 0.0}
        probs = torch.sigmoid(torch.tensor(logits)).numpy()
        labs  = np.array(labels)
        preds = (probs >= 0.5).astype(int)
        try:
            auc = float(roc_auc_score(labs, probs)) if labs.sum() > 0 else 0.5
        except Exception:
            auc = 0.5
        return {
            f"{tag}_auc":  auc,
            f"{tag}_f1":   float(f1_score(labs, preds, zero_division=0)),
            f"{tag}_prec": float(precision_score(labs, preds, zero_division=0)),
            f"{tag}_rec":  float(recall_score(labs, preds, zero_division=0)),
            f"_{tag}_logits": logits,
            f"_{tag}_labels": labels,
        }

    out = {"loss": total_loss / max(n_batches, 1)}
    out.update(_metrics(all_node_logits, all_node_labels, "node"))
    out.update(_metrics(all_edge_logits, all_edge_labels, "edge"))
    return out


# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(
    train_seqs: list[dict],
    val_seqs: list[dict],
    *,
    hidden: int         = 64,
    dropout: float      = 0.2,
    lr: float           = 1e-3,
    weight_decay: float = 1e-4,
    n_epochs: int       = 80,
    patience: int       = 15,
    device_str: str     = "cpu",
    seed: int           = 42,
) -> tuple[RemovalPredictor, dict]:

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)

    model = RemovalPredictor(hidden=hidden, dropout=dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)

    # Compute pos_weight = n_negative / n_positive from training data
    total_nodes    = sum(s["n_nodes"] for s in train_seqs)
    removed_nodes  = sum(s["n_removed_nodes"] for s in train_seqs)
    total_edges    = sum(s["n_edges"] for s in train_seqs)
    removed_edges  = sum(s["n_removed_edges"] for s in train_seqs)

    node_pw = torch.tensor(
        (total_nodes - removed_nodes) / max(removed_nodes, 1), device=device
    )
    edge_pw = torch.tensor(
        (total_edges - removed_edges) / max(removed_edges, 1), device=device
    )
    print(f"\nClass weights — node pos_weight: {node_pw.item():.1f}  "
          f"edge pos_weight: {edge_pw.item():.1f}")

    history: dict[str, list] = {k: [] for k in [
        "train_loss", "val_loss",
        "train_node_auc", "val_node_auc",
        "train_edge_auc", "val_edge_auc",
        "train_node_f1",  "val_node_f1",
        "train_edge_f1",  "val_edge_f1",
    ]}

    best_val_auc  = 0.0
    best_state    = None
    patience_count = 0

    hdr = (f"{'Ep':>4}  {'TrLoss':>7}  "
           f"{'TrNAUC':>7}  {'TrEAUC':>7}  "
           f"{'VaLoss':>7}  {'VaNAUC':>7}  {'VaEAUC':>7}  "
           f"{'VaNF1':>6}  {'VaEF1':>6}")
    print(f"\n{hdr}")
    print("-" * len(hdr))

    for epoch in range(1, n_epochs + 1):
        tr = _run_epoch(model, train_seqs, optimizer, device, True,  node_pw, edge_pw)
        va = _run_epoch(model, val_seqs,   None,      device, False, node_pw, edge_pw)
        scheduler.step()

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_node_auc"].append(tr["node_auc"])
        history["val_node_auc"].append(va["node_auc"])
        history["train_edge_auc"].append(tr["edge_auc"])
        history["val_edge_auc"].append(va["edge_auc"])
        history["train_node_f1"].append(tr["node_f1"])
        history["val_node_f1"].append(va["node_f1"])
        history["train_edge_f1"].append(tr["edge_f1"])
        history["val_edge_f1"].append(va["edge_f1"])

        val_auc = (va["node_auc"] + va["edge_auc"]) / 2

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>4}  {tr['loss']:>7.4f}  "
                  f"{tr['node_auc']:>7.4f}  {tr['edge_auc']:>7.4f}  "
                  f"{va['loss']:>7.4f}  {va['node_auc']:>7.4f}  {va['edge_auc']:>7.4f}  "
                  f"{va['node_f1']:>6.4f}  {va['edge_f1']:>6.4f}")

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"\nEarly stopping at epoch {epoch} (best avg AUC={best_val_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nBest val avg AUC: {best_val_auc:.4f}")
    return model, history


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(
    model: RemovalPredictor,
    sequences: list[dict],
    device_str: str = "cpu",
) -> dict[str, Any]:
    device = torch.device(device_str)
    dummy_pw = torch.tensor(1.0, device=device)
    results = _run_epoch(model, sequences, None, device, False, dummy_pw, dummy_pw)

    out: dict[str, Any] = {
        "loss":      results["loss"],
        "node_auc":  results["node_auc"],
        "edge_auc":  results["edge_auc"],
        "node_f1":   results["node_f1"],
        "edge_f1":   results["edge_f1"],
        "node_prec": results["node_prec"],
        "node_rec":  results["node_rec"],
        "edge_prec": results["edge_prec"],
        "edge_rec":  results["edge_rec"],
        "_node_logits": results.get("_node_logits", []),
        "_node_labels": results.get("_node_labels", []),
        "_edge_logits": results.get("_edge_logits", []),
        "_edge_labels": results.get("_edge_labels", []),
    }
    return out


# ─── Plots ────────────────────────────────────────────────────────────────────

_C = {"blue": "#2D6A9F", "orange": "#E07B39", "green": "#3BAB62",
      "red": "#E74C3C",  "gray": "#95A5A6"}


def plot_results(history: dict, test_eval: dict, out_dir: Path):
    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor("#FAFAFA")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    def _ax(pos, title, ylabel=""):
        a = fig.add_subplot(pos)
        a.set_title(title, fontsize=11, fontweight="bold")
        a.set_xlabel("Epoch"); a.set_ylabel(ylabel)
        a.grid(axis="y", alpha=0.3)
        a.spines[["top","right"]].set_visible(False)
        return a

    ax = _ax(gs[0,0], "BCE Loss", "Loss")
    ax.plot(epochs, history["train_loss"], color=_C["blue"],   label="Train", lw=1.8)
    ax.plot(epochs, history["val_loss"],   color=_C["orange"], label="Val",   lw=1.8)
    ax.legend(fontsize=8)

    ax = _ax(gs[0,1], "Node Removal AUC", "AUC")
    ax.plot(epochs, history["train_node_auc"], color=_C["blue"],   label="Train", lw=1.8)
    ax.plot(epochs, history["val_node_auc"],   color=_C["orange"], label="Val",   lw=1.8)
    ax.axhline(0.5, color=_C["gray"], ls="--", alpha=0.4)
    ax.set_ylim(0.4, 1.05); ax.legend(fontsize=8)

    ax = _ax(gs[0,2], "Edge Removal AUC", "AUC")
    ax.plot(epochs, history["train_edge_auc"], color=_C["blue"],   label="Train", lw=1.8)
    ax.plot(epochs, history["val_edge_auc"],   color=_C["orange"], label="Val",   lw=1.8)
    ax.axhline(0.5, color=_C["gray"], ls="--", alpha=0.4)
    ax.set_ylim(0.4, 1.05); ax.legend(fontsize=8)

    # Node ROC
    ax = _ax(gs[1,0], f"Node ROC (Test AUC={test_eval['node_auc']:.3f})")
    nl, np_arr = np.array(test_eval["_node_labels"]), \
                 torch.sigmoid(torch.tensor(test_eval["_node_logits"])).numpy()
    if nl.sum() > 0:
        fpr, tpr, _ = roc_curve(nl, np_arr)
        ax.plot(fpr, tpr, color=_C["blue"], lw=2)
        ax.fill_between(fpr, tpr, alpha=0.08, color=_C["blue"])
    ax.plot([0,1],[0,1], color=_C["gray"], ls="--", alpha=0.5)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")

    # Edge ROC
    ax = _ax(gs[1,1], f"Edge ROC (Test AUC={test_eval['edge_auc']:.3f})")
    el, ep_arr = np.array(test_eval["_edge_labels"]), \
                 torch.sigmoid(torch.tensor(test_eval["_edge_logits"])).numpy()
    if el.sum() > 0:
        fpr, tpr, _ = roc_curve(el, ep_arr)
        ax.plot(fpr, tpr, color=_C["orange"], lw=2)
        ax.fill_between(fpr, tpr, alpha=0.08, color=_C["orange"])
    ax.plot([0,1],[0,1], color=_C["gray"], ls="--", alpha=0.5)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")

    # F1 history
    ax = _ax(gs[1,2], "F1 Score", "F1")
    ax.plot(epochs, history["val_node_f1"], color=_C["blue"],   label="Val Node F1", lw=1.8)
    ax.plot(epochs, history["val_edge_f1"], color=_C["orange"], label="Val Edge F1", lw=1.8)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8)

    summary = (f"Test — Node: AUC={test_eval['node_auc']:.3f} F1={test_eval['node_f1']:.3f}  |  "
               f"Edge: AUC={test_eval['edge_auc']:.3f} F1={test_eval['edge_f1']:.3f}")
    fig.text(0.5, 0.01, summary, ha="center", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#DFE6E9", alpha=0.8))
    plt.suptitle("RemovalPredictor — P(entity removed in next snapshot)",
                 fontsize=13, fontweight="bold", y=1.01)

    save_path = out_dir / "temporal_gnn_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Plot saved → {save_path}")
    return save_path


# ─── Entrypoint ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pairs_dir = Path(__file__).parent.parent / "data 2" / "synthetic_training_pairs" / "synthetic_pairs"
    out_dir   = Path(__file__).parent

    print(f"Loading pairs from: {pairs_dir}")
    sequences = build_dataset(pairs_dir, verbose=True)
    if not sequences:
        print("No sequences built — check pairs_dir path.")
        raise SystemExit(1)

    train_seqs, val_seqs, test_seqs = temporal_split(sequences)
    print(f"Split: train={len(train_seqs)} val={len(val_seqs)} test={len(test_seqs)}")

    model, history = train_model(train_seqs, val_seqs, n_epochs=80, patience=15)

    print("\nEvaluating on test set...")
    results = evaluate(model, test_seqs)
    print(f"  Node — AUC={results['node_auc']:.4f}  F1={results['node_f1']:.4f}  "
          f"Prec={results['node_prec']:.4f}  Rec={results['node_rec']:.4f}")
    print(f"  Edge — AUC={results['edge_auc']:.4f}  F1={results['edge_f1']:.4f}  "
          f"Prec={results['edge_prec']:.4f}  Rec={results['edge_rec']:.4f}")

    plot_results(history, results, out_dir)

    model_path = out_dir / "temporal_gnn.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved → {model_path}")

    safe_results = {k: v for k, v in results.items() if not k.startswith("_")}
    with open(out_dir / "temporal_gnn_eval.json", "w") as f:
        json.dump(safe_results, f, indent=2)
