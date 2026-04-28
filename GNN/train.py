"""
train.py
--------
Training loop, evaluation, and visualization for AnomalyGNN.

Handles:
  - Class-weighted BCE loss (82% positive → pos_weight ≈ 0.22)
  - Temporal train/val/test split
  - Early stopping (patience on val AUC)
  - Cosine LR schedule
  - Per-epoch metrics: loss, AUC, F1, precision, recall
  - Final plots: training curves, ROC, PR, confusion matrix, timeline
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
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    balanced_accuracy_score,
)

from model import AnomalyGNN


# ─────────────────────────────────────────────────────────────────────────────
# Tensor conversion
# ─────────────────────────────────────────────────────────────────────────────

def _to_tensors(sample: dict, device: torch.device) -> tuple:
    x = torch.from_numpy(sample["X"]).to(device)
    a = torch.from_numpy(sample["A_hat"]).to(device)
    gf = torch.from_numpy(sample["graph_feats"]).to(device)
    y = torch.tensor(float(sample["label"]), device=device)
    return x, a, gf, y


# ─────────────────────────────────────────────────────────────────────────────
# Epoch helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_epoch(
    model: AnomalyGNN,
    samples: list[dict],
    criterion: nn.BCEWithLogitsLoss,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    train: bool,
) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    logits_all, labels_all = [], []

    for s in samples:
        x, a, gf, y = _to_tensors(s, device)
        with torch.set_grad_enabled(train):
            logit = model(x, a, gf)
            loss = criterion(logit, y)

        if train and optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += float(loss.item())
        logits_all.append(float(logit.item()))
        labels_all.append(int(s["label"]))

    probs = torch.sigmoid(torch.tensor(logits_all)).numpy()
    preds = (probs >= 0.5).astype(int)
    labels_np = np.array(labels_all)

    metrics: dict[str, float] = {"loss": total_loss / len(samples)}
    try:
        metrics["auc"] = float(roc_auc_score(labels_np, probs))
    except Exception:
        metrics["auc"] = 0.5

    if labels_np.sum() > 0 and (1 - labels_np).sum() > 0:
        metrics["f1"] = float(f1_score(labels_np, preds, zero_division=0))
        metrics["precision"] = float(precision_score(labels_np, preds, zero_division=0))
        metrics["recall"] = float(recall_score(labels_np, preds, zero_division=0))
        metrics["bal_acc"] = float(balanced_accuracy_score(labels_np, preds))
    else:
        metrics.update({"f1": 0.0, "precision": 0.0, "recall": 0.0, "bal_acc": 0.0})

    metrics["_probs"] = probs.tolist()
    metrics["_labels"] = labels_all
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    train_set: list[dict],
    val_set: list[dict],
    *,
    node_feat_dim: int = 14,
    graph_feat_dim: int = 13,
    hidden: int = 64,
    out_dim: int = 128,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    n_epochs: int = 100,
    patience: int = 20,
    device_str: str = "cpu",
    seed: int = 42,
) -> tuple[AnomalyGNN, dict]:

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)

    model = AnomalyGNN(
        node_feat_dim=node_feat_dim,
        graph_feat_dim=graph_feat_dim,
        hidden=hidden,
        out_dim=out_dim,
        dropout=dropout,
    ).to(device)

    # Positive class weight for imbalanced labels
    n_pos = sum(s["label"] for s in train_set)
    n_neg = len(train_set) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)

    history: dict[str, list] = {
        "train_loss": [], "val_loss": [],
        "train_auc": [], "val_auc": [],
        "train_f1": [], "val_f1": [],
        "train_recall": [], "val_recall": [],
    }

    best_val_auc = 0.0
    best_state = None
    patience_count = 0

    print(f"\n{'Ep':>4}  {'Tr-Loss':>8}  {'Tr-AUC':>7}  {'Tr-F1':>7}  "
          f"{'Va-Loss':>8}  {'Va-AUC':>7}  {'Va-F1':>7}  {'Va-Rec':>7}  {'LR':>8}")
    print("-" * 80)

    # Shuffle train once per epoch
    rng = np.random.default_rng(seed)

    for epoch in range(1, n_epochs + 1):
        order = rng.permutation(len(train_set)).tolist()
        shuffled = [train_set[i] for i in order]

        tr = _run_epoch(model, shuffled, criterion, optimizer, device, train=True)
        va = _run_epoch(model, val_set, criterion, None, device, train=False)
        scheduler.step()

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_auc"].append(tr["auc"])
        history["val_auc"].append(va["auc"])
        history["train_f1"].append(tr["f1"])
        history["val_f1"].append(va["f1"])
        history["train_recall"].append(tr["recall"])
        history["val_recall"].append(va["recall"])

        current_lr = scheduler.get_last_lr()[0]

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>4}  {tr['loss']:>8.4f}  {tr['auc']:>7.4f}  {tr['f1']:>7.4f}  "
                  f"{va['loss']:>8.4f}  {va['auc']:>7.4f}  {va['f1']:>7.4f}  "
                  f"{va['recall']:>7.4f}  {current_lr:>8.6f}")

        # Early stopping on val AUC
        if va["auc"] > best_val_auc + 1e-4:
            best_val_auc = va["auc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"\nEarly stopping at epoch {epoch} (best val AUC={best_val_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nBest val AUC: {best_val_auc:.4f}")
    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    model: AnomalyGNN,
    samples: list[dict],
    device_str: str = "cpu",
    threshold: float = 0.5,
) -> dict[str, Any]:
    model.eval()
    device = torch.device(device_str)
    probs, labels = [], []
    for s in samples:
        x, a, gf, _ = _to_tensors(s, device)
        with torch.no_grad():
            logit = model(x, a, gf)
        probs.append(float(torch.sigmoid(logit).item()))
        labels.append(int(s["label"]))

    probs_np = np.array(probs)
    labels_np = np.array(labels)
    preds = (probs_np >= threshold).astype(int)

    # Find optimal threshold by F1 on this split
    best_thresh, best_f1 = threshold, 0.0
    for t in np.arange(0.2, 0.8, 0.05):
        p = (probs_np >= t).astype(int)
        f = f1_score(labels_np, p, zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, t

    preds_opt = (probs_np >= best_thresh).astype(int)

    return {
        "probs":        probs,
        "labels":       labels,
        "preds":        preds.tolist(),
        "preds_opt":    preds_opt.tolist(),
        "threshold":    threshold,
        "best_thresh":  float(best_thresh),
        "auc":          float(roc_auc_score(labels_np, probs_np)),
        "f1":           float(f1_score(labels_np, preds, zero_division=0)),
        "f1_opt":       float(f1_score(labels_np, preds_opt, zero_division=0)),
        "precision":    float(precision_score(labels_np, preds, zero_division=0)),
        "recall":       float(recall_score(labels_np, preds, zero_division=0)),
        "bal_acc":      float(balanced_accuracy_score(labels_np, preds)),
        "conf_matrix":  confusion_matrix(labels_np, preds).tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

_C = {
    "blue":   "#2D6A9F",
    "orange": "#E07B39",
    "green":  "#3BAB62",
    "red":    "#E74C3C",
    "purple": "#9B59B6",
    "gray":   "#95A5A6",
}


def plot_all(
    history: dict,
    test_eval: dict,
    test_samples: list[dict],
    out_dir: Path,
):
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#FAFAFA")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    # ── 1. Training curves: Loss ──────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, history["train_loss"], color=_C["blue"],   label="Train", linewidth=1.8)
    ax1.plot(epochs, history["val_loss"],   color=_C["orange"], label="Val",   linewidth=1.8)
    ax1.set_title("BCE Loss", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.3)
    ax1.spines[["top", "right"]].set_visible(False)

    # ── 2. Training curves: AUC ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history["train_auc"], color=_C["blue"],   label="Train", linewidth=1.8)
    ax2.plot(epochs, history["val_auc"],   color=_C["orange"], label="Val",   linewidth=1.8)
    ax2.axhline(0.5, color=_C["gray"], linestyle="--", alpha=0.5, label="Random")
    ax2.set_title("ROC-AUC", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("AUC")
    ax2.set_ylim(0.4, 1.0)
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
    ax2.spines[["top", "right"]].set_visible(False)

    # ── 3. Training curves: F1 + Recall ──────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(epochs, history["train_f1"],     color=_C["blue"],   label="Train F1", linewidth=1.8)
    ax3.plot(epochs, history["val_f1"],       color=_C["orange"], label="Val F1",   linewidth=1.8)
    ax3.plot(epochs, history["val_recall"],   color=_C["green"],  label="Val Recall", linewidth=1.2, linestyle="--")
    ax3.set_title("F1 & Recall", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1.05)
    ax3.legend(fontsize=8); ax3.grid(axis="y", alpha=0.3)
    ax3.spines[["top", "right"]].set_visible(False)

    # ── 4. ROC curve (test) ───────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    fpr, tpr, _ = roc_curve(test_eval["labels"], test_eval["probs"])
    ax4.plot(fpr, tpr, color=_C["blue"], linewidth=2.2,
             label=f"AUC={test_eval['auc']:.3f}")
    ax4.plot([0, 1], [0, 1], color=_C["gray"], linestyle="--", alpha=0.5)
    ax4.fill_between(fpr, tpr, alpha=0.08, color=_C["blue"])
    ax4.set_title("ROC Curve (Test Set)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("FPR"); ax4.set_ylabel("TPR")
    ax4.legend(fontsize=9); ax4.grid(alpha=0.3)
    ax4.spines[["top", "right"]].set_visible(False)

    # ── 5. Precision-Recall curve (test) ─────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    prec_arr, rec_arr, _ = precision_recall_curve(test_eval["labels"], test_eval["probs"])
    ax5.plot(rec_arr, prec_arr, color=_C["orange"], linewidth=2.2)
    baseline = np.mean(test_eval["labels"])
    ax5.axhline(baseline, color=_C["gray"], linestyle="--", alpha=0.5,
                label=f"Baseline={baseline:.2f}")
    ax5.set_title("Precision-Recall (Test)", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Recall"); ax5.set_ylabel("Precision")
    ax5.set_ylim(0, 1.05); ax5.set_xlim(0, 1.05)
    ax5.legend(fontsize=9); ax5.grid(alpha=0.3)
    ax5.spines[["top", "right"]].set_visible(False)

    # ── 6. Confusion matrix ───────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    cm = np.array(test_eval["conf_matrix"])
    im = ax6.imshow(cm, cmap="Blues", aspect="auto")
    ax6.set_xticks([0, 1]); ax6.set_yticks([0, 1])
    ax6.set_xticklabels(["No anomaly", "Anomaly"])
    ax6.set_yticklabels(["No anomaly", "Anomaly"])
    ax6.set_xlabel("Predicted"); ax6.set_ylabel("Actual")
    ax6.set_title("Confusion Matrix (Test)", fontsize=11, fontweight="bold")
    for (r, c), v in np.ndenumerate(cm):
        ax6.text(c, r, str(v), ha="center", va="center", fontsize=14,
                 color="white" if v > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax6, shrink=0.8)

    # ── 7. Prediction timeline (test set, sorted by timestamp) ───────────
    ax7 = fig.add_subplot(gs[2, :])
    ax7.set_facecolor("#F7F9FC")
    probs_arr = np.array(test_eval["probs"])
    labels_arr = np.array(test_eval["labels"])
    ts_arr = np.array([s["ts"] for s in test_samples])
    order = np.argsort(ts_arr)
    x = np.arange(len(order))

    ax7.fill_between(x, 0, probs_arr[order], alpha=0.25, color=_C["blue"])
    ax7.plot(x, probs_arr[order], color=_C["blue"], linewidth=1.5, label="P(anomaly) predicted")
    ax7.axhline(test_eval["best_thresh"], color=_C["orange"], linestyle="--",
                linewidth=1.2, label=f"Threshold={test_eval['best_thresh']:.2f}")

    # True label markers
    true_pos_x = x[labels_arr[order] == 1]
    true_neg_x = x[labels_arr[order] == 0]
    ax7.scatter(true_pos_x, np.full_like(true_pos_x, -0.04, dtype=float),
                marker="|", s=40, color=_C["red"], label="True anomaly", zorder=5)
    ax7.scatter(true_neg_x, np.full_like(true_neg_x, -0.04, dtype=float),
                marker="|", s=40, color=_C["green"], label="True normal", zorder=5, alpha=0.5)

    ax7.set_xlim(-0.5, len(order) - 0.5)
    ax7.set_ylim(-0.12, 1.08)
    ax7.set_xlabel("Test snapshots (ordered by timestamp)")
    ax7.set_ylabel("P(anomaly)")
    ax7.set_title("Anomaly Probability — Test Set Timeline", fontsize=12, fontweight="bold")
    ax7.legend(fontsize=8, loc="upper right", ncol=4)
    ax7.grid(axis="y", linestyle="--", alpha=0.3)
    ax7.spines[["top", "right"]].set_visible(False)

    # Summary text box
    summary = (
        f"Test  AUC={test_eval['auc']:.3f}  "
        f"F1={test_eval['f1_opt']:.3f}  "
        f"Prec={test_eval['precision']:.3f}  "
        f"Recall={test_eval['recall']:.3f}  "
        f"BalAcc={test_eval['bal_acc']:.3f}"
    )
    fig.text(0.5, 0.01, summary, ha="center", fontsize=10, color="#2D3436",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#DFE6E9", alpha=0.8))

    plt.suptitle("GNN Anomaly Predictor — Training & Evaluation", fontsize=14,
                 fontweight="bold", y=1.01)
    save_path = out_dir / "gnn_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Plot saved → {save_path}")
    return save_path
