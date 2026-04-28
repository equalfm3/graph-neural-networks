"""Evaluation metrics for GNN tasks.

Provides accuracy, F1 score, AUC-ROC, and ranking metrics for
node classification, link prediction, and graph classification.
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Optional


def compute_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute classification accuracy.

    Args:
        logits: Predicted logits [num_nodes, num_classes].
        labels: Ground truth labels [num_nodes].
        mask: Optional boolean mask to select nodes.

    Returns:
        Accuracy as a float in [0, 1].
    """
    preds = logits.argmax(dim=-1)
    if mask is not None:
        preds = preds[mask]
        labels = labels[mask]
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / max(total, 1)


def compute_f1(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average: str = "macro",
    mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute F1 score for multi-class classification.

    Args:
        logits: Predicted logits [num_nodes, num_classes].
        labels: Ground truth labels [num_nodes].
        average: Averaging method ('macro', 'micro', 'weighted').
        mask: Optional boolean mask to select nodes.

    Returns:
        F1 score as a float in [0, 1].
    """
    preds = logits.argmax(dim=-1)
    if mask is not None:
        preds = preds[mask]
        labels = labels[mask]

    preds_np = preds.cpu().numpy()
    labels_np = labels.cpu().numpy()
    classes = np.unique(np.concatenate([preds_np, labels_np]))

    if average == "micro":
        correct = (preds_np == labels_np).sum()
        return float(correct / max(len(labels_np), 1))

    f1_scores = []
    weights = []
    for c in classes:
        tp = ((preds_np == c) & (labels_np == c)).sum()
        fp = ((preds_np == c) & (labels_np != c)).sum()
        fn = ((preds_np != c) & (labels_np == c)).sum()

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1_scores.append(f1)
        weights.append((labels_np == c).sum())

    if average == "macro":
        return float(np.mean(f1_scores))
    elif average == "weighted":
        total = sum(weights)
        return float(sum(f * w for f, w in zip(f1_scores, weights)) / max(total, 1))
    return float(np.mean(f1_scores))


def compute_auc(
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Compute AUC-ROC for binary classification (link prediction).

    Args:
        scores: Predicted scores [num_samples].
        labels: Binary labels (0 or 1) [num_samples].

    Returns:
        AUC-ROC score as a float in [0, 1].
    """
    scores_np = scores.detach().cpu().numpy()
    labels_np = labels.cpu().numpy()

    sorted_idx = np.argsort(-scores_np)
    sorted_labels = labels_np[sorted_idx]

    n_pos = sorted_labels.sum()
    n_neg = len(sorted_labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    tpr_sum = 0.0
    tp = 0
    for label in sorted_labels:
        if label == 1:
            tp += 1
        else:
            tpr_sum += tp

    auc = tpr_sum / (n_pos * n_neg)
    return float(auc)


def compute_hits_at_k(
    scores: torch.Tensor,
    labels: torch.Tensor,
    k: int = 10,
) -> float:
    """Compute Hits@K for link prediction ranking.

    Args:
        scores: Predicted scores [num_candidates].
        labels: Binary labels [num_candidates].
        k: Number of top predictions to consider.

    Returns:
        Hits@K as a float in [0, 1].
    """
    _, top_indices = scores.topk(min(k, scores.size(0)))
    top_labels = labels[top_indices]
    return float(top_labels.sum().item() / max(labels.sum().item(), 1))


def compute_mrr(
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Compute Mean Reciprocal Rank for link prediction.

    Args:
        scores: Predicted scores [num_candidates].
        labels: Binary labels [num_candidates].

    Returns:
        MRR as a float in [0, 1].
    """
    sorted_idx = scores.argsort(descending=True)
    sorted_labels = labels[sorted_idx]

    positive_ranks = (sorted_labels == 1).nonzero(as_tuple=True)[0] + 1
    if positive_ranks.size(0) == 0:
        return 0.0

    reciprocal_ranks = 1.0 / positive_ranks.float()
    return float(reciprocal_ranks.mean().item())


if __name__ == "__main__":
    num_nodes, num_classes = 100, 5
    logits = torch.randn(num_nodes, num_classes)
    labels = torch.randint(0, num_classes, (num_nodes,))

    acc = compute_accuracy(logits, labels)
    f1_macro = compute_f1(logits, labels, average="macro")
    f1_micro = compute_f1(logits, labels, average="micro")
    print(f"Node classification: acc={acc:.3f}, F1(macro)={f1_macro:.3f}, "
          f"F1(micro)={f1_micro:.3f}")

    scores = torch.randn(200)
    binary_labels = torch.randint(0, 2, (200,))
    auc = compute_auc(scores, binary_labels)
    hits = compute_hits_at_k(scores, binary_labels, k=20)
    mrr = compute_mrr(scores, binary_labels)
    print(f"Link prediction: AUC={auc:.3f}, Hits@20={hits:.3f}, MRR={mrr:.3f}")
