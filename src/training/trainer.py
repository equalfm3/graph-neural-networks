"""Training loop with early stopping and logging for GNN models.

Supports node classification with learning rate scheduling, gradient
clipping, and validation-based early stopping.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.training.metrics import compute_accuracy, compute_f1


class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving.

    Attributes:
        patience: Number of epochs to wait before stopping.
        min_delta: Minimum improvement to count as progress.
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-4) -> None:
        """Initialize early stopping.

        Args:
            patience: Epochs to wait for improvement.
            min_delta: Minimum loss decrease to count as improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Check if training should stop.

        Args:
            val_loss: Current validation loss.

        Returns:
            True if training should stop.
        """
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class Trainer:
    """GNN training manager for node classification.

    Handles the training loop, validation, early stopping, and logging.

    Attributes:
        model: The GNN model to train.
        optimizer: Parameter optimizer.
        scheduler: Learning rate scheduler.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
        grad_clip: float = 1.0,
    ) -> None:
        """Initialize trainer.

        Args:
            model: GNN model to train.
            lr: Learning rate.
            weight_decay: L2 regularization weight.
            grad_clip: Maximum gradient norm for clipping.
        """
        self.model = model
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=10
        )

    def train_epoch(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
    ) -> float:
        """Run one training epoch for node classification.

        Args:
            x: Node features [num_nodes, feature_dim].
            edge_index: Edge indices [2, num_edges].
            labels: Node labels [num_nodes].
            train_mask: Boolean mask for training nodes.

        Returns:
            Training loss value.
        """
        self.model.train()
        self.optimizer.zero_grad()

        logits = self.model(x, edge_index)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])

        loss.backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def evaluate(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, float]:
        """Evaluate model on a set of nodes.

        Args:
            x: Node features [num_nodes, feature_dim].
            edge_index: Edge indices [2, num_edges].
            labels: Node labels [num_nodes].
            mask: Boolean mask for evaluation nodes.

        Returns:
            Dictionary with 'loss', 'accuracy', and 'f1' metrics.
        """
        self.model.eval()
        logits = self.model(x, edge_index)
        loss = F.cross_entropy(logits[mask], labels[mask]).item()
        acc = compute_accuracy(logits, labels, mask)
        f1 = compute_f1(logits, labels, average="macro", mask=mask)
        return {"loss": loss, "accuracy": acc, "f1": f1}

    def fit(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        epochs: int = 200,
        patience: int = 20,
        verbose: bool = True,
    ) -> dict[str, list[float]]:
        """Full training loop with early stopping.

        Args:
            x: Node features [num_nodes, feature_dim].
            edge_index: Edge indices [2, num_edges].
            labels: Node labels [num_nodes].
            train_mask: Boolean mask for training nodes.
            val_mask: Boolean mask for validation nodes.
            epochs: Maximum number of training epochs.
            patience: Early stopping patience.
            verbose: If True, print progress every 10 epochs.

        Returns:
            Dictionary of training history lists.
        """
        early_stop = EarlyStopping(patience=patience)
        history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [], "val_acc": [],
        }

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(x, edge_index, labels, train_mask)
            val_metrics = self.evaluate(x, edge_index, labels, val_mask)

            self.scheduler.step(val_metrics["loss"])

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])

            if verbose and epoch % 10 == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch:3d} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val Acc: {val_metrics['accuracy']:.4f} | "
                    f"LR: {lr:.6f}"
                )

            if early_stop.step(val_metrics["loss"]):
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

        return history


if __name__ == "__main__":
    from src.datasets.citation import load_citation_dataset
    from src.models.node_classifier import NodeClassifier

    split = load_citation_dataset("cora", seed=42)
    g = split.graph
    model = NodeClassifier(g.x.size(1), 64, g.y.unique().size(0), layer_type="gcn")
    trainer = Trainer(model, lr=0.01)
    history = trainer.fit(
        g.x, g.edge_index, g.y,
        split.train_mask, split.val_mask,
        epochs=50, patience=20,
    )
    test = trainer.evaluate(g.x, g.edge_index, g.y, split.test_mask)
    print(f"\nTest: acc={test['accuracy']:.4f}, f1={test['f1']:.4f}")
