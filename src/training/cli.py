"""Command-line interface for training GNN models.

Provides a unified CLI for node classification and link prediction
tasks with configurable model architecture, dataset, and hyperparameters.
"""

from __future__ import annotations

import argparse
import time
import torch
import torch.nn.functional as F

from src.models.node_classifier import NodeClassifier
from src.models.link_predictor import LinkPredictor
from src.datasets.citation import load_citation_dataset
from src.training.trainer import Trainer
from src.training.metrics import compute_auc


def _train_node_classification(args: argparse.Namespace) -> None:
    """Run node classification training pipeline.

    Args:
        args: Parsed command-line arguments.
    """
    split = load_citation_dataset(args.dataset, seed=args.seed)
    g = split.graph

    model = NodeClassifier(
        in_features=g.x.size(1),
        hidden_dim=args.hidden,
        num_classes=g.y.unique().size(0),
        num_layers=args.num_layers,
        layer_type=args.model,
        dropout=args.dropout,
    )

    print(f"Model: {args.model.upper()} | Dataset: {args.dataset}")
    print(f"Nodes: {g.num_nodes} | Edges: {g.num_edges} | "
          f"Features: {g.x.size(1)} | Classes: {g.y.unique().size(0)}")
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}\n")

    trainer = Trainer(model, lr=args.lr, weight_decay=args.weight_decay)
    start = time.time()
    trainer.fit(
        g.x, g.edge_index, g.y,
        split.train_mask, split.val_mask,
        epochs=args.epochs, patience=args.patience,
    )
    elapsed = time.time() - start

    test_metrics = trainer.evaluate(g.x, g.edge_index, g.y, split.test_mask)
    print(f"\nTest Results ({elapsed:.1f}s):")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {test_metrics['f1']:.4f}")


def _train_link_prediction(args: argparse.Namespace) -> None:
    """Run link prediction training pipeline.

    Args:
        args: Parsed command-line arguments.
    """
    split = load_citation_dataset(args.dataset, seed=args.seed)
    g = split.graph

    model = LinkPredictor(
        in_features=g.x.size(1),
        hidden_dim=args.hidden,
        embedding_dim=args.hidden // 2,
        num_layers=args.num_layers,
        layer_type=args.model,
        dropout=args.dropout,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    num_edges = g.edge_index.size(1)
    n_train = int(num_edges * 0.8)
    perm = torch.randperm(num_edges)
    train_edges = g.edge_index[:, perm[:n_train]]
    test_edges = g.edge_index[:, perm[n_train:]]

    print(f"Link Prediction: {args.model.upper()} | {args.dataset}")
    print(f"Train edges: {train_edges.size(1)} | Test edges: {test_edges.size(1)}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        neg_edges = LinkPredictor.negative_sample(
            train_edges, g.num_nodes, train_edges.size(1)
        )

        pos_scores = model(g.x, train_edges, train_edges)
        neg_scores = model(g.x, train_edges, neg_edges)

        pos_loss = F.binary_cross_entropy_with_logits(
            pos_scores, torch.ones_like(pos_scores)
        )
        neg_loss = F.binary_cross_entropy_with_logits(
            neg_scores, torch.zeros_like(neg_scores)
        )
        loss = pos_loss + neg_loss

        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                test_pos = model(g.x, train_edges, test_edges)
                test_neg_edges = LinkPredictor.negative_sample(
                    test_edges, g.num_nodes, test_edges.size(1)
                )
                test_neg = model(g.x, train_edges, test_neg_edges)
                all_scores = torch.cat([test_pos, test_neg])
                all_labels = torch.cat([
                    torch.ones_like(test_pos),
                    torch.zeros_like(test_neg),
                ])
                auc = compute_auc(all_scores, all_labels)
            print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | AUC: {auc:.4f}")


def main() -> None:
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(description="Train GNN models")
    parser.add_argument("--model", choices=["gcn", "gat", "sage"], default="gcn")
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--task", choices=["node_classification", "link_prediction"],
                        default="node_classification")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    if args.task == "node_classification":
        _train_node_classification(args)
    elif args.task == "link_prediction":
        _train_link_prediction(args)


if __name__ == "__main__":
    main()
