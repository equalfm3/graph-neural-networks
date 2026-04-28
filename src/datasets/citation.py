"""Citation network dataset loader.

Generates synthetic citation-style graphs that mimic the structure of
Cora, CiteSeer, and PubMed. Each node represents a paper with a
bag-of-words feature vector, and edges represent citations.
"""

from __future__ import annotations

import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional

from src.datasets.synthetic import GraphData


@dataclass
class CitationSplit:
    """Train/val/test split masks for a citation dataset.

    Attributes:
        graph: The full graph data.
        train_mask: Boolean mask for training nodes.
        val_mask: Boolean mask for validation nodes.
        test_mask: Boolean mask for test nodes.
    """

    graph: GraphData
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


_DATASET_CONFIGS = {
    "cora": {"num_nodes": 2708, "num_classes": 7, "feature_dim": 1433},
    "citeseer": {"num_nodes": 3327, "num_classes": 6, "feature_dim": 3703},
    "pubmed": {"num_nodes": 500, "num_classes": 3, "feature_dim": 500},
}


def _generate_citation_graph(
    num_nodes: int,
    num_classes: int,
    feature_dim: int,
    avg_degree: float = 4.0,
    homophily: float = 0.8,
    seed: Optional[int] = None,
) -> GraphData:
    """Generate a synthetic citation graph with homophilic structure.

    Nodes in the same class are more likely to be connected, mimicking
    the citation patterns in real academic networks.

    Args:
        num_nodes: Number of nodes (papers).
        num_classes: Number of topic classes.
        feature_dim: Dimension of bag-of-words features.
        avg_degree: Average node degree.
        homophily: Probability that an edge connects same-class nodes.
        seed: Random seed for reproducibility.

    Returns:
        GraphData with citation structure.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    labels = np.random.randint(0, num_classes, num_nodes)

    class_vocab = {}
    vocab_per_class = feature_dim // num_classes
    for c in range(num_classes):
        start = c * vocab_per_class
        end = min(start + vocab_per_class, feature_dim)
        class_vocab[c] = list(range(start, end))

    features = np.zeros((num_nodes, feature_dim), dtype=np.float32)
    for i in range(num_nodes):
        c = labels[i]
        vocab = class_vocab[c]
        num_words = np.random.randint(5, min(30, len(vocab) + 1))
        chosen = np.random.choice(vocab, size=num_words, replace=True)
        for w in chosen:
            features[i, w] += 1.0
        noise_words = np.random.randint(0, feature_dim, size=3)
        for w in noise_words:
            features[i, w] += 0.5

    row_sums = features.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    features = features / row_sums

    num_edges = int(num_nodes * avg_degree)
    src_list, dst_list = [], []
    edge_set = set()

    while len(src_list) < num_edges:
        batch_size = num_edges - len(src_list)
        sources = np.random.randint(0, num_nodes, batch_size)
        for s in sources:
            if np.random.random() < homophily:
                same_class = np.where(labels == labels[s])[0]
                t = np.random.choice(same_class)
            else:
                t = np.random.randint(0, num_nodes)

            if s != t and (s, t) not in edge_set:
                edge_set.add((s, t))
                edge_set.add((t, s))
                src_list.extend([s, t])
                dst_list.extend([t, s])

            if len(src_list) >= num_edges:
                break

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    x = torch.from_numpy(features)
    y = torch.tensor(labels, dtype=torch.long)

    return GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=num_nodes,
        num_edges=edge_index.size(1),
    )


def load_citation_dataset(
    name: str = "cora",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> CitationSplit:
    """Load a synthetic citation dataset with train/val/test splits.

    Args:
        name: Dataset name ('cora', 'citeseer', 'pubmed').
        train_ratio: Fraction of nodes for training.
        val_ratio: Fraction of nodes for validation.
        seed: Random seed for reproducibility.

    Returns:
        CitationSplit with graph data and split masks.

    Raises:
        ValueError: If dataset name is not recognized.
    """
    name = name.lower()
    if name not in _DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(_DATASET_CONFIGS)}")

    config = _DATASET_CONFIGS[name]
    graph = _generate_citation_graph(
        num_nodes=config["num_nodes"],
        num_classes=config["num_classes"],
        feature_dim=config["feature_dim"],
        seed=seed,
    )

    num_nodes = graph.num_nodes
    perm = torch.randperm(num_nodes, generator=torch.Generator().manual_seed(seed))

    n_train = int(num_nodes * train_ratio)
    n_val = int(num_nodes * val_ratio)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train : n_train + n_val]] = True
    test_mask[perm[n_train + n_val :]] = True

    return CitationSplit(
        graph=graph,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )


if __name__ == "__main__":
    for name in ("cora", "citeseer", "pubmed"):
        split = load_citation_dataset(name)
        g = split.graph
        print(f"{name}: {g.num_nodes} nodes, {g.num_edges} edges, "
              f"features={g.x.shape[1]}, classes={g.y.unique().size(0)}")
        print(f"  Train: {split.train_mask.sum()}, Val: {split.val_mask.sum()}, "
              f"Test: {split.test_mask.sum()}")
