"""Synthetic graph generators for benchmarking GNN models.

Generates stochastic block model (SBM) graphs for community detection,
Erdős–Rényi random graphs, and Barabási–Albert preferential attachment
graphs. Each generator returns node features, edge indices, and labels.
"""

from __future__ import annotations

import math
import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class GraphData:
    """Container for a single graph's data.

    Attributes:
        x: Node feature matrix [num_nodes, feature_dim].
        edge_index: Edge indices in COO format [2, num_edges].
        y: Node or graph labels.
        num_nodes: Number of nodes.
        num_edges: Number of edges.
    """

    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    num_nodes: int
    num_edges: int


def generate_sbm(
    num_nodes: int = 200,
    num_communities: int = 4,
    p_intra: float = 0.3,
    p_inter: float = 0.01,
    feature_dim: int = 16,
    seed: Optional[int] = None,
) -> GraphData:
    """Generate a stochastic block model graph.

    Creates a graph with planted community structure where nodes within
    the same community are connected with probability p_intra and nodes
    in different communities with probability p_inter.

    Args:
        num_nodes: Total number of nodes.
        num_communities: Number of communities.
        p_intra: Edge probability within communities.
        p_inter: Edge probability between communities.
        feature_dim: Dimension of node features.
        seed: Random seed for reproducibility.

    Returns:
        GraphData with community labels as node labels.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    labels = np.array([i % num_communities for i in range(num_nodes)])
    np.random.shuffle(labels)

    src_list, dst_list = [], []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            p = p_intra if labels[i] == labels[j] else p_inter
            if np.random.random() < p:
                src_list.extend([i, j])
                dst_list.extend([j, i])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    community_centers = torch.randn(num_communities, feature_dim)
    y = torch.tensor(labels, dtype=torch.long)
    x = community_centers[y] + 0.5 * torch.randn(num_nodes, feature_dim)

    return GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=num_nodes,
        num_edges=edge_index.size(1),
    )


def generate_random_graph(
    num_nodes: int = 100,
    edge_prob: float = 0.1,
    feature_dim: int = 16,
    num_classes: int = 3,
    seed: Optional[int] = None,
) -> GraphData:
    """Generate an Erdős–Rényi random graph.

    Each possible edge exists independently with probability edge_prob.
    Node features are random and labels are assigned randomly.

    Args:
        num_nodes: Number of nodes.
        edge_prob: Probability of each edge.
        feature_dim: Dimension of node features.
        num_classes: Number of random label classes.
        seed: Random seed for reproducibility.

    Returns:
        GraphData with random labels.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    src_list, dst_list = [], []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if np.random.random() < edge_prob:
                src_list.extend([i, j])
                dst_list.extend([j, i])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    x = torch.randn(num_nodes, feature_dim)
    y = torch.randint(0, num_classes, (num_nodes,))

    return GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=num_nodes,
        num_edges=edge_index.size(1),
    )


def generate_ba_graph(
    num_nodes: int = 200,
    num_attachments: int = 3,
    feature_dim: int = 16,
    num_classes: int = 4,
    seed: Optional[int] = None,
) -> GraphData:
    """Generate a Barabási–Albert preferential attachment graph.

    Starts with a small clique and adds nodes one at a time, each
    connecting to existing nodes with probability proportional to degree.

    Args:
        num_nodes: Total number of nodes.
        num_attachments: Edges added per new node.
        feature_dim: Dimension of node features.
        num_classes: Number of label classes (degree-based).
        seed: Random seed for reproducibility.

    Returns:
        GraphData with degree-based labels.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    m0 = num_attachments + 1
    adj: list[list[int]] = [[] for _ in range(num_nodes)]

    for i in range(m0):
        for j in range(i + 1, m0):
            adj[i].append(j)
            adj[j].append(i)

    degrees = [len(adj[i]) for i in range(num_nodes)]
    targets = []
    for i in range(m0):
        targets.extend([i] * degrees[i])

    for new_node in range(m0, num_nodes):
        chosen = set()
        while len(chosen) < num_attachments and len(targets) > 0:
            idx = np.random.randint(len(targets))
            t = targets[idx]
            if t != new_node and t not in chosen:
                chosen.add(t)

        for t in chosen:
            adj[new_node].append(t)
            adj[t].append(new_node)
            targets.extend([new_node, t])
            degrees[new_node] += 1
            degrees[t] += 1

    src_list, dst_list = [], []
    for i in range(num_nodes):
        for j in adj[i]:
            src_list.append(i)
            dst_list.append(j)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    x = torch.randn(num_nodes, feature_dim)

    deg_tensor = torch.tensor(degrees, dtype=torch.float)
    boundaries = torch.quantile(deg_tensor, torch.linspace(0, 1, num_classes + 1))
    y = torch.bucketize(deg_tensor, boundaries[1:-1])

    return GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=num_nodes,
        num_edges=edge_index.size(1),
    )


def generate_graph_classification_dataset(
    num_graphs: int = 100,
    min_nodes: int = 20,
    max_nodes: int = 80,
    num_classes: int = 3,
    feature_dim: int = 8,
    seed: Optional[int] = None,
) -> list[GraphData]:
    """Generate a dataset of graphs for graph classification.

    Each graph is an SBM with a different number of communities,
    and the graph label is the number of communities.

    Args:
        num_graphs: Number of graphs to generate.
        min_nodes: Minimum nodes per graph.
        max_nodes: Maximum nodes per graph.
        num_classes: Number of graph classes.
        feature_dim: Node feature dimension.
        seed: Random seed for reproducibility.

    Returns:
        List of GraphData objects with graph-level labels.
    """
    if seed is not None:
        np.random.seed(seed)

    graphs = []
    for i in range(num_graphs):
        label = i % num_classes
        n_communities = label + 2
        n_nodes = np.random.randint(min_nodes, max_nodes + 1)
        g = generate_sbm(
            num_nodes=n_nodes,
            num_communities=n_communities,
            p_intra=0.3,
            p_inter=0.02,
            feature_dim=feature_dim,
        )
        g.y = torch.tensor(label, dtype=torch.long)
        graphs.append(g)

    return graphs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic graphs")
    parser.add_argument("--type", choices=["sbm", "er", "ba", "dataset"], default="sbm")
    parser.add_argument("--num-nodes", type=int, default=100)
    parser.add_argument("--num-graphs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.type == "sbm":
        g = generate_sbm(num_nodes=args.num_nodes, seed=args.seed)
        print(f"SBM: {g.num_nodes} nodes, {g.num_edges} edges")
        print(f"  Features: {g.x.shape}, Labels: {g.y.unique().tolist()}")
    elif args.type == "er":
        g = generate_random_graph(num_nodes=args.num_nodes, seed=args.seed)
        print(f"ER: {g.num_nodes} nodes, {g.num_edges} edges")
    elif args.type == "ba":
        g = generate_ba_graph(num_nodes=args.num_nodes, seed=args.seed)
        print(f"BA: {g.num_nodes} nodes, {g.num_edges} edges")
        print(f"  Degree-based labels: {g.y.unique().tolist()}")
    elif args.type == "dataset":
        ds = generate_graph_classification_dataset(
            num_graphs=args.num_graphs, seed=args.seed
        )
        print(f"Generated {len(ds)} graphs for classification")
        sizes = [g.num_nodes for g in ds]
        print(f"  Node counts: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.0f}")
