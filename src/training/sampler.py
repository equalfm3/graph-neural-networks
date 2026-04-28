"""Neighbor sampling and mini-batch construction for GNN training.

Implements the GraphSAGE-style neighbor sampling strategy where each
layer samples a fixed number of neighbors per node, bounding the
computational graph size for mini-batch training on large graphs.
"""

from __future__ import annotations

import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class MiniBatch:
    """A sampled mini-batch for GNN training.

    Attributes:
        x: Node features for all nodes in the subgraph.
        edge_index: Edges in the sampled subgraph.
        target_nodes: Original indices of the target (seed) nodes.
        node_map: Mapping from original to subgraph node indices.
        batch_size: Number of seed nodes.
    """

    x: torch.Tensor
    edge_index: torch.Tensor
    target_nodes: torch.Tensor
    node_map: dict[int, int]
    batch_size: int


class NeighborSampler:
    """Layer-wise neighbor sampling for mini-batch GNN training.

    For each seed node, samples a fixed number of neighbors at each
    GNN layer. The fan-out at each layer controls the trade-off between
    computation cost and representation quality.

    Attributes:
        edge_index: Full graph edge indices [2, num_edges].
        num_nodes: Total number of nodes.
        fan_out: Number of neighbors to sample per layer.
    """

    def __init__(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        fan_out: list[int] | None = None,
    ) -> None:
        """Initialize neighbor sampler.

        Args:
            edge_index: Edge indices [2, num_edges] of the full graph.
            num_nodes: Total number of nodes.
            fan_out: Neighbors to sample per layer, e.g. [25, 10].
                Defaults to [25, 10] for a 2-layer GNN.
        """
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.fan_out = fan_out or [25, 10]

        self._adj: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
        src, dst = edge_index[0].tolist(), edge_index[1].tolist()
        for s, d in zip(src, dst):
            self._adj[d].append(s)

    def sample(
        self,
        seed_nodes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, int]]:
        """Sample multi-hop neighborhoods for seed nodes.

        Args:
            seed_nodes: Target node indices [batch_size].

        Returns:
            Tuple of (all_nodes, sampled_edge_index, node_map) where
            node_map maps original indices to subgraph indices.
        """
        current_nodes = set(seed_nodes.tolist())
        all_nodes = set(seed_nodes.tolist())
        sampled_edges: list[tuple[int, int]] = []

        for layer_idx in range(len(self.fan_out) - 1, -1, -1):
            k = self.fan_out[layer_idx]
            next_nodes: set[int] = set()

            for node in current_nodes:
                neighbors = self._adj[node]
                if len(neighbors) == 0:
                    continue

                if len(neighbors) <= k:
                    sampled = neighbors
                else:
                    indices = np.random.choice(len(neighbors), k, replace=False)
                    sampled = [neighbors[i] for i in indices]

                for neigh in sampled:
                    sampled_edges.append((neigh, node))
                    next_nodes.add(neigh)

            all_nodes.update(next_nodes)
            current_nodes = next_nodes

        sorted_nodes = sorted(all_nodes)
        node_map = {orig: new for new, orig in enumerate(sorted_nodes)}

        if sampled_edges:
            src = [node_map[e[0]] for e in sampled_edges]
            dst = [node_map[e[1]] for e in sampled_edges]
            edge_index = torch.tensor([src, dst], dtype=torch.long)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)

        all_node_tensor = torch.tensor(sorted_nodes, dtype=torch.long)
        return all_node_tensor, edge_index, node_map

    def get_mini_batches(
        self,
        node_indices: torch.Tensor,
        x: torch.Tensor,
        batch_size: int = 256,
        shuffle: bool = True,
    ) -> list[MiniBatch]:
        """Generate mini-batches with sampled neighborhoods.

        Args:
            node_indices: Indices of nodes to train on.
            x: Full node feature matrix [num_nodes, feature_dim].
            batch_size: Number of seed nodes per batch.
            shuffle: Whether to shuffle node order.

        Returns:
            List of MiniBatch objects.
        """
        if shuffle:
            perm = torch.randperm(node_indices.size(0))
            node_indices = node_indices[perm]

        batches = []
        for start in range(0, node_indices.size(0), batch_size):
            seed = node_indices[start : start + batch_size]
            all_nodes, edge_index, node_map = self.sample(seed)

            batch_x = x[all_nodes]
            batches.append(MiniBatch(
                x=batch_x,
                edge_index=edge_index,
                target_nodes=seed,
                node_map=node_map,
                batch_size=seed.size(0),
            ))

        return batches


if __name__ == "__main__":
    num_nodes = 1000
    num_edges = 5000
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    x = torch.randn(num_nodes, 16)

    sampler = NeighborSampler(edge_index, num_nodes, fan_out=[25, 10])

    seed = torch.arange(0, 32)
    all_nodes, sub_edges, node_map = sampler.sample(seed)
    print(f"Seed: {seed.size(0)} nodes")
    print(f"Subgraph: {all_nodes.size(0)} nodes, {sub_edges.size(1)} edges")

    train_nodes = torch.arange(0, 500)
    batches = sampler.get_mini_batches(train_nodes, x, batch_size=64)
    print(f"\nMini-batches: {len(batches)}")
    for i, b in enumerate(batches[:3]):
        print(f"  Batch {i}: {b.batch_size} seeds, {b.x.size(0)} total nodes, "
              f"{b.edge_index.size(1)} edges")
