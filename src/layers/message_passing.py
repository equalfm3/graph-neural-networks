"""Base message passing interface for graph neural networks.

Implements the generic message-passing framework where each node collects
messages from its neighbors, aggregates them, and updates its representation.
All GNN layers (GCN, GAT, GraphSAGE) inherit from this base class.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional


class MessagePassingLayer(nn.Module):
    """Abstract base class for message passing GNN layers.

    The forward pass follows three steps:
        1. message() — compute messages from source to target nodes
        2. aggregate() — aggregate messages at each target node
        3. update() — combine aggregated messages with node features

    Attributes:
        aggr: Aggregation method ('sum', 'mean', 'max').
    """

    def __init__(self, aggr: str = "sum") -> None:
        """Initialize message passing layer.

        Args:
            aggr: Aggregation type. One of 'sum', 'mean', 'max'.
        """
        super().__init__()
        if aggr not in ("sum", "mean", "max"):
            raise ValueError(f"Unsupported aggregation: {aggr}")
        self.aggr = aggr

    def message(
        self,
        x_j: torch.Tensor,
        x_i: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute messages from source nodes to target nodes.

        Args:
            x_j: Source node features [num_edges, feature_dim].
            x_i: Target node features [num_edges, feature_dim].
            edge_index: Edge indices [2, num_edges].
            edge_weight: Optional edge weights [num_edges].

        Returns:
            Messages tensor [num_edges, message_dim].
        """
        if edge_weight is not None:
            return x_j * edge_weight.unsqueeze(-1)
        return x_j

    def aggregate(
        self,
        messages: torch.Tensor,
        target_index: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Aggregate messages at each target node.

        Args:
            messages: Messages tensor [num_edges, message_dim].
            target_index: Target node indices [num_edges].
            num_nodes: Total number of nodes in the graph.

        Returns:
            Aggregated features [num_nodes, message_dim].
        """
        dim_size = num_nodes
        out = torch.zeros(dim_size, messages.size(-1), device=messages.device)

        if self.aggr == "sum":
            out.scatter_add_(0, target_index.unsqueeze(-1).expand_as(messages), messages)
        elif self.aggr == "mean":
            out.scatter_add_(0, target_index.unsqueeze(-1).expand_as(messages), messages)
            count = torch.zeros(dim_size, 1, device=messages.device)
            ones = torch.ones(target_index.size(0), 1, device=messages.device)
            count.scatter_add_(0, target_index.unsqueeze(-1), ones)
            count = count.clamp(min=1)
            out = out / count
        elif self.aggr == "max":
            out.fill_(float("-inf"))
            out.scatter_reduce_(
                0,
                target_index.unsqueeze(-1).expand_as(messages),
                messages,
                reduce="amax",
                include_self=False,
            )
            out[out == float("-inf")] = 0.0
        return out

    def update(
        self,
        aggr_out: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Update node representations with aggregated messages.

        Args:
            aggr_out: Aggregated neighbor messages [num_nodes, message_dim].
            x: Original node features [num_nodes, feature_dim].

        Returns:
            Updated node features [num_nodes, out_dim].
        """
        return aggr_out

    def propagate(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the full message passing pipeline.

        Args:
            x: Node feature matrix [num_nodes, feature_dim].
            edge_index: Edge indices [2, num_edges] in COO format.
            edge_weight: Optional edge weights [num_edges].

        Returns:
            Updated node features [num_nodes, out_dim].
        """
        source, target = edge_index[0], edge_index[1]
        x_j = x[source]
        x_i = x[target]

        messages = self.message(x_j, x_i, edge_index, edge_weight)
        aggr_out = self.aggregate(messages, target, x.size(0))
        return self.update(aggr_out, x)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through the message passing layer.

        Args:
            x: Node feature matrix [num_nodes, feature_dim].
            edge_index: Edge indices [2, num_edges].
            edge_weight: Optional edge weights [num_edges].

        Returns:
            Updated node features [num_nodes, out_dim].
        """
        return self.propagate(x, edge_index, edge_weight)


if __name__ == "__main__":
    num_nodes, feature_dim, num_edges = 10, 16, 30
    x = torch.randn(num_nodes, feature_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))

    for aggr in ("sum", "mean", "max"):
        layer = MessagePassingLayer(aggr=aggr)
        out = layer(x, edge_index)
        print(f"Aggregation={aggr}: input {x.shape} -> output {out.shape}")
