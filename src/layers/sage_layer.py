"""GraphSAGE layer with neighbor sampling.

Implements the inductive learning approach from Hamilton et al. (2017):
    h_N(v) = AGGREGATE({h_u : u ∈ SAMPLE(N(v), S)})
    h_v = σ(W · [h_v || h_N(v)])

Supports mean, max-pool, and sum aggregators.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.layers.message_passing import MessagePassingLayer


class GraphSAGELayer(MessagePassingLayer):
    """GraphSAGE layer with configurable aggregation.

    Concatenates the node's own features with aggregated neighbor features,
    then applies a linear transformation and optional L2 normalization.

    Attributes:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        aggregator_type: Type of aggregation ('mean', 'max', 'sum').
        normalize: Whether to L2-normalize output embeddings.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        aggregator_type: str = "mean",
        normalize: bool = True,
        bias: bool = True,
    ) -> None:
        """Initialize GraphSAGE layer.

        Args:
            in_features: Size of input features per node.
            out_features: Size of output features per node.
            aggregator_type: Aggregation method ('mean', 'max', 'sum').
            normalize: If True, L2-normalize output embeddings.
            bias: If True, add learnable bias.
        """
        aggr_map = {"mean": "mean", "max": "max", "sum": "sum"}
        if aggregator_type not in aggr_map:
            raise ValueError(f"Unsupported aggregator: {aggregator_type}")
        super().__init__(aggr=aggr_map[aggregator_type])

        self.in_features = in_features
        self.out_features = out_features
        self.aggregator_type = aggregator_type
        self.normalize_output = normalize

        self.weight_self = nn.Linear(in_features, out_features, bias=False)
        self.weight_neigh = nn.Linear(in_features, out_features, bias=False)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize parameters using Glorot uniform."""
        nn.init.xavier_uniform_(self.weight_self.weight)
        nn.init.xavier_uniform_(self.weight_neigh.weight)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: aggregate neighbors and combine with self.

        Args:
            x: Node features [num_nodes, in_features].
            edge_index: Edge indices [2, num_edges].
            edge_weight: Optional edge weights [num_edges].

        Returns:
            Updated node features [num_nodes, out_features].
        """
        neigh_agg = self.propagate(x, edge_index, edge_weight)

        out = self.weight_self(x) + self.weight_neigh(neigh_agg)

        if self.bias is not None:
            out = out + self.bias

        if self.normalize_output:
            out = F.normalize(out, p=2, dim=-1)

        return out

    def __repr__(self) -> str:
        return (
            f"GraphSAGELayer({self.in_features}, {self.out_features}, "
            f"aggr={self.aggregator_type}, norm={self.normalize_output})"
        )


if __name__ == "__main__":
    num_nodes, in_dim, out_dim = 20, 16, 8
    x = torch.randn(num_nodes, in_dim)
    edges = torch.randint(0, num_nodes, (2, 50))

    for aggr in ("mean", "max", "sum"):
        layer = GraphSAGELayer(in_dim, out_dim, aggregator_type=aggr)
        out = layer(x, edges)
        print(f"GraphSAGE ({aggr}): {x.shape} -> {out.shape}")
        norms = out.norm(dim=-1)
        print(f"  Output norms (should be ~1): {norms[:3].tolist()}")
