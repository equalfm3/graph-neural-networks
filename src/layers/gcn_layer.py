"""Graph Convolutional Network (GCN) layer.

Implements the GCN propagation rule from Kipf & Welling (2017):
    H^(l+1) = σ(D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l))

where Ã = A + I is the adjacency with self-loops and D̃ is its degree matrix.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from typing import Optional

from src.layers.message_passing import MessagePassingLayer


class GCNLayer(MessagePassingLayer):
    """Graph Convolutional Network layer with symmetric normalization.

    Attributes:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        weight: Learnable weight matrix.
        bias: Optional learnable bias vector.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        add_self_loops: bool = True,
    ) -> None:
        """Initialize GCN layer.

        Args:
            in_features: Size of input features per node.
            out_features: Size of output features per node.
            bias: If True, add a learnable bias.
            add_self_loops: If True, add self-loops to the adjacency.
        """
        super().__init__(aggr="sum")
        self.in_features = in_features
        self.out_features = out_features
        self.add_self_loops = add_self_loops

        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize parameters using Glorot uniform."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @staticmethod
    def _compute_norm(
        edge_index: torch.Tensor,
        num_nodes: int,
        add_self_loops: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute symmetric normalization coefficients.

        Args:
            edge_index: Edge indices [2, num_edges].
            num_nodes: Number of nodes.
            add_self_loops: Whether to add self-loops.

        Returns:
            Tuple of (updated edge_index, normalization weights).
        """
        if add_self_loops:
            self_loops = torch.arange(num_nodes, device=edge_index.device)
            self_loops = self_loops.unsqueeze(0).repeat(2, 1)
            edge_index = torch.cat([edge_index, self_loops], dim=1)

        source, target = edge_index[0], edge_index[1]
        deg = torch.zeros(num_nodes, device=edge_index.device)
        deg.scatter_add_(0, target, torch.ones_like(target, dtype=torch.float))

        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0

        norm = deg_inv_sqrt[source] * deg_inv_sqrt[target]
        return edge_index, norm

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: apply GCN convolution.

        Args:
            x: Node features [num_nodes, in_features].
            edge_index: Edge indices [2, num_edges].
            edge_weight: Unused, normalization is computed internally.

        Returns:
            Updated node features [num_nodes, out_features].
        """
        x = x @ self.weight

        edge_index, norm = self._compute_norm(
            edge_index, x.size(0), self.add_self_loops
        )

        out = self.propagate(x, edge_index, edge_weight=norm)

        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return (
            f"GCNLayer({self.in_features}, {self.out_features}, "
            f"self_loops={self.add_self_loops})"
        )


if __name__ == "__main__":
    num_nodes, in_dim, out_dim = 20, 16, 8
    x = torch.randn(num_nodes, in_dim)
    edges = torch.randint(0, num_nodes, (2, 50))

    layer = GCNLayer(in_dim, out_dim)
    out = layer(x, edges)
    print(f"GCN: {x.shape} -> {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in layer.parameters())}")
