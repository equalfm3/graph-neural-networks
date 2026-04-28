"""Graph Attention Network (GAT) layer with multi-head attention.

Implements the attention mechanism from Veličković et al. (2018):
    α_ij = softmax_j(LeakyReLU(a^T [Wh_i || Wh_j]))
    h_i' = σ(Σ_j α_ij W h_j)

Multi-head attention runs K independent heads and concatenates or averages.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.layers.message_passing import MessagePassingLayer


class GATLayer(MessagePassingLayer):
    """Graph Attention Network layer with multi-head attention.

    Attributes:
        in_features: Input feature dimension.
        out_features: Output feature dimension per head.
        num_heads: Number of attention heads.
        concat: If True, concatenate heads; otherwise average.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        add_self_loops: bool = True,
        bias: bool = True,
    ) -> None:
        """Initialize GAT layer.

        Args:
            in_features: Size of input features per node.
            out_features: Size of output features per head.
            num_heads: Number of attention heads.
            concat: If True, output is num_heads * out_features; else out_features.
            dropout: Dropout rate on attention coefficients.
            negative_slope: LeakyReLU negative slope.
            add_self_loops: If True, add self-loops before attention.
            bias: If True, add learnable bias.
        """
        super().__init__(aggr="sum")
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.add_self_loops = add_self_loops

        self.weight = nn.Parameter(
            torch.empty(in_features, num_heads * out_features)
        )
        self.attn_src = nn.Parameter(torch.empty(1, num_heads, out_features))
        self.attn_dst = nn.Parameter(torch.empty(1, num_heads, out_features))

        total_out = num_heads * out_features if concat else out_features
        if bias:
            self.bias = nn.Parameter(torch.empty(total_out))
        else:
            self.register_parameter("bias", None)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize parameters using Glorot uniform."""
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: apply multi-head graph attention.

        Args:
            x: Node features [num_nodes, in_features].
            edge_index: Edge indices [2, num_edges].
            edge_weight: Unused for GAT (attention replaces fixed weights).

        Returns:
            Updated node features. Shape depends on concat:
                concat=True: [num_nodes, num_heads * out_features]
                concat=False: [num_nodes, out_features]
        """
        num_nodes = x.size(0)

        if self.add_self_loops:
            self_loops = torch.arange(num_nodes, device=x.device)
            self_loops = self_loops.unsqueeze(0).repeat(2, 1)
            edge_index = torch.cat([edge_index, self_loops], dim=1)

        x_proj = (x @ self.weight).view(-1, self.num_heads, self.out_features)

        alpha_src = (x_proj * self.attn_src).sum(dim=-1)
        alpha_dst = (x_proj * self.attn_dst).sum(dim=-1)

        source, target = edge_index[0], edge_index[1]
        alpha = alpha_src[source] + alpha_dst[target]
        alpha = F.leaky_relu(alpha, negative_slope=self.negative_slope)

        alpha = self._sparse_softmax(alpha, target, num_nodes)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        x_j = x_proj[source]
        messages = x_j * alpha.unsqueeze(-1)

        out = torch.zeros(
            num_nodes, self.num_heads, self.out_features, device=x.device
        )
        idx = target.unsqueeze(-1).unsqueeze(-1).expand_as(messages)
        out.scatter_add_(0, idx, messages)

        if self.concat:
            out = out.view(num_nodes, self.num_heads * self.out_features)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias
        return out

    @staticmethod
    def _sparse_softmax(
        values: torch.Tensor,
        index: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Compute softmax over sparse neighborhoods.

        Args:
            values: Attention logits [num_edges, num_heads].
            index: Target node indices [num_edges].
            num_nodes: Total number of nodes.

        Returns:
            Normalized attention weights [num_edges, num_heads].
        """
        idx = index.unsqueeze(-1).expand_as(values)

        max_vals = torch.zeros(num_nodes, values.size(-1), device=values.device)
        max_vals.scatter_reduce_(0, idx, values, reduce="amax", include_self=True)

        shifted = values - max_vals[index]
        exp_vals = shifted.exp()

        sum_exp = torch.zeros(num_nodes, values.size(-1), device=values.device)
        sum_exp.scatter_add_(0, idx, exp_vals)

        return exp_vals / sum_exp[index].clamp(min=1e-12)

    def __repr__(self) -> str:
        return (
            f"GATLayer({self.in_features}, {self.out_features}, "
            f"heads={self.num_heads}, concat={self.concat})"
        )


if __name__ == "__main__":
    num_nodes, in_dim, out_dim, heads = 20, 16, 8, 4
    x = torch.randn(num_nodes, in_dim)
    edges = torch.randint(0, num_nodes, (2, 50))

    layer = GATLayer(in_dim, out_dim, num_heads=heads, concat=True)
    out = layer(x, edges)
    print(f"GAT (concat): {x.shape} -> {out.shape}")

    layer_avg = GATLayer(in_dim, out_dim, num_heads=heads, concat=False)
    out_avg = layer_avg(x, edges)
    print(f"GAT (average): {x.shape} -> {out_avg.shape}")
