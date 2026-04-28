"""Social network dataset generator.

Creates synthetic social network graphs with community structure,
degree distributions following a power law, and node features
derived from community membership and local topology.
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Optional

from src.datasets.synthetic import GraphData


def _power_law_degrees(
    num_nodes: int,
    avg_degree: float = 10.0,
    exponent: float = 2.5,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    """Sample degree sequence from a power-law distribution.

    Args:
        num_nodes: Number of nodes.
        avg_degree: Target average degree.
        exponent: Power-law exponent.
        rng: Random state for reproducibility.

    Returns:
        Array of integer degrees [num_nodes].
    """
    if rng is None:
        rng = np.random.RandomState()

    raw = rng.pareto(exponent - 1, num_nodes) + 1
    raw = raw / raw.mean() * avg_degree
    degrees = np.clip(raw, 1, num_nodes - 1).astype(int)

    if degrees.sum() % 2 != 0:
        degrees[0] += 1

    return degrees


def _configuration_model(
    degrees: np.ndarray,
    rng: Optional[np.random.RandomState] = None,
) -> tuple[list[int], list[int]]:
    """Generate edges using the configuration model.

    Args:
        degrees: Degree sequence [num_nodes].
        rng: Random state for reproducibility.

    Returns:
        Tuple of (source_list, target_list) for undirected edges.
    """
    if rng is None:
        rng = np.random.RandomState()

    stubs = []
    for node, deg in enumerate(degrees):
        stubs.extend([node] * deg)

    rng.shuffle(stubs)

    src_list, dst_list = [], []
    edge_set = set()

    for i in range(0, len(stubs) - 1, 2):
        u, v = stubs[i], stubs[i + 1]
        if u != v and (u, v) not in edge_set:
            edge_set.add((u, v))
            edge_set.add((v, u))
            src_list.extend([u, v])
            dst_list.extend([v, u])

    return src_list, dst_list


def generate_social_graph(
    num_nodes: int = 500,
    num_communities: int = 5,
    avg_degree: float = 10.0,
    feature_dim: int = 32,
    homophily: float = 0.7,
    seed: Optional[int] = None,
) -> GraphData:
    """Generate a synthetic social network graph.

    Creates a graph with power-law degree distribution and community
    structure. Node features encode community membership and local
    structural properties.

    Args:
        num_nodes: Number of nodes (users).
        num_communities: Number of communities.
        avg_degree: Average node degree.
        feature_dim: Dimension of node features.
        homophily: Fraction of edges within communities.
        seed: Random seed for reproducibility.

    Returns:
        GraphData with community labels.
    """
    rng = np.random.RandomState(seed)
    if seed is not None:
        torch.manual_seed(seed)

    labels = rng.randint(0, num_communities, num_nodes)

    degrees = _power_law_degrees(num_nodes, avg_degree, rng=rng)

    src_list, dst_list = [], []
    edge_set = set()

    intra_stubs: dict[int, list[int]] = {c: [] for c in range(num_communities)}
    inter_stubs: list[int] = []

    for node, deg in enumerate(degrees):
        c = labels[node]
        n_intra = int(deg * homophily)
        n_inter = deg - n_intra
        intra_stubs[c].extend([node] * n_intra)
        inter_stubs.extend([node] * n_inter)

    for c in range(num_communities):
        stubs = intra_stubs[c]
        rng.shuffle(stubs)
        for i in range(0, len(stubs) - 1, 2):
            u, v = stubs[i], stubs[i + 1]
            if u != v and (u, v) not in edge_set:
                edge_set.add((u, v))
                edge_set.add((v, u))
                src_list.extend([u, v])
                dst_list.extend([v, u])

    rng.shuffle(inter_stubs)
    for i in range(0, len(inter_stubs) - 1, 2):
        u, v = inter_stubs[i], inter_stubs[i + 1]
        if u != v and (u, v) not in edge_set:
            edge_set.add((u, v))
            edge_set.add((v, u))
            src_list.extend([u, v])
            dst_list.extend([v, u])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    community_embed = torch.randn(num_communities, feature_dim // 2)
    y = torch.tensor(labels, dtype=torch.long)
    comm_features = community_embed[y]

    struct_features = torch.randn(num_nodes, feature_dim - feature_dim // 2) * 0.3
    actual_deg = torch.zeros(num_nodes)
    if edge_index.size(1) > 0:
        actual_deg.scatter_add_(0, edge_index[0], torch.ones(edge_index.size(1)))
    struct_features[:, 0] = torch.log1p(actual_deg)

    x = torch.cat([comm_features, struct_features], dim=-1)

    return GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=num_nodes,
        num_edges=edge_index.size(1),
    )


def load_social_dataset(
    name: str = "small",
    seed: int = 42,
) -> GraphData:
    """Load a preset social network dataset.

    Args:
        name: Dataset size preset ('small', 'medium', 'large').
        seed: Random seed for reproducibility.

    Returns:
        GraphData with social network structure.

    Raises:
        ValueError: If name is not a valid preset.
    """
    presets = {
        "small": {"num_nodes": 200, "num_communities": 3, "avg_degree": 8},
        "medium": {"num_nodes": 1000, "num_communities": 5, "avg_degree": 12},
        "large": {"num_nodes": 5000, "num_communities": 10, "avg_degree": 15},
    }
    if name not in presets:
        raise ValueError(f"Unknown preset: {name}. Choose from {list(presets)}")

    config = presets[name]
    return generate_social_graph(seed=seed, **config)


if __name__ == "__main__":
    for preset in ("small", "medium"):
        g = load_social_dataset(preset)
        print(f"Social ({preset}): {g.num_nodes} nodes, {g.num_edges} edges")
        print(f"  Features: {g.x.shape}, Communities: {g.y.unique().size(0)}")
        deg = torch.zeros(g.num_nodes)
        deg.scatter_add_(0, g.edge_index[0], torch.ones(g.edge_index.size(1)))
        print(f"  Degree: min={deg.min():.0f}, max={deg.max():.0f}, "
              f"avg={deg.mean():.1f}")
