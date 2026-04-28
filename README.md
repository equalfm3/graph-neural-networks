# Graph Neural Networks

A from-scratch implementation of graph neural network architectures including Graph Convolutional Networks (GCN), Graph Attention Networks (GAT), and GraphSAGE. Supports node classification, link prediction, and graph-level tasks using the message passing framework. Includes training pipelines, standard benchmark datasets, and evaluation utilities.

## Theory & Background

### Why Graphs Need Their Own Neural Networks

Standard neural networks assume data lives on a regular grid — images are 2D grids of pixels, text is a 1D sequence of tokens. But many real-world datasets are naturally graphs: social networks, molecules, citation networks, road maps, knowledge bases. These structures have irregular topology — each node has a different number of neighbors, and there's no natural ordering of nodes.

You can't flatten a graph into a vector without destroying its structure. A social network with 1,000 users has $1000 \times 1000 = 10^6$ possible edges, but most are absent. The adjacency matrix is sparse, and the sparsity pattern *is* the data. Graph neural networks respect this structure by operating directly on the graph, updating each node's representation based on its neighbors.

### The Message Passing Framework

All modern GNNs follow the same pattern: **message passing**. At each layer, every node collects information from its neighbors, aggregates it, and updates its own representation. After $L$ layers, each node's representation captures information from its $L$-hop neighborhood.

For node $v$ at layer $l$, the update rule is:

```math
\mathbf{h}_v^{(l)} = \text{UPDATE}^{(l)}\left(\mathbf{h}_v^{(l-1)}, \text{AGGREGATE}^{(l)}\left(\left\{\mathbf{h}_u^{(l-1)} : u \in \mathcal{N}(v)\right\}\right)\right)
```

where $\mathbf{h}_v^{(l)} \in \mathbb{R}^d$ is the hidden representation of node $v$ at layer $l$, $\mathcal{N}(v)$ is the set of neighbors of $v$, AGGREGATE is a permutation-invariant function (sum, mean, max), and UPDATE combines the node's own representation with the aggregated neighbor information.

The initial representation $\mathbf{h}_v^{(0)} = \mathbf{x}_v$ is the node's input feature vector. The key design choices are how to aggregate and how to update — different choices give different GNN architectures.

### Message Passing Architecture

```mermaid
flowchart TD
    subgraph Input
        G["Graph G = (V, E)"]
        X["Node Features X ∈ ℝ^(N×F)"]
        A["Adjacency Matrix A"]
    end

    subgraph "Layer 1"
        MSG1["Message: m_uv = W·h_u"]
        AGG1["Aggregate: sum / mean / attention"]
        UPD1["Update: h_v = σ(agg + b)"]
    end

    subgraph "Layer 2"
        MSG2["Message: m_uv = W·h_u"]
        AGG2["Aggregate: sum / mean / attention"]
        UPD2["Update: h_v = σ(agg + b)"]
    end

    subgraph "Task Head"
        NC["Node Classification"]
        LP["Link Prediction"]
        GC["Graph Classification (pooling)"]
    end

    G --> MSG1
    X --> MSG1
    A --> AGG1
    MSG1 --> AGG1 --> UPD1
    UPD1 --> MSG2 --> AGG2 --> UPD2
    UPD2 --> NC
    UPD2 --> LP
    UPD2 --> GC

    style AGG1 fill:#e74c3c,color:#fff
    style AGG2 fill:#e74c3c,color:#fff
    style NC fill:#3498db,color:#fff
    style LP fill:#2ecc71,color:#fff
    style GC fill:#9b59b6,color:#fff
```

### Graph Convolutional Network (GCN)

GCN is the foundational GNN architecture. It uses a symmetric normalized aggregation that averages neighbor features, weighted by the inverse square root of node degrees. This normalization prevents nodes with many neighbors from dominating the representation.

The layer-wise propagation rule is:

```math
\mathbf{H}^{(l+1)} = \sigma\left(\tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2} \mathbf{H}^{(l)} \mathbf{W}^{(l)}\right)
```

where $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_N$ is the adjacency matrix with self-loops, $\tilde{\mathbf{D}}_{ii} = \sum_j \tilde{\mathbf{A}}_{ij}$ is the degree matrix, $\mathbf{W}^{(l)} \in \mathbb{R}^{d_l \times d_{l+1}}$ is the learnable weight matrix, and $\sigma$ is a nonlinearity (ReLU). The self-loop ensures each node includes its own features in the aggregation.

For a single node $v$, this simplifies to:

```math
\mathbf{h}_v^{(l+1)} = \sigma\left(\mathbf{W}^{(l)} \sum_{u \in \mathcal{N}(v) \cup \{v\}} \frac{\mathbf{h}_u^{(l)}}{\sqrt{|\mathcal{N}(v)| \cdot |\mathcal{N}(u)|}}\right)
```

The normalization factor $1/\sqrt{|\mathcal{N}(v)| \cdot |\mathcal{N}(u)|}$ is the key — it accounts for both the receiving node's degree and the sending node's degree, preventing high-degree nodes from overwhelming the aggregation.

### Graph Attention Network (GAT)

GAT replaces the fixed normalization of GCN with learned attention weights. Instead of treating all neighbors equally (up to degree normalization), GAT learns which neighbors are more important for each node.

The attention coefficient between nodes $v$ and $u$ is:

```math
e_{vu} = \text{LeakyReLU}\left(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_v \| \mathbf{W}\mathbf{h}_u]\right)
```

where $\mathbf{W} \in \mathbb{R}^{d' \times d}$ is a shared linear transformation, $\mathbf{a} \in \mathbb{R}^{2d'}$ is the attention vector, and $\|$ denotes concatenation. The coefficients are normalized across neighbors using softmax:

```math
\alpha_{vu} = \frac{\exp(e_{vu})}{\sum_{k \in \mathcal{N}(v)} \exp(e_{vk})}
```

The node update uses the attention-weighted sum:

```math
\mathbf{h}_v^{(l+1)} = \sigma\left(\sum_{u \in \mathcal{N}(v)} \alpha_{vu} \mathbf{W} \mathbf{h}_u^{(l)}\right)
```

**Multi-head attention** runs $K$ independent attention mechanisms and concatenates (or averages) the results:

```math
\mathbf{h}_v^{(l+1)} = \Big\|_{k=1}^{K} \sigma\left(\sum_{u \in \mathcal{N}(v)} \alpha_{vu}^{(k)} \mathbf{W}^{(k)} \mathbf{h}_u^{(l)}\right)
```

This stabilizes training and allows the model to attend to different aspects of the neighborhood simultaneously.

### GraphSAGE: Inductive Learning

GCN and GAT are transductive — they need the full graph at training time and can't generalize to unseen nodes. GraphSAGE (SAmple and aggreGatE) solves this by learning an aggregation function that can be applied to any node, even in graphs not seen during training.

GraphSAGE samples a fixed-size neighborhood for each node (rather than using all neighbors) and applies a learned aggregator:

```math
\mathbf{h}_{\mathcal{N}(v)}^{(l)} = \text{AGGREGATE}^{(l)}\left(\left\{\mathbf{h}_u^{(l-1)} : u \in \text{SAMPLE}(\mathcal{N}(v), S)\right\}\right)
```

```math
\mathbf{h}_v^{(l)} = \sigma\left(\mathbf{W}^{(l)} \cdot [\mathbf{h}_v^{(l-1)} \| \mathbf{h}_{\mathcal{N}(v)}^{(l)}]\right)
```

where $\text{SAMPLE}(\mathcal{N}(v), S)$ uniformly samples $S$ neighbors. The aggregator can be mean, LSTM (on a random permutation), or max-pooling. The concatenation of the node's own features with the aggregated neighbor features (followed by normalization $\mathbf{h}_v^{(l)} \leftarrow \mathbf{h}_v^{(l)} / \|\mathbf{h}_v^{(l)}\|$) is what makes GraphSAGE inductive.

### GNN Training Sequence

```mermaid
sequenceDiagram
    participant D as Dataset
    participant S as Sampler
    participant M as GNN Model
    participant L as Loss Function
    participant O as Optimizer

    D->>S: Full graph + features + labels
    S->>S: Sample mini-batch (nodes or subgraphs)
    S->>M: Subgraph with k-hop neighborhoods

    loop For each layer l = 1..L
        M->>M: Compute messages from neighbors
        M->>M: Aggregate (sum / attention / sample)
        M->>M: Update node representations
    end

    M->>L: Node embeddings → task head
    alt Node Classification
        L->>L: Cross-entropy on labeled nodes
    else Link Prediction
        L->>L: Binary CE on positive/negative edges
    else Graph Classification
        L->>L: Readout pooling → graph-level CE
    end

    L->>O: Backpropagate gradients
    O->>M: Update parameters
```

### Over-Smoothing and Depth

A critical limitation of GNNs is **over-smoothing**: as the number of layers increases, node representations converge to the same value, losing discriminative power. After $L$ layers, each node aggregates information from its $L$-hop neighborhood. In small-world graphs, a few layers already cover most of the graph, making all representations similar.

The over-smoothing rate can be measured by the Dirichlet energy:

```math
E(\mathbf{H}) = \frac{1}{|\mathcal{E}|} \sum_{(u,v) \in \mathcal{E}} \|\mathbf{h}_u - \mathbf{h}_v\|^2
```

As layers increase, $E(\mathbf{H}) \to 0$, meaning all connected nodes become indistinguishable. Mitigation strategies include residual connections ($\mathbf{h}_v^{(l+1)} = \mathbf{h}_v^{(l+1)} + \mathbf{h}_v^{(l)}$), dropout on edges (DropEdge), and normalization layers.

### GNN Layer Class Hierarchy

```mermaid
classDiagram
    class MessagePassingLayer {
        +forward(x, edge_index)
        +message(x_j, x_i)
        +aggregate(messages)
        +update(aggr_out, x)
    }

    class GCNLayer {
        +weight: Parameter
        +bias: Parameter
        +message(x_j, norm)
        +aggregate(messages) sum
    }

    class GATLayer {
        +weight: Parameter
        +attn_vec: Parameter
        +num_heads: int
        +message(x_j, x_i, alpha)
        +aggregate(messages) attention-weighted sum
    }

    class GraphSAGELayer {
        +weight: Parameter
        +aggregator_type: str
        +sample_size: int
        +message(x_j)
        +aggregate(messages) mean/max/lstm
    }

    class NodeClassifier {
        +layers: List~MessagePassingLayer~
        +classifier: Linear
        +forward(x, edge_index) logits
    }

    class LinkPredictor {
        +layers: List~MessagePassingLayer~
        +decoder: BilinearDecoder
        +forward(x, edge_index, edges) scores
    }

    MessagePassingLayer <|-- GCNLayer
    MessagePassingLayer <|-- GATLayer
    MessagePassingLayer <|-- GraphSAGELayer
    NodeClassifier *-- MessagePassingLayer
    LinkPredictor *-- MessagePassingLayer
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **GCN aggregation** | Symmetric normalized (Kipf & Welling) | Mean aggregation, spectral methods | Symmetric normalization is simple and effective; spectral methods (ChebNet) offer richer filters but are harder to scale |
| **GAT attention** | Additive attention (Veličković) | Dot-product attention (GATv2) | Original GAT has a static attention problem (ranking is query-independent); GATv2 fixes this with a reordered computation but adds cost |
| **GraphSAGE sampling** | Uniform neighbor sampling | Importance sampling, layer-wise sampling | Uniform is simple and unbiased; importance sampling reduces variance but requires degree information; layer-wise (FastGCN) is faster but higher variance |
| **Depth** | 2-3 layers with residual connections | Deep GNNs (GCNII, 64+ layers) | Shallow GNNs avoid over-smoothing; deep GNNs capture long-range dependencies but need careful initialization and identity mapping |
| **Mini-batching** | Neighbor sampling (GraphSAGE-style) | Cluster-GCN, GraphSAINT | Neighbor sampling is flexible but has exponential neighborhood expansion; cluster methods are more memory-efficient for large graphs |

### Key References

- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks" (2017) — [arXiv](https://arxiv.org/abs/1609.02907)
- Veličković et al., "Graph Attention Networks" (2018) — [arXiv](https://arxiv.org/abs/1710.10903)
- Hamilton et al., "Inductive Representation Learning on Large Graphs" (2017) — [arXiv](https://arxiv.org/abs/1706.02216)
- Gilmer et al., "Neural Message Passing for Quantum Chemistry" (2017) — [arXiv](https://arxiv.org/abs/1704.01212)
- Xu et al., "How Powerful are Graph Neural Networks?" (2019) — [arXiv](https://arxiv.org/abs/1810.00826)

## Real-World Applications

Graph neural networks unlock machine learning on data that doesn't fit into tables or grids — relationships, networks, and molecular structures. They find patterns in how things connect, enabling predictions about individual entities based on their context within a larger system.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Social networks** | Friend recommendation and content ranking by modeling user interactions as a graph, predicting which connections are most likely to form | Powers recommendation engines serving billions of users, increasing engagement by surfacing relevant connections and content |
| **Drug discovery** | Predicting molecular properties (toxicity, binding affinity, solubility) by representing molecules as graphs of atoms and bonds | Reduces drug candidate screening time from months to days, cutting early-stage discovery costs by up to 70% |
| **Financial fraud** | Detecting fraud rings by analyzing transaction graphs — identifying suspicious patterns of money flow between accounts | Catches coordinated fraud that rule-based systems miss, recovering millions in fraudulent transactions per quarter |
| **E-commerce** | Product recommendation using user-item interaction graphs, capturing collaborative filtering signals through graph convolutions | Improves recommendation relevance by 10-20% over matrix factorization, directly increasing conversion rates |
| **Traffic prediction** | Forecasting traffic flow on road networks by modeling intersections as nodes and roads as edges, with temporal GNN layers | Enables real-time routing that reduces average commute times by 10-15% in congested urban areas |

## Project Structure

```
graph-neural-networks/
├── src/
│   ├── __init__.py
│   ├── layers/
│   │   ├── __init__.py
│   │   ├── gcn_layer.py           # Graph Convolutional Network layer
│   │   ├── gat_layer.py           # Graph Attention Network layer (multi-head)
│   │   ├── sage_layer.py          # GraphSAGE layer with sampling
│   │   └── message_passing.py     # Base message passing interface
│   ├── models/
│   │   ├── __init__.py
│   │   ├── node_classifier.py     # Multi-layer GNN for node classification
│   │   ├── link_predictor.py      # GNN encoder + edge decoder for link prediction
│   │   └── graph_classifier.py    # GNN with readout pooling for graph classification
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── citation.py            # Cora, CiteSeer, PubMed citation graphs
│   │   ├── social.py              # Social network datasets
│   │   └── synthetic.py           # Stochastic block model and random graph generators
│   └── training/
│       ├── __init__.py
│       ├── trainer.py             # Training loop with early stopping and logging
│       ├── cli.py                 # Command-line interface for training
│       ├── sampler.py             # Neighbor sampling and mini-batch construction
│       └── metrics.py             # Accuracy, F1, AUC, and ranking metrics
├── notebooks/
│   └── walkthrough.ipynb          # End-to-end walkthrough notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Train GCN on Cora citation network (node classification)
python -m src.training.cli --model gcn --dataset cora --epochs 200 --lr 0.01

# Train GAT with multi-head attention
python -m src.training.cli --model gat --dataset citeseer --heads 8 --epochs 200

# Run link prediction with GraphSAGE
python -m src.training.cli --model sage --task link_prediction --dataset cora --sample-size 25

# Generate and classify synthetic graphs
python -m src.datasets.synthetic --type sbm --num-nodes 100 --num-graphs 500
```

## Implementation Details

### What makes this non-trivial

- **Sparse message passing**: The adjacency matrix is stored in COO (coordinate) format, and message passing uses scatter operations rather than dense matrix multiplication. This keeps memory usage proportional to the number of edges $|\mathcal{E}|$ rather than $|\mathcal{V}|^2$, enabling training on graphs with millions of nodes.
- **Neighbor sampling with fan-out control**: GraphSAGE sampling uses a fixed fan-out per layer (e.g., 25 neighbors at layer 1, 10 at layer 2) to bound the computational graph size. The implementation correctly handles the exponential neighborhood expansion problem by sampling independently at each layer and deduplicating nodes across the mini-batch.
- **Multi-head attention memory efficiency**: GAT with $K$ heads naively requires $K$ separate attention computations. The implementation reshapes the attention computation to process all heads in parallel using a single batched matrix multiplication, reducing memory overhead from $O(K \cdot |\mathcal{E}| \cdot d)$ to $O(|\mathcal{E}| \cdot K \cdot d/K)$.
- **Negative sampling for link prediction**: Link prediction requires negative edges (non-existent links) for training. The implementation uses degree-biased negative sampling that avoids accidentally sampling true edges and handles the class imbalance between positive and negative edges with proper loss weighting.
