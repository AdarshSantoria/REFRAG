# REFRAG Architecture

## Overview

REFRAG (Retrieval-Enhanced Framework with Reduced Attention Graph) is a sophisticated framework for efficient retrieval-augmented generation. It combines multiple compression techniques with hierarchical chunk selection and adaptive compression rates.

## Core Components

### 1. Base Encoder
- Uses T5 as the foundation model
- Processes input text into dense embeddings
- Handles initial tokenization and encoding

### 2. Hierarchical Chunk Selection
- Multi-level selection process
- Content-based importance scoring
- Progressive chunk filtering
- Maintains information hierarchy

Selection levels:
```
Level 1 (75% chunks) → Level 2 (50% chunks) → Level 3 (25% chunks)
```

### 3. Compression Mechanisms

#### Graph-based Compression
- Builds document chunk graph
- Edge pruning for sparsification
- Graph neural network layers
- Structure-aware compression

Graph features:
```python
{
    "adjacency_matrix": [batch_size, num_chunks, num_chunks],
    "node_features": [batch_size, num_chunks, hidden_size],
    "compressed_embeddings": [batch_size, num_chunks, projection_dim]
}
```

#### Adaptive Compression
- Dynamic rate prediction
- Content-aware compression
- Multiple compression levels
- Context-dependent adaptation

Compression rates:
```python
min_rate = 0.1  # Minimum compression
max_rate = 0.9  # Maximum compression
num_rates = 8   # Discrete levels
```

#### Projection-based Compression
- Linear projection layers
- Non-linear activations
- Residual connections
- Layer normalization

### 4. REFRAG Attention

Local self-attention with:
- Sliding window mechanism
- Sparse attention patterns
- Multi-head attention
- Position-aware processing

## Information Flow

1. Input Processing:
```
Text → Tokenization → Base Encoding → Chunk Creation
```

2. Selection & Compression:
```
Chunks → Hierarchical Selection → Multiple Compression → Combination
```

3. Attention & Output:
```
Compressed States → REFRAG Attention → Final Output
```

## Key Features

### Adaptive Processing
- Content-dependent compression
- Dynamic rate selection
- Structure preservation
- Information prioritization

### Efficiency Mechanisms
- Sparse attention patterns
- Graph-based compression
- Hierarchical processing
- Adaptive rates

### Quality Preservation
- Multiple compression methods
- Information hierarchy
- Context awareness
- Structure preservation

## Usage Examples

### Basic Usage
```python
from refrag.models import REFRAG

model = REFRAG(config)
outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask
)
```

### Compression Analysis
```python
from refrag.visualization import create_analysis_report

create_analysis_report(
    model_outputs=outputs,
    save_dir="analysis"
)
```

### Custom Compression
```python
# Configure compression
config.min_compression_rate = 0.2
config.max_compression_rate = 0.8
config.num_compression_rates = 6

# Use in model
model = REFRAG(config)
```

## Performance Considerations

### Memory Usage
- Adaptive compression reduces memory
- Sparse attention saves computation
- Graph structure maintains relationships
- Hierarchical processing optimizes resources

### Speed
- Parallel compression methods
- Efficient attention patterns
- Optimized graph operations
- Selective processing

### Quality
- Multiple compression perspectives
- Information preservation
- Structure-aware processing
- Context-dependent adaptation

## Implementation Details

### Configuration
```python
@dataclass
class ModelConfig:
    # Base settings
    base_model_name: str = "t5-base"
    hidden_size: int = 768
    
    # Compression
    projection_dim: int = 256
    num_compression_rates: int = 8
    
    # Selection
    num_selection_levels: int = 3
    selection_ratios: List[float] = [0.75, 0.5, 0.25]
    
    # Attention
    num_attention_heads: int = 8
    attention_window_size: int = 4
```

### Key Methods

#### Chunk Selection
```python
def select_chunks(self, scores, states, ratio):
    """Select top chunks based on importance scores."""
    k = int(num_chunks * ratio)
    _, indices = torch.topk(scores, k=k)
    return states[indices]
```

#### Adaptive Compression
```python
def predict_rates(self, content, context):
    """Predict compression rates based on content and context."""
    features = self.analyze(content, context)
    return self.rate_predictor(features)
```

#### Graph Processing
```python
def build_graph(self, chunks):
    """Build document graph from chunks."""
    similarities = self.compute_similarities(chunks)
    edges = self.prune_edges(similarities)
    return self.process_graph(chunks, edges)
```

## Visualization Tools

### Available Visualizations
1. Compression rate distribution
2. Document graph structure
3. Attention patterns
4. Hierarchical selection process
5. Compression analysis

### Example Usage
```python
from refrag.visualization import (
    plot_compression_rates,
    visualize_document_graph,
    plot_attention_patterns
)

# Create visualizations
plot_compression_rates(rates, "compression_rates.png")
visualize_document_graph(graph, "document_graph.png")
plot_attention_patterns(attention, "attention.png")
```

## References

1. Original REFRAG paper
2. T5 model architecture
3. Graph neural networks
4. Adaptive compression techniques
5. Hierarchical attention mechanisms
