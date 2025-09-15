"""
Tests for REFRAG compression components.
"""

import torch
import pytest
from transformers import T5EncoderModel

from refrag.config import ModelConfig
from refrag.models.graph_compression import GraphCompressor
from refrag.models.chunk_selection import HierarchicalChunkSelector
from refrag.models.adaptive_compression import AdaptiveCompressor, CompressionController

@pytest.fixture
def config():
    return ModelConfig()

@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"

@pytest.fixture
def sample_states(device):
    batch_size = 2
    seq_len = 8
    hidden_size = 768
    return torch.randn(batch_size, seq_len, hidden_size).to(device)

@pytest.fixture
def attention_mask(device):
    batch_size = 2
    seq_len = 8
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool).to(device)
    mask[:, -2:] = False  # Add some padding
    return mask

def test_graph_compressor(config, device, sample_states, attention_mask):
    """Test graph-based compression."""
    compressor = GraphCompressor(
        hidden_size=config.hidden_size,
        compression_dim=config.projection_dim,
        num_heads=config.graph_num_heads,
        dropout=config.graph_dropout,
        temperature=config.graph_temperature,
        sparsity_threshold=config.graph_sparsity_threshold
    ).to(device)
    
    outputs = compressor(sample_states, attention_mask)
    
    assert "compressed_embeddings" in outputs
    assert "adjacency_matrix" in outputs
    assert "node_features" in outputs
    
    compressed = outputs["compressed_embeddings"]
    assert compressed.shape == (2, 8, config.projection_dim)
    assert not torch.isnan(compressed).any()

def test_chunk_selector(config, device, sample_states, attention_mask):
    """Test hierarchical chunk selection."""
    selector = HierarchicalChunkSelector(config).to(device)
    
    outputs = selector(sample_states, attention_mask=attention_mask)
    
    assert "level_states" in outputs
    assert "level_scores" in outputs
    assert "level_masks" in outputs
    assert "selected_chunks" in outputs
    
    # Check progressive reduction
    for i, states in enumerate(outputs["level_states"]):
        expected_chunks = int(8 * config.selection_ratios[i])
        assert states.size(1) <= max(expected_chunks, config.min_chunks_per_level)

def test_adaptive_compression(config, device, sample_states, attention_mask):
    """Test adaptive compression rate mechanism."""
    compressor = AdaptiveCompressor(config).to(device)
    
    outputs = compressor(
        states=sample_states,
        attention_mask=attention_mask,
        temperature=config.compression_temperature
    )
    
    assert "compressed_states" in outputs
    assert "compression_rates" in outputs
    assert "rate_logits" in outputs
    
    rates = outputs["compression_rates"]
    assert torch.all(rates >= config.min_compression_rate)
    assert torch.all(rates <= config.max_compression_rate)
    
    compressed = outputs["compressed_states"]
    assert compressed.shape == sample_states.shape
    assert not torch.isnan(compressed).any()

def test_compression_controller(config, device, sample_states):
    """Test compression rate controller."""
    controller = CompressionController(
        hidden_size=config.hidden_size,
        min_rate=config.min_compression_rate,
        max_rate=config.max_compression_rate,
        num_rates=config.num_compression_rates,
        dropout=config.projection_dropout
    ).to(device)
    
    # Test content analysis
    content_features = controller.analyze_content(sample_states)
    assert content_features.shape == (2, 8, config.hidden_size // 2)
    
    # Test context analysis
    context_features = controller.analyze_context(sample_states)
    assert context_features.shape == (2, 8, config.hidden_size // 2)
    
    # Test rate prediction
    rate_logits, rates = controller.predict_rates(
        content_features,
        context_features,
        temperature=1.0
    )
    
    assert rate_logits.shape == (2, 8, config.num_compression_rates)
    assert rates.shape == (2, 8)
    assert torch.all(rates >= config.min_compression_rate)
    assert torch.all(rates <= config.max_compression_rate)

def test_end_to_end_compression(config, device, sample_states, attention_mask):
    """Test complete compression pipeline."""
    # Initialize all components
    graph_compressor = GraphCompressor(
        hidden_size=config.hidden_size,
        compression_dim=config.projection_dim,
        num_heads=config.graph_num_heads,
        dropout=config.graph_dropout,
        temperature=config.graph_temperature,
        sparsity_threshold=config.graph_sparsity_threshold
    ).to(device)
    
    chunk_selector = HierarchicalChunkSelector(config).to(device)
    adaptive_compressor = AdaptiveCompressor(config).to(device)
    
    # Apply chunk selection
    selection_outputs = chunk_selector(sample_states, attention_mask)
    selected_states = selection_outputs["selected_chunks"]
    
    # Apply compression methods
    graph_outputs = graph_compressor(selected_states, selection_outputs["final_mask"])
    adaptive_outputs = adaptive_compressor(
        states=selected_states,
        attention_mask=selection_outputs["final_mask"]
    )
    
    # Combine outputs
    compression_weights = torch.softmax(
        torch.tensor([0.4, 0.3, 0.3], device=device),
        dim=0
    )
    
    final_states = (
        compression_weights[0] * adaptive_outputs["compressed_states"] +
        compression_weights[1] * graph_outputs["compressed_embeddings"] +
        compression_weights[2] * selected_states  # Identity mapping as baseline
    )
    
    assert final_states.shape == selected_states.shape
    assert not torch.isnan(final_states).any()
    
    # Check compression effectiveness
    original_info = torch.norm(sample_states, dim=-1).mean()
    compressed_info = torch.norm(final_states, dim=-1).mean()
    compression_ratio = compressed_info / original_info
    
    assert 0.1 <= compression_ratio <= 1.0  # Should preserve some but not all information
