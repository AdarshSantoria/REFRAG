"""
Graph-based compression mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class GraphCompressor(nn.Module):
    """
    Compresses chunks using graph neural networks.
    """
    
    def __init__(
        self,
        hidden_size: int,  # 768
        compression_dim: int,  # 256
        num_heads: int,
        dropout: float = 0.1,
        temperature: float = 1.0,
        sparsity_threshold: float = 0.1
    ):
        """
        Initialize graph compressor.
        
        Args:
            hidden_size: Input hidden dimension
            compression_dim: Output compressed dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            temperature: Temperature for edge pruning
            sparsity_threshold: Threshold for edge pruning
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.compression_dim = compression_dim
        self.num_heads = num_heads
        self.temperature = temperature
        self.sparsity_threshold = sparsity_threshold
        
        # Node embedding network
        self.node_network = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, compression_dim)
        )
        
        # Edge attention
        self.query = nn.Linear(compression_dim, compression_dim)
        self.key = nn.Linear(compression_dim, compression_dim)
        self.value = nn.Linear(compression_dim, compression_dim)
        
        # Output projection
        self.output_projection = nn.Linear(compression_dim, compression_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        hidden_states: torch.Tensor,  # (batch_size, num_chunks, hidden_size)
        attention_mask: Optional[torch.Tensor] = None  # (batch_size, num_chunks)
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            hidden_states: Input chunk states
            attention_mask: Attention mask for chunks
            
        Returns:
            Dictionary containing:
                - compressed_embeddings: Compressed chunk embeddings
                - attention_weights: Edge attention weights
                - edge_mask: Binary edge mask after pruning
        """
        batch_size, num_chunks, _ = hidden_states.size()
        
        # Get node embeddings
        node_embeddings = self.node_network(hidden_states)  # (batch_size, num_chunks, compression_dim)
        
        # Compute attention scores
        query = self.query(node_embeddings)  # (batch_size, num_chunks, compression_dim)
        key = self.key(node_embeddings)  # (batch_size, num_chunks, compression_dim)
        value = self.value(node_embeddings)  # (batch_size, num_chunks, compression_dim)
        
        # Reshape for multi-head attention
        head_dim = self.compression_dim // self.num_heads
        query = query.view(batch_size, num_chunks, self.num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, num_chunks, self.num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, num_chunks, self.num_heads, head_dim).transpose(1, 2)
        
        # Compute attention scores
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / (head_dim ** 0.5)
        # attention_scores: (batch_size, num_heads, num_chunks, num_chunks)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, num_chunks)
            attention_scores = attention_scores.masked_fill(~mask, float("-inf"))
        
        # Apply temperature and sparsity threshold
        attention_weights = F.softmax(attention_scores / self.temperature, dim=-1)
        edge_mask = (attention_weights > self.sparsity_threshold).float()
        attention_weights = attention_weights * edge_mask
        attention_weights = attention_weights / (attention_weights.sum(dim=-1, keepdim=True) + 1e-6)
        
        # Apply attention
        attention_output = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_chunks, head_dim)
        
        # Reshape and project output
        attention_output = attention_output.transpose(1, 2).contiguous()  # (batch_size, num_chunks, num_heads, head_dim)
        attention_output = attention_output.view(batch_size, num_chunks, self.compression_dim)
        compressed_embeddings = self.output_projection(attention_output)  # (batch_size, num_chunks, compression_dim)
        
        # Apply dropout
        compressed_embeddings = self.dropout(compressed_embeddings)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            compressed_embeddings = compressed_embeddings * attention_mask.unsqueeze(-1)
        
        return {
            "compressed_embeddings": compressed_embeddings,  # (batch_size, num_chunks, compression_dim)
            "attention_weights": attention_weights,  # (batch_size, num_heads, num_chunks, num_chunks)
            "edge_mask": edge_mask  # (batch_size, num_heads, num_chunks, num_chunks)
        }