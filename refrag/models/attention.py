"""
Custom attention mechanism for REFRAG.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention
from typing import Dict, Optional, Tuple, Union
import math
import logging

logger = logging.getLogger(__name__)

class REFRAGAttention(nn.Module):
    """
    Multi-head attention layer operating on compressed states.
    """
    
    def __init__(
        self,
        config,
        input_dim: int,  # projection_dim (256)
        output_dim: int  # projection_dim (256)
    ):
        """
        Initialize attention layer.
        
        Args:
            config: Model configuration
            input_dim: Input dimension (projection_dim)
            output_dim: Output dimension (projection_dim)
        """
        super().__init__()
        self.config = config
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_attention_heads = config.num_attention_heads
        self.attention_dropout = config.attention_dropout
        self.attention_window_size = config.attention_window_size
        
        # Initialize QKV projections with small weights
        def init_linear(layer, gain=1.0):
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
            return layer
        
        self.query = init_linear(nn.Linear(input_dim, input_dim), gain=1/math.sqrt(2))
        self.key = init_linear(nn.Linear(input_dim, input_dim), gain=1/math.sqrt(2))
        self.value = init_linear(nn.Linear(input_dim, input_dim))
        
        # Output projection with residual scaling
        self.output_projection = init_linear(nn.Linear(input_dim, output_dim), gain=0.1)
        
        # Dropout with seed for reproducibility
        self.attn_dropout = nn.Dropout(self.attention_dropout)
        
        # Initialize layer norms
        self.input_norm = nn.LayerNorm(input_dim)
        self.output_norm = nn.LayerNorm(output_dim)
        
        logger.debug(f"Initialized attention with input_dim={input_dim}, "
                    f"output_dim={output_dim}, num_heads={self.num_attention_heads}")
        
    def forward(
        self,
        hidden_states: torch.Tensor,  # (batch_size, seq_len, input_dim)
        attention_mask: Optional[torch.Tensor] = None,  # (batch_size, seq_len)
        return_dict: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with improved stability.
        
        Args:
            hidden_states: Input states
            attention_mask: Attention mask
            return_dict: Whether to return a dictionary
            
        Returns:
            Tuple of:
                - Output states (batch_size, seq_len, output_dim)
                - Dictionary with attention weights
                
        Raises:
            ValueError: If input tensors contain invalid values
        """
        # Validate input
        if torch.isnan(hidden_states).any():
            raise ValueError("NaN values in input hidden states")
        if torch.isinf(hidden_states).any():
            raise ValueError("Inf values in input hidden states")
            
        batch_size, seq_len, _ = hidden_states.size()
        logger.debug(f"Processing attention input shape: {hidden_states.shape}")
        
        # Normalize input states
        hidden_states = F.layer_norm(hidden_states, hidden_states.shape[-1:])
        
        # Compute query, key, value with validation
        def project_and_validate(proj, x, name):
            out = proj(x)
            if torch.isnan(out).any():
                raise ValueError(f"NaN values in {name} projection")
            return F.normalize(out, p=2, dim=-1)  # L2 normalize
            
        query = project_and_validate(self.query, hidden_states, "query")
        key = project_and_validate(self.key, hidden_states, "key")
        value = project_and_validate(self.value, hidden_states, "value")
        
        # Compute attention scores with scaled dot product
        scale = math.sqrt(self.input_dim)
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / scale
        
        # Clamp attention scores to prevent extreme values
        attention_scores = torch.clamp(attention_scores, min=-10.0, max=10.0)
        
        # Apply causal mask to prevent attending to future tokens
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device),
            diagonal=1
        )
        attention_scores.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))
        
        # Apply attention mask if provided
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).bool()  # (batch_size, 1, seq_len)
            attention_scores = attention_scores.masked_fill(~mask, float("-inf"))
        
        # Apply softmax with numerical stability
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.attn_dropout(attention_weights)
        
        # Validate attention weights
        if torch.isnan(attention_weights).any():
            raise ValueError("NaN values in attention weights")
        
        # Apply attention to values
        attention_output = torch.matmul(attention_weights, value)
        
        # Apply output projection with residual connection and layer norm
        output_states = self.output_projection(attention_output)
        output_states = F.layer_norm(output_states + hidden_states, output_states.shape[-1:])
        output_states = self.attn_dropout(output_states)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            output_states = output_states * attention_mask.unsqueeze(-1)
        
        # Final validation
        if torch.isnan(output_states).any():
            raise ValueError("NaN values in output states")
        if torch.isinf(output_states).any():
            raise ValueError("Inf values in output states")
            
        # Log attention statistics
        with torch.no_grad():
            logger.debug(f"Attention stats - "
                        f"scores: [{attention_scores.min():.3f}, {attention_scores.max():.3f}], "
                        f"weights: [{attention_weights.min():.3f}, {attention_weights.max():.3f}], "
                        f"output: [{output_states.min():.3f}, {output_states.max():.3f}]")
        
        if not return_dict:
            return output_states, attention_weights
        
        return output_states, {"attention_weights": attention_weights}