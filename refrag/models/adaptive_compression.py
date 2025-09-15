"""
Adaptive compression rate mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class AdaptiveCompressor(nn.Module):
    """
    Adaptively compresses chunks based on content and global context.
    """
    
    def __init__(
        self,
        input_dim: int,  # hidden_size (768)
        output_dim: int,  # projection_dim (256)
        hidden_dim: int,
        num_compression_rates: int,
        dropout: float = 0.1,
        use_global_context: bool = True
    ):
        """
        Initialize adaptive compressor.
        
        Args:
            input_dim: Input embedding dimension (hidden_size)
            output_dim: Output compressed dimension (projection_dim)
            hidden_dim: Hidden layer dimension
            num_compression_rates: Number of discrete compression rates
            dropout: Dropout probability
            use_global_context: Whether to use global context for rate selection
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_compression_rates = num_compression_rates
        self.use_global_context = use_global_context
        
        # Rate predictor network
        rate_input_dim = input_dim * 2 if use_global_context else input_dim
        self.rate_predictor = nn.Sequential(
            nn.Linear(rate_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_compression_rates)
        )
        
        # Compression network
        self.compression_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(
        self,
        states: torch.Tensor,  # (batch_size, num_chunks, input_dim)
        global_context: Optional[torch.Tensor] = None,  # (batch_size, input_dim)
        attention_mask: Optional[torch.Tensor] = None,  # (batch_size, num_chunks)
        temperature: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            states: Input chunk states
            global_context: Global document context
            attention_mask: Attention mask for chunks
            temperature: Temperature for Gumbel-Softmax
            
        Returns:
            Dictionary containing:
                - compressed_states: Compressed chunk states
                - compression_rates: Selected compression rates
                - rate_logits: Raw rate prediction logits
        """
        batch_size, num_chunks, _ = states.size()
        
        # Prepare input for rate prediction
        if self.use_global_context and global_context is not None:
            # Expand global context
            global_context = global_context.unsqueeze(1).expand(-1, num_chunks, -1)
            # Concatenate with chunk states
            rate_input = torch.cat([states, global_context], dim=-1)
        else:
            rate_input = states
        
        # Predict compression rates
        rate_logits = self.rate_predictor(rate_input)  # (batch_size, num_chunks, num_rates)
        
        # Apply Gumbel-Softmax for differentiable rate selection
        rate_probs = F.gumbel_softmax(
            rate_logits,
            tau=temperature,
            hard=False,
            dim=-1
        )  # (batch_size, num_chunks, num_rates)
        
        # Compress chunks
        compressed_states = self.compression_network(states)  # (batch_size, num_chunks, output_dim)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            compressed_states = compressed_states * attention_mask.unsqueeze(-1)
            rate_probs = rate_probs * attention_mask.unsqueeze(-1)
        
        return {
            "compressed_states": compressed_states,  # (batch_size, num_chunks, output_dim)
            "compression_rates": rate_probs,  # (batch_size, num_chunks, num_rates)
            "rate_logits": rate_logits  # (batch_size, num_chunks, num_rates)
        }