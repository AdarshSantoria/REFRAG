"""
Selective compression policy implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Union
import logging

logger = logging.getLogger(__name__)

class ImportanceEstimator(nn.Module):
    """
    Estimates importance scores for chunks.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1
    ):
        """
        Initialize importance estimator.
        
        Args:
            input_dim: Input embedding dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute importance scores.
        
        Args:
            x: Input embeddings [..., input_dim]
            
        Returns:
            Importance scores [..., 1]
        """
        return self.network(x)

class CompressionSelector(nn.Module):
    """
    Selects compression rates using Gumbel-Softmax.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_rates: int,
        dropout: float = 0.1
    ):
        """
        Initialize compression selector.
        
        Args:
            input_dim: Input embedding dimension
            hidden_dim: Hidden layer dimension
            num_rates: Number of discrete compression rates
            dropout: Dropout probability
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_rates)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Select compression rates.
        
        Args:
            x: Input embeddings [..., input_dim]
            temperature: Temperature for rate selection
            
        Returns:
            Selected rates [..., num_rates]
        """
        # Normalize input embeddings
        x = F.normalize(x, p=2, dim=-1)
        
        # Get logits and apply layer norm for stability
        logits = self.network(x)
        logits = F.layer_norm(logits, logits.shape[-1:])
        
        # Scale logits to prevent extreme values
        logits = torch.clamp(logits, min=-10.0, max=10.0)
        
        # Apply temperature scaling
        scaled_logits = logits / temperature
        
        # Get probabilities with Gumbel-Softmax
        probs = F.gumbel_softmax(
            scaled_logits,
            tau=1.0,  # Fixed temperature after scaling
            hard=False,
            dim=-1
        )
        
        # Ensure valid probabilities
        probs = torch.clamp(probs, min=1e-7, max=1.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        
        return probs

class SelectiveCompressionPolicy(nn.Module):
    """
    Policy for selective compression of chunks.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_compression_levels: int,
        hidden_dim: int = 512,
        dropout: float = 0.1
    ):
        """
        Initialize selective compression policy.
        
        Args:
            input_dim: Input embedding dimension
            num_compression_levels: Number of compression rates
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        self.importance_estimator = ImportanceEstimator(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        self.compression_selector = CompressionSelector(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_rates=num_compression_levels,
            dropout=dropout
        )
        
        # Initialize compression rates
        self.compression_rates = torch.linspace(0.1, 0.9, num_compression_levels)
        
    def forward(
        self,
        x: torch.Tensor,
        temperature: float = 1.0,
        return_dict: bool = True
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute compression policy.
        
        Args:
            x: Input embeddings [..., input_dim]
            temperature: Temperature for rate selection
            return_dict: If True, return dictionary with all outputs. If False, return only selected rates.
            
        Returns:
            If return_dict is True:
                Dictionary containing:
                - importance_scores: Chunk importance scores
                - rate_probs: Compression rate probabilities
                - selected_rates: Selected compression rates
                - loss: Policy loss
            If return_dict is False:
                Selected compression rates tensor
        """
        # Compute importance scores
        importance_scores = self.importance_estimator(x)
        
        # Select compression rates
        rate_probs = self.compression_selector(x, temperature)
        
        # Get compression rates
        rates = self.compression_rates.to(x.device)
        selected_rates = torch.matmul(rate_probs, rates)
        
        if not return_dict:
            return selected_rates
        
        # Normalize importance scores for stability
        importance_scores = F.normalize(importance_scores, p=2, dim=0)
        importance_scores = torch.clamp(importance_scores, min=-1.0, max=1.0)
        importance_loss = -torch.mean(importance_scores)  # Maximize importance
        
        # Compute entropy loss with numerical stability
        rate_probs = F.softmax(rate_probs, dim=-1)  # Re-normalize probabilities
        log_probs = torch.log(torch.clamp(rate_probs, min=1e-7, max=1.0))
        entropy_loss = -torch.mean(
            torch.sum(rate_probs * log_probs, dim=-1)
        )  # Maximize entropy for exploration
        
        # Scale losses to similar magnitudes and clip for stability
        importance_loss = torch.clamp(importance_loss * 0.1, min=-1.0, max=1.0)
        entropy_loss = torch.clamp(entropy_loss * 0.01, min=-0.1, max=0.1)
        
        loss = importance_loss + entropy_loss
        
        # Validate loss components
        if torch.isnan(loss) or torch.isinf(loss):
            logger.error(f"Invalid loss values - Importance: {importance_loss.item()}, Entropy: {entropy_loss.item()}")
            raise ValueError("Invalid loss value detected")
        
        return {
            "importance_scores": importance_scores,
            "rate_probs": rate_probs,
            "selected_rates": selected_rates,
            "loss": loss
        }