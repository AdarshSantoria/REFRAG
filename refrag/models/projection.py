"""
Compression projection module.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class CompressionProjection(nn.Module):
    """
    Projects embeddings to a lower dimension for compression.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1
    ):
        """
        Initialize projection.
        
        Args:
            input_dim: Input embedding dimension
            output_dim: Output embedding dimension
            hidden_dim: Optional hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim or input_dim
        
        # Build projection layers
        if hidden_dim is not None:
            self.layer1 = nn.Linear(input_dim, hidden_dim)
            self.layer2 = nn.Linear(hidden_dim, output_dim)
        else:
            self.layer1 = nn.Linear(input_dim, output_dim)
            self.layer2 = None
        
        # Normalization and dropout
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Project embeddings to lower dimension.
        
        Args:
            x: Input embeddings [..., input_dim]
            
        Returns:
            Projected embeddings [..., output_dim]
        """
        # Get input shape
        *batch_dims, input_dim = x.shape
        assert input_dim == self.input_dim, f"Expected input dimension {self.input_dim}, got {input_dim}"
        
        # Reshape input to 2D for linear layers
        x_flat = x.view(-1, self.input_dim)
        
        # First projection
        x_flat = self.layer1(x_flat)
        x_flat = F.gelu(x_flat)
        x_flat = self.dropout(x_flat)
        
        # Optional second projection
        if self.layer2 is not None:
            x_flat = self.layer2(x_flat)
            x_flat = F.gelu(x_flat)
            x_flat = self.dropout(x_flat)
        
        # Final normalization
        x_flat = self.layer_norm(x_flat)
        
        # Reshape back to original dimensions
        x = x_flat.view(*batch_dims, self.output_dim)
        
        return x
    
    def compute_loss(
        self,
        input_embeds: torch.Tensor,
        projected_embeds: torch.Tensor,
        temperature: float = 0.1
    ) -> torch.Tensor:
        """
        Compute contrastive loss between original and projected embeddings.
        
        Args:
            input_embeds: Original embeddings [..., input_dim]
            projected_embeds: Projected embeddings [..., output_dim]
            temperature: Temperature for similarity scaling
            
        Returns:
            Contrastive loss
        """
        # Project input embeddings to same dimension
        input_proj = self.forward(input_embeds)  # [..., output_dim]
        
        # Normalize embeddings
        input_proj = F.normalize(input_proj, p=2, dim=-1)
        projected_embeds = F.normalize(projected_embeds, p=2, dim=-1)
        
        # Get batch dimensions
        *batch_dims, _ = input_proj.shape
        batch_size = batch_dims[0]
        
        # Reshape to 2D for similarity computation
        input_proj = input_proj.view(batch_size, -1, self.output_dim)
        projected_embeds = projected_embeds.view(batch_size, -1, self.output_dim)
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(
            input_proj,
            projected_embeds.transpose(-2, -1)
        ) / temperature
        
        # Compute contrastive loss
        labels = torch.arange(
            sim_matrix.size(-2),
            device=sim_matrix.device
        )
        loss = F.cross_entropy(
            sim_matrix.reshape(-1, sim_matrix.size(-1)),
            labels.repeat(batch_size)
        )
        
        return loss