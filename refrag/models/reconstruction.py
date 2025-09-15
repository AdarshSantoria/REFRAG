"""
Reconstruction model for recovering original embeddings from compressed ones.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

class ReconstructionModel(nn.Module):
    """
    Model to reconstruct original embeddings from compressed ones.
    """
    
    def __init__(
        self,
        compressed_dim: int,
        original_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        """
        Initialize reconstruction model.
        
        Args:
            compressed_dim: Dimension of compressed embeddings
            original_dim: Dimension of original embeddings
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.compressed_dim = compressed_dim
        self.original_dim = original_dim
        
        # Create list of layer dimensions
        layer_dims = [compressed_dim] + [hidden_dim] * num_layers + [original_dim]
        
        # Build MLP layers
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.extend([
                nn.Linear(layer_dims[i], layer_dims[i + 1]),
                nn.LayerNorm(layer_dims[i + 1]),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
        
        # Remove activation and dropout after last layer
        layers = layers[:-2]
        
        self.network = nn.Sequential(*layers)
        
    def forward(
        self,
        compressed_embeds: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass to reconstruct original embeddings.
        
        Args:
            compressed_embeds: Compressed embeddings [..., compressed_dim]
            
        Returns:
            Reconstructed embeddings [..., original_dim]
        """
        # Get input shape
        *batch_dims, input_dim = compressed_embeds.shape
        assert input_dim == self.compressed_dim, f"Expected input dimension {self.compressed_dim}, got {input_dim}"
        
        # Reshape input to 2D for linear layers
        x_flat = compressed_embeds.reshape(-1, self.compressed_dim)
        
        # Apply reconstruction network
        x_flat = self.network(x_flat)
        
        # Reshape back to original dimensions
        x = x_flat.reshape(*batch_dims, self.original_dim)
        
        return x
    
    def compute_loss(
        self,
        original: torch.Tensor,
        compressed: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reconstruction loss.
        
        Args:
            original: Original embeddings [..., original_dim]
            compressed: Compressed embeddings [..., compressed_dim]
            
        Returns:
            Combined MSE and cosine similarity loss
            
        Raises:
            ValueError: If input tensors have invalid values or incompatible shapes
        """
        # Validate input tensors
        if torch.isnan(original).any() or torch.isnan(compressed).any():
            raise ValueError("Input tensors contain NaN values")
        if torch.isinf(original).any() or torch.isinf(compressed).any():
            raise ValueError("Input tensors contain Inf values")
            
        logger.debug(f"Original range: [{original.min().item():.3f}, {original.max().item():.3f}]")
        logger.debug(f"Compressed range: [{compressed.min().item():.3f}, {compressed.max().item():.3f}]")
        
        # Get input shapes
        *batch_dims_orig, orig_dim = original.shape
        *batch_dims_comp, comp_dim = compressed.shape
        
        assert orig_dim == self.original_dim, f"Expected original dimension {self.original_dim}, got {orig_dim}"
        assert comp_dim == self.compressed_dim, f"Expected compressed dimension {self.compressed_dim}, got {comp_dim}"
        assert batch_dims_orig == batch_dims_comp, f"Batch dimensions must match: {batch_dims_orig} != {batch_dims_comp}"
        
        # Reconstruct original embeddings
        reconstructed = self.forward(compressed)  # [..., original_dim]
        logger.debug(f"Reconstructed range: [{reconstructed.min().item():.3f}, {reconstructed.max().item():.3f}]")
        
        # Compute MSE loss with scaling
        reconstructed_flat = reconstructed.reshape(-1, self.original_dim)
        original_flat = original.reshape(-1, self.original_dim)
        
        # Scale inputs to prevent large loss values
        scale_factor = max(1.0, max(
            torch.abs(reconstructed_flat).max().item(),
            torch.abs(original_flat).max().item()
        ))
        reconstructed_scaled = reconstructed_flat / scale_factor
        original_scaled = original_flat / scale_factor
        
        mse_loss = F.mse_loss(reconstructed_scaled, original_scaled)
        logger.debug(f"MSE loss: {mse_loss.item():.6f}")
        
        # Compute cosine similarity loss with validation
        reconstructed_norm = F.normalize(reconstructed_flat, p=2, dim=-1)
        original_norm = F.normalize(original_flat, p=2, dim=-1)
        
        if torch.isnan(reconstructed_norm).any() or torch.isnan(original_norm).any():
            raise ValueError("Normalized tensors contain NaN values")
            
        cosine_sim = torch.sum(reconstructed_norm * original_norm, dim=-1)
        cosine_sim = torch.clamp(cosine_sim, min=-1.0, max=1.0)  # Ensure valid range
        cosine_loss = -torch.mean(cosine_sim)
        logger.debug(f"Cosine loss: {cosine_loss.item():.6f}")
        
        # Combine losses with scaled alpha
        alpha = 0.01  # Reduced weight for cosine similarity loss
        total_loss = mse_loss + alpha * cosine_loss
        
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            raise ValueError(
                f"Invalid total loss: {total_loss.item()} "
                f"(MSE: {mse_loss.item()}, Cosine: {cosine_loss.item()})"
            )
            
        return total_loss