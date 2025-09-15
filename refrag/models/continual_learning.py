"""
Continual learning components for REFRAG pre-training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import copy

class EWC(nn.Module):
    """
    Elastic Weight Consolidation (EWC) for preventing catastrophic forgetting.
    """
    
    def __init__(
        self,
        model: nn.Module,
        importance_factor: float = 1000.0
    ):
        """
        Initialize EWC.
        
        Args:
            model: Model to protect from forgetting
            importance_factor: Weight of EWC penalty
        """
        super().__init__()
        self.model = model
        self.importance_factor = importance_factor
        
        # Store parameters after initial training
        self.params_dict = {
            name: param.data.clone()
            for name, param in model.named_parameters()
        }
        
        # Initialize Fisher information matrix
        self.fisher_dict = {
            name: torch.zeros_like(param)
            for name, param in model.named_parameters()
        }
        
    def compute_fisher_matrix(
        self,
        data_loader: torch.utils.data.DataLoader,
        num_samples: int = 1000
    ):
        """
        Compute Fisher Information Matrix.
        
        Args:
            data_loader: DataLoader for computing Fisher matrix
            num_samples: Number of samples to use
        """
        self.model.eval()
        samples_seen = 0
        
        for batch in data_loader:
            if samples_seen >= num_samples:
                break
                
            # Get model output
            output = self.model(**batch)
            loss = output.loss
            
            # Compute gradients
            loss.backward()
            
            # Accumulate Fisher information
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.fisher_dict[name] += param.grad.data ** 2
                    
            samples_seen += batch["input_ids"].size(0)
        
        # Normalize Fisher matrix
        for name in self.fisher_dict:
            self.fisher_dict[name] /= samples_seen
            
    def compute_ewc_loss(self) -> torch.Tensor:
        """
        Compute EWC penalty loss.
        
        Returns:
            EWC loss term
        """
        loss = 0
        for name, param in self.model.named_parameters():
            # Skip if parameter wasn't stored
            if name not in self.params_dict:
                continue
                
            # Compute quadratic penalty
            _loss = self.fisher_dict[name] * (param - self.params_dict[name]) ** 2
            loss += _loss.sum()
            
        return self.importance_factor * loss

class ReplayBuffer:
    """
    Experience replay buffer for continual learning.
    """
    
    def __init__(
        self,
        buffer_size: int = 10000,
        input_dim: int = 768
    ):
        """
        Initialize replay buffer.
        
        Args:
            buffer_size: Maximum number of examples to store
            input_dim: Dimension of input embeddings
        """
        self.buffer_size = buffer_size
        self.input_dim = input_dim
        
        # Initialize buffer
        self.buffer = {
            "embeddings": torch.zeros(buffer_size, input_dim),
            "compressed": torch.zeros(buffer_size, input_dim),
            "labels": torch.zeros(buffer_size, dtype=torch.long)
        }
        
        self.current_size = 0
        self.next_idx = 0
        
    def add(
        self,
        embeddings: torch.Tensor,
        compressed: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ):
        """
        Add examples to buffer.
        
        Args:
            embeddings: Original embeddings [batch_size, input_dim]
            compressed: Compressed embeddings [batch_size, input_dim]
            labels: Optional labels [batch_size]
        """
        batch_size = embeddings.size(0)
        
        # Handle wrap-around
        indices = torch.arange(
            self.next_idx,
            self.next_idx + batch_size
        ) % self.buffer_size
        
        # Store examples
        self.buffer["embeddings"][indices] = embeddings.detach().cpu()
        self.buffer["compressed"][indices] = compressed.detach().cpu()
        if labels is not None:
            self.buffer["labels"][indices] = labels.detach().cpu()
            
        self.next_idx = (self.next_idx + batch_size) % self.buffer_size
        self.current_size = min(
            self.current_size + batch_size,
            self.buffer_size
        )
        
    def sample(
        self,
        batch_size: int,
        device: str = "cuda"
    ) -> Dict[str, torch.Tensor]:
        """
        Sample batch from buffer.
        
        Args:
            batch_size: Number of examples to sample
            device: Device to put tensors on
            
        Returns:
            Dictionary of sampled tensors
        """
        if self.current_size < batch_size:
            batch_size = self.current_size
            
        # Sample indices
        indices = torch.randperm(self.current_size)[:batch_size]
        
        # Get samples
        samples = {
            k: v[indices].to(device)
            for k, v in self.buffer.items()
        }
        
        return samples

class ContinualPreTrainer:
    """
    Trainer for continual pre-training phase.
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        projection: nn.Module,
        reconstruction: nn.Module,
        buffer_size: int = 10000,
        ewc_importance: float = 1000.0,
        device: str = "cuda"
    ):
        """
        Initialize continual pre-trainer.
        
        Args:
            encoder: Encoder model
            projection: Projection model
            reconstruction: Reconstruction model
            buffer_size: Size of replay buffer
            ewc_importance: Importance factor for EWC
            device: Device to train on
        """
        self.encoder = encoder
        self.projection = projection
        self.reconstruction = reconstruction
        self.device = device
        
        # Initialize EWC for each model
        self.encoder_ewc = EWC(encoder, ewc_importance)
        self.projection_ewc = EWC(projection, ewc_importance)
        self.reconstruction_ewc = EWC(reconstruction, ewc_importance)
        
        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer(
            buffer_size=buffer_size,
            input_dim=encoder.hidden_size
        )
        
    def compute_total_loss(
        self,
        batch: Dict[str, torch.Tensor],
        replay_batch: Optional[Dict[str, torch.Tensor]] = None,
        alpha: float = 0.5
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total loss including EWC and replay.
        
        Args:
            batch: Current batch
            replay_batch: Optional batch from replay buffer
            alpha: Weight for replay loss
            
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Current batch loss
        original_embeds = self.encoder(
            batch["input_ids"],
            batch["attention_mask"],
            return_pooled=True
        )
        compressed_embeds = self.projection(original_embeds)
        reconstructed_embeds = self.reconstruction(compressed_embeds)
        
        current_loss, loss_dict = self.reconstruction.compute_loss(
            original_embeds=original_embeds,
            reconstructed_embeds=reconstructed_embeds,
            compressed_embeds=compressed_embeds
        )
        
        # Add examples to replay buffer
        self.replay_buffer.add(
            embeddings=original_embeds,
            compressed=compressed_embeds
        )
        
        # Compute EWC losses
        ewc_loss = (
            self.encoder_ewc.compute_ewc_loss() +
            self.projection_ewc.compute_ewc_loss() +
            self.reconstruction_ewc.compute_ewc_loss()
        )
        
        loss_dict["ewc_loss"] = ewc_loss.item()
        total_loss = current_loss + ewc_loss
        
        # Add replay loss if provided
        if replay_batch is not None:
            replay_reconstructed = self.reconstruction(
                replay_batch["compressed"]
            )
            
            replay_loss, replay_dict = self.reconstruction.compute_loss(
                original_embeds=replay_batch["embeddings"],
                reconstructed_embeds=replay_reconstructed
            )
            
            loss_dict["replay_loss"] = replay_loss.item()
            total_loss = total_loss + alpha * replay_loss
            
        loss_dict["total_loss"] = total_loss.item()
        
        return total_loss, loss_dict
        
    def update_fisher_matrices(
        self,
        data_loader: torch.utils.data.DataLoader,
        num_samples: int = 1000
    ):
        """
        Update Fisher Information Matrices for EWC.
        
        Args:
            data_loader: DataLoader for computing Fisher matrices
            num_samples: Number of samples to use
        """
        self.encoder_ewc.compute_fisher_matrix(data_loader, num_samples)
        self.projection_ewc.compute_fisher_matrix(data_loader, num_samples)
        self.reconstruction_ewc.compute_fisher_matrix(data_loader, num_samples)
