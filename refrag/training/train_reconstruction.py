"""
Training script for reconstruction phase.
"""

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import wandb
from pathlib import Path
import json
from typing import Tuple, Dict, Any

from refrag.models.encoder import ChunkEncoder
from refrag.models.projection import CompressionProjection
from refrag.models.reconstruction import ReconstructionModel
from refrag.data.dataset import ChunkDataset, create_dataloaders
from refrag.evaluation.metrics import CompressionMetrics
from refrag.config import ModelConfig, DataConfig

class ReconstructionTrainer:
    def __init__(
        self,
        encoder: ChunkEncoder,
        projection: CompressionProjection,
        reconstruction: ReconstructionModel,
        train_loader: torch.utils.data.DataLoader,
        eval_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        device: str = "cuda",
        output_dir: str = "outputs",
        use_wandb: bool = False
    ):
        """
        Initialize reconstruction trainer.
        
        Args:
            encoder: Chunk encoder model
            projection: Compression projection model
            reconstruction: Reconstruction model
            train_loader: Training data loader
            eval_loader: Evaluation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            output_dir: Directory to save checkpoints
            use_wandb: Whether to use W&B logging
        """
        self.encoder = encoder
        self.projection = projection
        self.reconstruction = reconstruction
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.use_wandb = use_wandb
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Best model tracking
        self.best_loss = float("inf")
        self.best_metrics = {}
        
    def save_checkpoint(
        self,
        metrics: Dict[str, float],
        step: int,
        is_best: bool = False
    ):
        """Save model checkpoint."""
        checkpoint = {
            "encoder_state_dict": self.encoder.state_dict(),
            "projection_state_dict": self.projection.state_dict(),
            "reconstruction_state_dict": self.reconstruction.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "step": step
        }
        
        # Save latest checkpoint
        torch.save(
            checkpoint,
            self.output_dir / "latest_reconstruction.pt"
        )
        
        # Save best checkpoint
        if is_best:
            torch.save(
                checkpoint,
                self.output_dir / "best_reconstruction.pt"
            )
            
            # Save best metrics
            with open(self.output_dir / "best_metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Execute single training step."""
        # Get original embeddings
        with torch.no_grad():
            original_embeds = self.encoder(
                batch["input_ids"],
                batch["attention_mask"],
                return_pooled=True
            )
            compressed_embeds = self.projection(original_embeds)
        
        # Reconstruct embeddings
        reconstructed_embeds = self.reconstruction(compressed_embeds)
        
        # Compute loss
        loss, loss_dict = self.reconstruction.compute_loss(
            original_embeds=original_embeds,
            reconstructed_embeds=reconstructed_embeds,
            compressed_embeds=compressed_embeds
        )
        
        return loss, loss_dict
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate models on validation set."""
        self.encoder.eval()
        self.projection.eval()
        self.reconstruction.eval()
        
        total_metrics = {}
        num_batches = 0
        
        for batch in self.eval_loader:
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Get embeddings
            original_embeds = self.encoder(
                batch["input_ids"],
                batch["attention_mask"],
                return_pooled=True
            )
            compressed_embeds = self.projection(original_embeds)
            reconstructed_embeds = self.reconstruction(compressed_embeds)
            
            # Compute metrics
            _, batch_metrics = self.reconstruction.compute_loss(
                original_embeds=original_embeds,
                reconstructed_embeds=reconstructed_embeds,
                compressed_embeds=compressed_embeds
            )
            
            # Compute semantic similarity
            batch_metrics["semantic_sim"] = CompressionMetrics.semantic_similarity(
                original_embeds,
                reconstructed_embeds
            )
            
            # Update running metrics
            for k, v in batch_metrics.items():
                total_metrics[k] = total_metrics.get(k, 0.0) + v
            
            num_batches += 1
        
        # Compute averages
        avg_metrics = {
            k: v / num_batches for k, v in total_metrics.items()
        }
        
        return avg_metrics
    
    def train(
        self,
        num_steps: int,
        eval_every: int = 100,
        save_every: int = 1000
    ):
        """
        Train reconstruction model.
        
        Args:
            num_steps: Number of training steps
            eval_every: Steps between evaluations
            save_every: Steps between checkpoints
        """
        global_step = 0
        train_iterator = iter(self.train_loader)
        
        with tqdm(total=num_steps, desc="Training") as pbar:
            while global_step < num_steps:
                self.encoder.eval()  # Freeze encoder
                self.projection.eval()  # Freeze projection
                self.reconstruction.train()
                
                # Get next batch
                try:
                    batch = next(train_iterator)
                except StopIteration:
                    train_iterator = iter(self.train_loader)
                    batch = next(train_iterator)
                
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Training step
                loss, loss_dict = self.train_step(batch)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                
                # Log metrics
                if self.use_wandb:
                    wandb.log(
                        {f"train/{k}": v for k, v in loss_dict.items()},
                        step=global_step
                    )
                
                # Update progress
                pbar.update(1)
                pbar.set_postfix(**{k: f"{v:.4f}" for k, v in loss_dict.items()})
                
                # Evaluate and save
                if global_step > 0 and global_step % eval_every == 0:
                    metrics = self.evaluate()
                    
                    # Log eval metrics
                    if self.use_wandb:
                        wandb.log(
                            {f"eval/{k}": v for k, v in metrics.items()},
                            step=global_step
                        )
                    
                    # Save if best
                    if metrics["total_loss"] < self.best_loss:
                        self.best_loss = metrics["total_loss"]
                        self.best_metrics = metrics
                        self.save_checkpoint(
                            metrics,
                            global_step,
                            is_best=True
                        )
                
                if global_step > 0 and global_step % save_every == 0:
                    self.save_checkpoint(loss_dict, global_step)
                
                global_step += 1

def train_reconstruction(
    model_config: ModelConfig,
    data_config: DataConfig,
    checkpoint_path: str,
    output_dir: str = "outputs/reconstruction",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_wandb: bool = False
):
    """
    Train reconstruction model from checkpoint.
    
    Args:
        model_config: Model configuration
        data_config: Data configuration
        checkpoint_path: Path to encoder/projection checkpoint
        output_dir: Output directory
        device: Device to train on
        use_wandb: Whether to use W&B
    """
    if use_wandb:
        wandb.init(
            project="refrag",
            group="reconstruction",
            config=vars(model_config)
        )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize models
    encoder = ChunkEncoder(
        model_name=model_config.encoder_model_name,
        projection_dim=model_config.hidden_size,
        max_chunk_size=model_config.max_chunk_size
    )
    
    projection = CompressionProjection(
        input_dim=model_config.hidden_size,
        output_dim=model_config.projection_dim,
        hidden_dim=model_config.projection_hidden_dim,
        dropout=model_config.projection_dropout
    )
    
    reconstruction = ReconstructionModel(
        compressed_dim=model_config.projection_dim,
        original_dim=model_config.hidden_size,
        hidden_dim=model_config.projection_hidden_dim,
        dropout=model_config.projection_dropout
    )
    
    # Load state dicts
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    projection.load_state_dict(checkpoint["projection_state_dict"])
    
    # Move to device
    encoder = encoder.to(device)
    projection = projection.to(device)
    reconstruction = reconstruction.to(device)
    
    # Create optimizer and scheduler
    optimizer = AdamW(
        reconstruction.parameters(),
        lr=model_config.learning_rate
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=model_config.max_steps,
        eta_min=1e-6
    )
    
    # Load datasets
    train_loader = checkpoint.get("train_loader")
    eval_loader = checkpoint.get("eval_loader")
    
    if train_loader is None or eval_loader is None:
        raise ValueError(
            "Checkpoint must contain dataloaders. Please retrain encoder/projection first."
        )
    
    # Create trainer
    trainer = ReconstructionTrainer(
        encoder=encoder,
        projection=projection,
        reconstruction=reconstruction,
        train_loader=train_loader,
        eval_loader=eval_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=output_dir,
        use_wandb=use_wandb
    )
    
    # Train model
    trainer.train(num_steps=model_config.max_steps)
    
    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    # Train reconstruction with default configs
    model_config = ModelConfig()
    data_config = DataConfig()
    train_reconstruction(
        model_config,
        data_config,
        checkpoint_path="outputs/best_model.pt"
    )
