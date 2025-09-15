"""
Training script for continual pre-training phase.
"""

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import wandb
from pathlib import Path
import json
from typing import Dict, Optional

from refrag.models.encoder import ChunkEncoder
from refrag.models.projection import CompressionProjection
from refrag.models.reconstruction import ReconstructionModel
from refrag.models.continual_learning import ContinualPreTrainer
from refrag.data.dataset import ChunkDataset, create_dataloaders
from refrag.evaluation.metrics import evaluate_model
from refrag.config import ModelConfig, DataConfig

def train_continual(
    model_config: ModelConfig,
    data_config: DataConfig,
    reconstruction_checkpoint: str,
    new_data_loader: torch.utils.data.DataLoader,
    output_dir: str = "outputs/continual",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_wandb: bool = False
):
    """
    Continual pre-training on new data.
    
    Args:
        model_config: Model configuration
        data_config: Data configuration
        reconstruction_checkpoint: Path to reconstruction checkpoint
        new_data_loader: DataLoader for new data
        output_dir: Output directory
        device: Device to train on
        use_wandb: Whether to use W&B
    """
    if use_wandb:
        wandb.init(
            project="refrag",
            group="continual",
            config=vars(model_config)
        )
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load checkpoint
    checkpoint = torch.load(reconstruction_checkpoint, map_location=device)
    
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
        num_layers=model_config.reconstruction_num_layers,
        dropout=model_config.reconstruction_dropout
    )
    
    # Load state dicts
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    projection.load_state_dict(checkpoint["projection_state_dict"])
    reconstruction.load_state_dict(checkpoint["reconstruction_state_dict"])
    
    # Move to device
    encoder = encoder.to(device)
    projection = projection.to(device)
    reconstruction = reconstruction.to(device)
    
    # Initialize continual trainer
    trainer = ContinualPreTrainer(
        encoder=encoder,
        projection=projection,
        reconstruction=reconstruction,
        buffer_size=10000,  # Adjust based on memory constraints
        ewc_importance=model_config.reconstruction_alpha,
        device=device
    )
    
    # Create optimizer
    optimizer = AdamW([
        {"params": encoder.parameters()},
        {"params": projection.parameters()},
        {"params": reconstruction.parameters()}
    ], lr=model_config.reconstruction_lr)
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=model_config.reconstruction_steps,
        eta_min=1e-6
    )
    
    # Update Fisher matrices before training
    print("Computing Fisher matrices...")
    trainer.update_fisher_matrices(new_data_loader)
    
    # Training loop
    global_step = 0
    best_loss = float("inf")
    
    print("Starting continual pre-training...")
    with tqdm(total=model_config.reconstruction_steps) as pbar:
        while global_step < model_config.reconstruction_steps:
            for batch in new_data_loader:
                if global_step >= model_config.reconstruction_steps:
                    break
                    
                # Move batch to device
                batch = {k: v.to(device) for k, v in batch.items()}
                
                # Sample from replay buffer
                replay_batch = trainer.replay_buffer.sample(
                    batch_size=model_config.batch_size,
                    device=device
                )
                
                # Training step
                loss, loss_dict = trainer.compute_total_loss(
                    batch=batch,
                    replay_batch=replay_batch
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                # Log metrics
                if use_wandb:
                    wandb.log(
                        {f"train/{k}": v for k, v in loss_dict.items()},
                        step=global_step
                    )
                
                # Update progress
                pbar.update(1)
                pbar.set_postfix(**{k: f"{v:.4f}" for k, v in loss_dict.items()})
                
                # Save if best
                if loss_dict["total_loss"] < best_loss:
                    best_loss = loss_dict["total_loss"]
                    
                    # Save checkpoint
                    torch.save({
                        "encoder_state_dict": encoder.state_dict(),
                        "projection_state_dict": projection.state_dict(),
                        "reconstruction_state_dict": reconstruction.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "metrics": loss_dict,
                        "step": global_step
                    }, output_dir / "best_continual.pt")
                    
                    # Save metrics
                    with open(output_dir / "best_metrics.json", "w") as f:
                        json.dump(loss_dict, f, indent=2)
                
                global_step += 1
    
    print("Continual pre-training completed!")
    
    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    # Example usage
    model_config = ModelConfig()
    data_config = DataConfig()
    
    # Load new data and create dataloader
    # new_data_loader = create_new_data_loader()
    
    train_continual(
        model_config,
        data_config,
        reconstruction_checkpoint="outputs/reconstruction/best_reconstruction.pt",
        new_data_loader=None  # Replace with actual dataloader
    )
