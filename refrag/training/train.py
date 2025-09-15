"""
Training script for REFRAG model.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from transformers import RobertaTokenizer
from tqdm import tqdm
import wandb
from pathlib import Path

from refrag.models.encoder import ChunkEncoder
from refrag.models.projection import CompressionProjection
from refrag.data.dataset import ToyDataset, ChunkDataset, create_dataloaders
from refrag.evaluation.metrics import evaluate_model
from refrag.config import ModelConfig, DataConfig

def train(
    model_config: ModelConfig,
    data_config: DataConfig,
    output_dir: str = "outputs",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_wandb: bool = False
):
    """
    Train REFRAG model on toy dataset.
    
    Args:
        model_config: Model configuration
        data_config: Data configuration
        output_dir: Directory to save model checkpoints
        device: Device to train on
        use_wandb: Whether to log metrics to W&B
    """
    # Initialize wandb if requested
    if use_wandb:
        wandb.init(project="refrag", config=vars(model_config))
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create toy dataset
    print("Creating toy dataset...")
    texts = ToyDataset.create_synthetic_data(
        num_samples=data_config.num_eval_samples,
        output_dir=data_config.train_data_path
    )
    
    # Initialize tokenizer and model
    print("Initializing model...")
    tokenizer = RobertaTokenizer.from_pretrained(model_config.encoder_model_name)
    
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
    
    # Create dataset and dataloaders
    dataset = ChunkDataset(
        texts=texts,
        tokenizer=tokenizer,
        max_length=model_config.max_chunk_size
    )
    
    train_loader, eval_loader = create_dataloaders(
        dataset=dataset,
        batch_size=model_config.batch_size,
        eval_split=0.1,
        num_workers=data_config.num_proc
    )
    
    # Move models to device
    encoder = encoder.to(device)
    projection = projection.to(device)
    
    # Initialize optimizer and scheduler
    optimizer = AdamW([
        {"params": encoder.parameters()},
        {"params": projection.parameters()}
    ], lr=model_config.learning_rate)
    
    scheduler = LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=model_config.max_steps
    )
    
    # Training loop
    print("Starting training...")
    global_step = 0
    best_mrr = 0.0
    
    while global_step < model_config.max_steps:
        encoder.train()
        projection.train()
        
        for batch in tqdm(train_loader, desc=f"Step {global_step}"):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Get embeddings
            orig_embeds = encoder(
                batch["input_ids"],
                batch["attention_mask"],
                return_pooled=True
            )
            comp_embeds = projection(orig_embeds)
            
            # Compute loss
            loss = projection.compute_loss(
                orig_embeds,
                comp_embeds,
                temperature=model_config.temperature
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            global_step += 1
            
            # Log metrics
            if use_wandb:
                wandb.log({"train/loss": loss.item()}, step=global_step)
            
            # Evaluate periodically
            if global_step % 100 == 0:
                metrics = evaluate_model(
                    model=(encoder, projection),
                    eval_loader=eval_loader,
                    device=device
                )
                
                print(f"Step {global_step} metrics:", metrics)
                
                if use_wandb:
                    wandb.log(
                        {f"eval/{k}": v for k, v in metrics.items()},
                        step=global_step
                    )
                
                # Save best model
                if metrics["mrr"] > best_mrr:
                    best_mrr = metrics["mrr"]
                    torch.save({
                        "encoder_state_dict": encoder.state_dict(),
                        "projection_state_dict": projection.state_dict(),
                        "config": model_config,
                        "metrics": metrics
                    }, output_dir / "best_model.pt")
            
            if global_step >= model_config.max_steps:
                break
    
    print("Training completed!")
    
if __name__ == "__main__":
    # Train model with default configs
    model_config = ModelConfig()
    data_config = DataConfig()
    train(model_config, data_config)
