"""
REFRAG trainer implementation.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import wandb
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..models.encoder import ChunkEncoder
from ..models.projection import CompressionProjection
from ..models.reconstruction import ReconstructionModel
from ..models.compression_policy import SelectiveCompressionPolicy
from ..models.rag import REFRAG
from ..evaluation.metrics import evaluate_model

logger = logging.getLogger(__name__)

class REFRAGTrainer:
    """
    Unified trainer for REFRAG model.
    """
    
    def __init__(
        self,
        model_config,
        data_config,
        output_dir: str,
        device: str = "cuda",
        use_wandb: bool = False
    ):
        """
        Initialize trainer.
        
        Args:
            model_config: Model configuration
            data_config: Data configuration
            output_dir: Directory to save outputs
            device: Device to use for training
            use_wandb: Whether to use Weights & Biases logging
        """
        self.model_config = model_config
        self.data_config = data_config
        self.output_dir = Path(output_dir)
        self.device = device
        self.use_wandb = use_wandb
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initializing models...")
        self.initialize_models()
        
    def initialize_models(self):
        """Initialize all model components."""
        # Initialize encoder and projection
        self.encoder = ChunkEncoder(self.model_config).to(self.device)
        
        # Get projection module from encoder
        self.projection = self.encoder.projection
        
        # Initialize reconstruction model
        self.reconstruction_model = ReconstructionModel(
            compressed_dim=self.model_config.projection_dim,  # 256
            original_dim=self.encoder.hidden_size,  # 768
            hidden_dim=self.model_config.reconstruction_hidden_dim,
            num_layers=self.model_config.reconstruction_num_layers,
            dropout=self.model_config.reconstruction_dropout
        ).to(self.device)
        
        # Initialize compression policy
        self.compression_policy = SelectiveCompressionPolicy(
            input_dim=self.model_config.projection_dim,  # 256
            num_compression_levels=self.model_config.num_compression_rates,
            hidden_dim=self.model_config.projection_hidden_dim,
            dropout=self.model_config.projection_dropout
        ).to(self.device)
        
        # Initialize RAG model
        self.rag_model = REFRAG(
            encoder=self.encoder,
            projection=self.projection,
            generator_model_name=self.model_config.generator_model_name,
            index_dimension=self.model_config.projection_dim,  # 256
            device=self.device
        )
        
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        eval_loader: torch.utils.data.DataLoader
    ):
        """
        Run full training pipeline.
        
        Args:
            train_loader: Training data loader
            eval_loader: Evaluation data loader
            
        Raises:
            ValueError: If data loaders are empty or invalid
            RuntimeError: If training fails due to model or device errors
        """
        try:
            # Validate data loaders
            if len(train_loader) == 0:
                raise ValueError("Training data loader is empty")
            if len(eval_loader) == 0:
                raise ValueError("Evaluation data loader is empty")
                
            # Check batch sizes
            train_batch = next(iter(train_loader))
            if train_batch["input_ids"].size(0) == 0:
                raise ValueError("Training batch size is 0")
                
            eval_batch = next(iter(eval_loader))
            if eval_batch["input_ids"].size(0) == 0:
                raise ValueError("Evaluation batch size is 0")
            
            logger.info("Starting Phase 1: Encoder and Projection training...")
            try:
                self.train_phase_1(train_loader, eval_loader)
            except Exception as e:
                logger.error(f"Phase 1 training failed: {str(e)}")
                raise RuntimeError("Phase 1 training failed") from e
            
            logger.info("Starting Phase 2: Reconstruction and Continual Pre-training...")
            try:
                self.train_phase_2(train_loader, eval_loader)
            except Exception as e:
                logger.error(f"Phase 2 training failed: {str(e)}")
                raise RuntimeError("Phase 2 training failed") from e
            
            logger.info("Starting Phase 3: RAG Fine-tuning...")
            try:
                self.train_phase_3(train_loader, eval_loader)
            except Exception as e:
                logger.error(f"Phase 3 training failed: {str(e)}")
                raise RuntimeError("Phase 3 training failed") from e
                
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise
        
    def train_phase_1(
        self,
        train_loader: torch.utils.data.DataLoader,
        eval_loader: torch.utils.data.DataLoader
    ):
        """Train encoder and projection with compression policy."""
        logger.info(f"Starting Phase 1 training with {len(train_loader)} training batches")
        logger.info(f"Training on device: {self.device}")
        logger.info(f"Initial learning rate: {self.model_config.learning_rate}")
        
        optimizer = AdamW([
            {"params": self.encoder.parameters()},
            {"params": self.compression_policy.parameters()}
        ], lr=self.model_config.learning_rate)
        
        scheduler = self._create_scheduler(optimizer)
        
        best_loss = float("inf")
        step = 0
        
        logger.info("Training loop starting...")
        
        while step < self.model_config.max_steps:
            self.encoder.train()
            self.compression_policy.train()
            
            for batch_idx, batch in enumerate(train_loader):
                try:
                    if batch_idx == 0:
                        logger.info("Processing first batch...")
                        
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    logger.debug(f"Batch {batch_idx}: Input shape = {batch['input_ids'].shape}")
                    
                    # Get encoder outputs
                    outputs = self.encoder(**batch)
                    logger.debug(f"Encoder output shapes: {[(k, v.shape) for k, v in outputs.items() if isinstance(v, torch.Tensor)]}")
                    
                    # Get compression policy outputs
                    policy_outputs = self.compression_policy(
                        outputs["compressed_states"],  # (batch_size, num_selected, projection_dim)
                        temperature=self.model_config.compression_temperature
                    )
                    logger.debug(f"Policy output shapes: {[(k, v.shape) for k, v in policy_outputs.items() if isinstance(v, torch.Tensor)]}")
                
                    # Compute losses
                    compression_loss = policy_outputs["loss"]
                    logger.debug(f"Compression loss: {compression_loss.item():.4f}")
                    
                    reconstruction_loss = self.reconstruction_model.compute_loss(
                        original=outputs["original_states"],  # (batch_size, num_selected, hidden_size)
                        compressed=outputs["compressed_states"]  # (batch_size, num_selected, projection_dim)
                    )
                    logger.debug(f"Reconstruction loss: {reconstruction_loss.item():.4f}")
                    
                    # Validate individual loss components first
                    if torch.isnan(compression_loss) or torch.isinf(compression_loss):
                        logger.error(f"Invalid compression loss: {compression_loss.item()}")
                        raise ValueError("Compression loss is NaN or Inf")
                    
                    if torch.isnan(reconstruction_loss) or torch.isinf(reconstruction_loss):
                        logger.error(f"Invalid reconstruction loss: {reconstruction_loss.item()}")
                        raise ValueError("Reconstruction loss is NaN or Inf")
                    
                    # Clamp losses to prevent extreme values
                    compression_loss = torch.clamp(compression_loss, min=-5.0, max=5.0)
                    reconstruction_loss = torch.clamp(reconstruction_loss, min=-5.0, max=5.0)
                    
                    total_loss = compression_loss + reconstruction_loss
                    logger.debug(f"Total loss: {total_loss.item():.4f}")
                    
                    # Check for invalid total loss
                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        logger.error(f"Invalid total loss: {total_loss.item()}")
                        logger.error(f"Compression loss: {compression_loss.item()}")
                        logger.error(f"Reconstruction loss: {reconstruction_loss.item()}")
                        raise ValueError("Total loss is NaN or Inf")
                    
                    # Scale loss if too large
                    if abs(total_loss.item()) > 2.0:
                        scale_factor = 2.0 / abs(total_loss.item())
                        total_loss = total_loss * scale_factor
                        logger.debug(f"Scaled loss by factor: {scale_factor:.4f}")
                    
                    # Backward pass with gradient validation
                    optimizer.zero_grad()
                    total_loss.backward()
                    
                    # Check and fix gradients before clipping
                    def validate_and_fix_gradients(model, name):
                        for i, p in enumerate(model.parameters()):
                            if p.grad is not None:
                                # Check for NaN/Inf gradients
                                if torch.isnan(p.grad).any():
                                    logger.warning(f"NaN gradients detected in {name} parameter {i}, zeroing them")
                                    p.grad.data.zero_()
                                    continue
                                    
                                if torch.isinf(p.grad).any():
                                    logger.warning(f"Inf gradients detected in {name} parameter {i}, clamping them")
                                    p.grad.data = torch.clamp(p.grad.data, min=-1.0, max=1.0)
                                
                                # Check gradient magnitude
                                grad_norm = p.grad.norm()
                                if grad_norm > 5.0:
                                    logger.warning(f"Large gradient norm in {name} parameter {i}: {grad_norm.item():.3f}, scaling down")
                                    p.grad.data = p.grad.data * (5.0 / grad_norm)
                    
                    validate_and_fix_gradients(self.encoder, "encoder")
                    validate_and_fix_gradients(self.compression_policy, "compression_policy")
                    
                    # Clip gradients with monitoring
                    def clip_and_log_gradients(parameters, name, max_norm):
                        orig_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
                        if orig_norm > max_norm:
                            logger.warning(f"{name} gradients were clipped from {orig_norm:.3f} to {max_norm:.3f}")
                        return orig_norm
                    
                    # Use config-based gradient clipping
                    clip_norm = getattr(self.model_config, 'gradient_clip_norm', 0.5)
                    
                    encoder_grad_norm = clip_and_log_gradients(
                        [p for p in self.encoder.parameters() if p.requires_grad],
                        "Encoder",
                        max_norm=clip_norm
                    )
                    
                    policy_grad_norm = clip_and_log_gradients(
                        [p for p in self.compression_policy.parameters() if p.requires_grad],
                        "Policy",
                        max_norm=clip_norm
                    )
                    
                    # Log gradient norms
                    if self.use_wandb:
                        wandb.log({
                            "gradients/encoder_norm": encoder_grad_norm,
                            "gradients/policy_norm": policy_grad_norm
                        }, step=step)
                    
                    # Update with gradient validation
                    optimizer.step()
                    
                    # Validate and fix parameters after update
                    def validate_and_fix_parameters(model, name):
                        for i, p in enumerate(model.parameters()):
                            if torch.isnan(p.data).any():
                                logger.warning(f"NaN parameters detected in {name} parameter {i}, reinitializing")
                                # Reinitialize with small random values
                                nn.init.normal_(p.data, mean=0.0, std=0.01)
                                p.data = torch.clamp(p.data, min=-0.1, max=0.1)
                                
                            if torch.isinf(p.data).any():
                                logger.warning(f"Inf parameters detected in {name} parameter {i}, clamping")
                                p.data = torch.clamp(p.data, min=-1.0, max=1.0)
                            
                            # Clamp all parameters to reasonable bounds
                            p.data = torch.clamp(p.data, min=-2.0, max=2.0)
                    
                    validate_and_fix_parameters(self.encoder, "encoder")
                    validate_and_fix_parameters(self.compression_policy, "compression_policy")
                    
                    scheduler.step()
                    
                    if batch_idx % 10 == 0:
                        logger.info(
                            f"Step {step}, Batch {batch_idx}, "
                            f"Loss: {total_loss.item():.4f} "
                            f"(Compression: {compression_loss.item():.4f}, "
                            f"Reconstruction: {reconstruction_loss.item():.4f})"
                        )
                        
                except Exception as e:
                    logger.error(f"Error in batch {batch_idx}: {str(e)}")
                    logger.error("Model state:")
                    logger.error(f"Encoder device: {next(self.encoder.parameters()).device}")
                    logger.error(f"Policy device: {next(self.compression_policy.parameters()).device}")
                    raise
                
                if self.use_wandb:
                    wandb.log({
                        "train/compression_loss": compression_loss.item(),
                        "train/reconstruction_loss": reconstruction_loss.item(),
                        "train/total_loss": total_loss.item(),
                        "train/learning_rate": scheduler.get_last_lr()[0]
                    }, step=step)
                
                if step % 100 == 0:
                    # Store model states
                    encoder_state = self.encoder.training
                    policy_state = self.compression_policy.training
                    
                    try:
                        # Clear gradients before evaluation
                        optimizer.zero_grad()
                        
                        # Ensure models are in eval mode
                        self.encoder.eval()
                        self.compression_policy.eval()
                        
                        # Run evaluation
                        eval_metrics = evaluate_model(
                            models=(self.encoder, self.compression_policy),
                            eval_loader=eval_loader,
                            device=self.device
                        )
                        
                        if eval_metrics["total_loss"] < best_loss:
                            best_loss = eval_metrics["total_loss"]
                            self._save_checkpoint("phase1")
                        
                        if self.use_wandb:
                            wandb.log(
                                {f"eval/{k}": v for k, v in eval_metrics.items()},
                                step=step
                            )
                            
                    except Exception as e:
                        logger.error(f"Evaluation failed: {str(e)}")
                        raise
                        
                    finally:
                        # Restore model states
                        self.encoder.train(encoder_state)
                        self.compression_policy.train(policy_state)
                        
                        # Clear any leftover gradients
                        optimizer.zero_grad()
                
                step += 1
                if step >= self.model_config.max_steps:
                    break
    
    def train_phase_2(
        self,
        train_loader: torch.utils.data.DataLoader,
        eval_loader: torch.utils.data.DataLoader
    ):
        """Train reconstruction model and perform continual pre-training."""
        # Reconstruction training
        reconstruction_optimizer = AdamW(
            self.reconstruction_model.parameters(),
            lr=self.model_config.reconstruction_lr
        )
        
        for step in range(self.model_config.reconstruction_steps):
            self.reconstruction_model.train()
            
            for batch in train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                with torch.no_grad():
                    outputs = self.encoder(**batch)
                
                loss = self.reconstruction_model.compute_loss(
                    original=outputs["original_states"],  # (batch_size, num_selected, hidden_size)
                    compressed=outputs["compressed_states"]  # (batch_size, num_selected, projection_dim)
                )
                
                reconstruction_optimizer.zero_grad()
                loss.backward()
                reconstruction_optimizer.step()
                
                if self.use_wandb:
                    wandb.log({
                        "train/reconstruction_loss": loss.item()
                    }, step=step)
    
    def train_phase_3(
        self,
        train_loader: torch.utils.data.DataLoader,
        eval_loader: torch.utils.data.DataLoader
    ):
        """Fine-tune the RAG model."""
        optimizer = AdamW(
            self.rag_model.parameters(),
            lr=self.model_config.learning_rate
        )
        
        for step in range(self.model_config.max_steps):
            self.rag_model.train()
            
            for batch in train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.rag_model(**batch)
                loss = outputs["loss"]
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                if self.use_wandb:
                    wandb.log({
                        "train/rag_loss": loss.item()
                    }, step=step)
    
    def _create_scheduler(
        self,
        optimizer: torch.optim.Optimizer
    ) -> LambdaLR:
        """Create learning rate scheduler with warmup."""
        def lr_lambda(step: int):
            if step < self.model_config.warmup_steps:
                return float(step) / float(max(1, self.model_config.warmup_steps))
            return 1.0
        
        return LambdaLR(optimizer, lr_lambda)
    
    def get_optimizers(self):
        """Get all optimizers used in training."""
        optimizers = []
        
        # Phase 1 optimizer
        phase1_optimizer = AdamW([
            {"params": self.encoder.parameters()},
            {"params": self.compression_policy.parameters()}
        ], lr=self.model_config.learning_rate)
        optimizers.append(phase1_optimizer)
        
        # Phase 2 optimizer
        phase2_optimizer = AdamW(
            self.reconstruction_model.parameters(),
            lr=self.model_config.reconstruction_lr
        )
        optimizers.append(phase2_optimizer)
        
        # Phase 3 optimizer
        phase3_optimizer = AdamW(
            self.rag_model.parameters(),
            lr=self.model_config.learning_rate
        )
        optimizers.append(phase3_optimizer)
        
        return optimizers
    
    def _save_checkpoint(self, phase: str):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / "checkpoints" / phase
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if phase == "phase1":
            torch.save(
                {
                    "encoder": self.encoder.state_dict(),
                    "compression_policy": self.compression_policy.state_dict()
                },
                checkpoint_dir / "model.pt"
            )
        elif phase == "phase2":
            torch.save(
                {
                    "reconstruction": self.reconstruction_model.state_dict()
                },
                checkpoint_dir / "model.pt"
            )
        elif phase == "phase3":
            torch.save(
                {
                    "rag": self.rag_model.state_dict()
                },
                checkpoint_dir / "model.pt"
            )