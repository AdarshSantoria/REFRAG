"""
Script to run REFRAG training and evaluation.
"""

import os
import sys
import torch
import torch.nn as nn
from transformers import T5Tokenizer
import logging
from pathlib import Path
import wandb
import signal
from contextlib import contextmanager

from refrag.config import ToyModelConfig, DataConfig
from refrag.models.encoder import ChunkEncoder
from refrag.data.dataset import ChunkDataset, create_dataloaders, ToyDataset
from refrag.training.trainer import REFRAGTrainer
from refrag.evaluation.benchmarks import run_benchmark_evaluation
from refrag.utils import (
    init_transformer,
    init_attention,
    init_optimizer,
    reset_parameters
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@contextmanager
def cleanup_context():
    """Context manager for proper cleanup on exit."""
    try:
        yield
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user. Cleaning up...")
    except Exception as e:
        logger.error(f"\nError occurred: {str(e)}")
        logger.error("Cleaning up...")
        raise
    finally:
        # Cleanup
        if wandb.run is not None:
            wandb.finish()
        # Release CUDA memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def setup_signal_handlers():
    """Setup signal handlers for graceful shutdown."""
    def signal_handler(signum, frame):
        logger.info("\nReceived shutdown signal. Cleaning up...")
        if wandb.run is not None:
            wandb.finish()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

def setup_logging(debug_mode: bool = False):
    """Setup logging configuration."""
    # Set root logger to INFO
    logging.basicConfig(
        level=logging.DEBUG if debug_mode else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Set REFRAG loggers
    refrag_level = logging.DEBUG if debug_mode else logging.INFO
    for logger_name in ["refrag", "refrag.models", "refrag.training", "refrag.evaluation"]:
        logging.getLogger(logger_name).setLevel(refrag_level)
    
    # Always keep wandb at INFO or higher
    logging.getLogger("wandb").setLevel(logging.INFO)

def main():
    # Parse debug mode from environment
    debug_mode = os.environ.get("REFRAG_DEBUG", "").lower() in ("1", "true", "yes")
    
    # Initialize configs with toy/testing settings
    model_config = ToyModelConfig()
    data_config = DataConfig()
    
    # Setup logging with debug mode
    setup_logging(debug_mode)
    if debug_mode:
        logger.info("Running in DEBUG mode")
    
    # Setup signal handlers
    setup_signal_handlers()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Initialize tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_config.base_model_name)
    
    # Create output directory
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize model with proper initialization
    logger.info("Initializing model...")
    try:
        # Create model
        model = ChunkEncoder(model_config)
        
        # Initialize transformer components
        logger.debug("Initializing transformer components...")
        model = init_transformer(model)
        
        # Initialize attention layers
        logger.debug("Initializing attention layers...")
        for module in model.modules():
            if isinstance(module, nn.MultiheadAttention):
                init_attention(module, model_config.projection_dim)
        
        # Reset any uninitialized parameters
        logger.debug("Resetting remaining parameters...")
        reset_parameters(model)
        
        # Move model to device
        model = model.to(device)
        logger.info(f"Model initialized successfully on {device}")
        
    except Exception as e:
        logger.error(f"Failed to initialize model: {str(e)}")
        raise RuntimeError("Model initialization failed") from e
    
    # Create trainer with optimized settings
    logger.info("Creating trainer...")
    trainer = REFRAGTrainer(
        model_config=model_config,
        data_config=data_config,
        output_dir=str(output_dir),
        device=device,
        use_wandb=True
    )
    
    # Initialize optimizer with proper scaling
    logger.debug("Initializing optimizer...")
    for optimizer in trainer.get_optimizers():
        init_optimizer(optimizer, scale_factor=0.1)  # Start with smaller learning rate
    
    # Initialize wandb
    wandb.init(
        project="refrag",
        config={
            **vars(model_config),
            **vars(data_config)
        }
    )
    
    # Create toy dataset for testing
    logger.info("Creating dataset...")
    # Create synthetic dataset with more samples
    from refrag.data.dataset import ToyDataset
    texts = ToyDataset.create_synthetic_data(num_samples=20)  # Increased from 4 to 20 samples
    
    dataset = ChunkDataset(
        texts=texts,
        tokenizer=tokenizer,
        config=model_config
    )
    
    # For small datasets, use a smaller eval split to ensure enough training data
    eval_split = min(0.2, 4 / len(dataset))  # Use at most 20%, but ensure at least 4 samples
    
    train_loader, eval_loader = create_dataloaders(
        dataset=dataset,
        batch_size=model_config.batch_size,
        eval_split=eval_split,
        num_workers=data_config.num_proc,
        min_eval_size=2  # Ensure at least 2 samples in eval set
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.train(
        train_loader=train_loader,
        eval_loader=eval_loader
    )
    
    # Run evaluation
    logger.info("Running evaluation...")
    results = run_benchmark_evaluation(
        model=model,
        tokenizer=tokenizer,
        output_dir=str(output_dir / "benchmarks")
    )
    
    # Log results
    logger.info("Evaluation results:")
    for dataset_name, metrics in results.items():
        logger.info(f"\n{dataset_name}:")
        for metric_name, value in metrics.items():
            logger.info(f"{metric_name}: {value:.4f}")
            wandb.log({f"{dataset_name}/{metric_name}": value})
    
    # Create analysis report
    logger.info("Creating analysis report...")
    from refrag.visualization import create_analysis_report
    
    # Get model outputs for analysis
    with torch.no_grad():
        batch = next(iter(eval_loader))
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
    
    create_analysis_report(
        model_outputs=outputs,
        save_dir=str(output_dir / "analysis")
    )
    
    logger.info("Done!")

if __name__ == "__main__":
    with cleanup_context():
        main()
