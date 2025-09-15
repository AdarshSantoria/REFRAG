"""
Main training script for REFRAG model.
"""

import torch
from transformers import RobertaTokenizer
import argparse
from pathlib import Path

from refrag.config import ModelConfig, DataConfig
from refrag.training.trainer import REFRAGTrainer
from refrag.data.dataset import ToyDataset, ChunkDataset, create_dataloaders
from refrag.evaluation.rag_eval import load_evaluation_data

def parse_args():
    parser = argparse.ArgumentParser(description="Train REFRAG model")
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to save outputs"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on"
    )
    
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Whether to use W&B logging"
    )
    
    parser.add_argument(
        "--resume_from",
        type=str,
        help="Path to checkpoint to resume from"
    )
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Create configurations
    model_config = ModelConfig()
    data_config = DataConfig()
    
    # Initialize tokenizer
    tokenizer = RobertaTokenizer.from_pretrained(model_config.encoder_model_name)
    
    # Create toy dataset for initial training
    print("Creating toy dataset...")
    texts = ToyDataset.create_synthetic_data(
        num_samples=model_config.num_eval_samples,
        output_dir=data_config.train_data_path
    )
    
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
    
    # Load evaluation data for RAG
    print("Loading evaluation data...")
    eval_examples, corpus, corpus_ids = load_evaluation_data(
        dataset_name=model_config.eval_dataset,
        split=model_config.eval_split,
        max_samples=model_config.max_eval_samples
    )
    
    corpus_dict = {
        "texts": corpus,
        "ids": corpus_ids
    }
    
    # Initialize trainer
    trainer = REFRAGTrainer(
        model_config=model_config,
        data_config=data_config,
        output_dir=args.output_dir,
        device=args.device,
        use_wandb=args.use_wandb
    )
    
    # Resume from checkpoint if specified
    if args.resume_from:
        print(f"Resuming from checkpoint: {args.resume_from}")
        checkpoint_path = Path(args.resume_from)
        if checkpoint_path.exists():
            phase = checkpoint_path.stem.split("_")[1]  # Extract phase from filename
            trainer.load_checkpoint(phase)
    
    # Start training
    trainer.train(
        train_loader=train_loader,
        eval_loader=eval_loader,
        eval_dataset=eval_examples,
        corpus=corpus_dict
    )

if __name__ == "__main__":
    main()
