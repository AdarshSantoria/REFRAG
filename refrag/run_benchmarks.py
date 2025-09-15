"""
Script to run benchmark evaluation suite.
"""

import argparse
import torch
from pathlib import Path
import logging
from transformers import RobertaTokenizer
import wandb

from refrag.config import ModelConfig, DataConfig
from refrag.models.rag import REFRAG
from refrag.evaluation.benchmarks import BenchmarkConfig, run_benchmark_evaluation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Run REFRAG benchmark evaluation")
    
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model checkpoint"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="benchmark_results",
        help="Directory to save benchmark results"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on"
    )
    
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Whether to log results to W&B"
    )
    
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="List of datasets to evaluate on (default: all)"
    )
    
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Maximum samples per dataset (overrides config)"
    )
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load configurations
    model_config = ModelConfig()
    data_config = DataConfig()
    
    # Create benchmark config
    benchmark_config = BenchmarkConfig(
        datasets=args.datasets or model_config.benchmark_datasets,
        splits=model_config.benchmark_splits,
        max_samples={
            dataset: args.max_samples or model_config.benchmark_max_samples[dataset]
            for dataset in (args.datasets or model_config.benchmark_datasets)
        }
    )
    
    # Initialize W&B
    if args.use_wandb:
        wandb.init(
            project="refrag",
            group="benchmarks",
            config={
                "model_config": vars(model_config),
                "benchmark_config": vars(benchmark_config)
            }
        )
    
    # Load model checkpoint
    logger.info(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    # Initialize tokenizer
    tokenizer = RobertaTokenizer.from_pretrained(model_config.encoder_model_name)
    
    # Initialize model
    model = REFRAG(
        encoder=checkpoint["encoder"],
        projection=checkpoint["projection"],
        generator_model_name=model_config.generator_model_name,
        index_dimension=model_config.projection_dim,
        device=args.device
    )
    
    # Run benchmark evaluation
    logger.info("Starting benchmark evaluation")
    results = run_benchmark_evaluation(
        model=model,
        tokenizer=tokenizer,
        config=benchmark_config,
        output_dir=args.output_dir,
        device=args.device
    )
    
    # Log results to W&B
    if args.use_wandb:
        for dataset, metrics in results.items():
            wandb.log({
                f"benchmark/{dataset}/{k}": v
                for k, v in metrics.items()
            })
        wandb.finish()
    
    logger.info("Benchmark evaluation completed!")

if __name__ == "__main__":
    main()
