"""
Benchmark datasets and evaluation suite for REFRAG.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
from datasets import load_dataset
import torch
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import logging
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

@dataclass
class BenchmarkConfig:
    """Configuration for benchmark evaluation."""
    
    # Dataset settings
    datasets: List[str] = None  # List of dataset names to evaluate
    splits: Dict[str, str] = None  # Dataset split mapping
    max_samples: Dict[str, int] = None  # Max samples per dataset
    
    # Evaluation settings
    batch_size: int = 32
    num_workers: int = 4
    
    def __post_init__(self):
        """Set default values if not provided."""
        if self.datasets is None:
            self.datasets = [
                "squad",
                "nq_open",
                "trivia_qa",
                "hotpot_qa",
                "msmarco"
            ]
        
        if self.splits is None:
            self.splits = {
                "squad": "validation",
                "nq_open": "validation",
                "trivia_qa": "validation",
                "hotpot_qa": "validation",
                "msmarco": "dev"
            }
        
        if self.max_samples is None:
            self.max_samples = {
                dataset: 1000 for dataset in self.datasets
            }

class BenchmarkDataset:
    """Wrapper for benchmark datasets."""
    
    def __init__(
        self,
        name: str,
        split: str,
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize benchmark dataset.
        
        Args:
            name: Dataset name
            split: Dataset split
            max_samples: Maximum number of samples to use
            cache_dir: Directory for caching datasets
        """
        self.name = name
        self.split = split
        self.max_samples = max_samples
        self.cache_dir = cache_dir
        
        # Load dataset
        self.dataset = self._load_dataset()
        
    def _load_dataset(self):
        """Load and preprocess dataset."""
        logger.info(f"Loading dataset {self.name}")
        
        if self.name == "squad":
            dataset = load_dataset("squad", split=self.split, cache_dir=self.cache_dir)
            
            def preprocess_squad(example):
                return {
                    "question": example["question"],
                    "answers": example["answers"]["text"],
                    "context": example["context"],
                    "id": example["id"]
                }
            
            dataset = dataset.map(preprocess_squad)
            
        elif self.name == "nq_open":
            dataset = load_dataset(
                "nq_open",
                split=self.split,
                cache_dir=self.cache_dir
            )
            
            def preprocess_nq(example):
                return {
                    "question": example["question"],
                    "answers": example["answer"],
                    "context": example.get("context", ""),
                    "id": str(example["id"])
                }
            
            dataset = dataset.map(preprocess_nq)
            
        elif self.name == "trivia_qa":
            dataset = load_dataset(
                "trivia_qa",
                "rc",
                split=self.split,
                cache_dir=self.cache_dir
            )
            
            def preprocess_triviaqa(example):
                return {
                    "question": example["question"],
                    "answers": example["answer"]["aliases"],
                    "context": " ".join(example["search_results"]["search_context"]),
                    "id": example["question_id"]
                }
            
            dataset = dataset.map(preprocess_triviaqa)
            
        elif self.name == "hotpot_qa":
            dataset = load_dataset(
                "hotpot_qa",
                "distractor",
                split=self.split,
                cache_dir=self.cache_dir
            )
            
            def preprocess_hotpot(example):
                return {
                    "question": example["question"],
                    "answers": [example["answer"]],
                    "context": " ".join([c[1] for c in example["context"]]),
                    "id": example["id"]
                }
            
            dataset = dataset.map(preprocess_hotpot)
            
        elif self.name == "msmarco":
            dataset = load_dataset(
                "ms_marco",
                "v2.1",
                split=self.split,
                cache_dir=self.cache_dir
            )
            
            def preprocess_msmarco(example):
                return {
                    "question": example["query"],
                    "answers": example["answers"],
                    "context": example.get("passages", {}).get("passage_text", [""]),
                    "id": str(example["query_id"])
                }
            
            dataset = dataset.map(preprocess_msmarco)
            
        else:
            raise ValueError(f"Unknown dataset: {self.name}")
        
        # Limit samples if specified
        if self.max_samples is not None:
            dataset = dataset.select(range(min(len(dataset), self.max_samples)))
        
        return dataset
    
    def get_corpus(self) -> Tuple[List[str], List[str]]:
        """
        Get document corpus for retrieval.
        
        Returns:
            Tuple of (documents, document_ids)
        """
        documents = []
        doc_ids = []
        
        for idx, example in enumerate(self.dataset):
            if isinstance(example["context"], str):
                documents.append(example["context"])
                doc_ids.append(f"doc_{idx}")
            elif isinstance(example["context"], list):
                documents.extend(example["context"])
                doc_ids.extend([f"doc_{idx}_{i}" for i in range(len(example["context"]))])
        
        return documents, doc_ids
    
    def get_evaluation_examples(self) -> List[Dict]:
        """
        Get evaluation examples.
        
        Returns:
            List of evaluation examples
        """
        examples = []
        
        for example in self.dataset:
            examples.append({
                "question": example["question"],
                "answers": example["answers"],
                "relevant_docs": [example["context"]] if isinstance(example["context"], str) else example["context"],
                "id": example["id"]
            })
        
        return examples

class BenchmarkEvaluator:
    """Evaluator for running benchmark suite."""
    
    def __init__(
        self,
        config: BenchmarkConfig,
        output_dir: str = "benchmark_results",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize benchmark evaluator.
        
        Args:
            config: Benchmark configuration
            output_dir: Directory to save results
            device: Device to run evaluation on
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = device
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize datasets
        self.datasets = {}
        for name in config.datasets:
            self.datasets[name] = BenchmarkDataset(
                name=name,
                split=config.splits[name],
                max_samples=config.max_samples[name]
            )
    
    def evaluate_model(
        self,
        model,
        tokenizer: AutoTokenizer
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model on all benchmark datasets.
        
        Args:
            model: REFRAG model instance
            tokenizer: Tokenizer for text processing
            
        Returns:
            Dictionary of results per dataset
        """
        all_results = {}
        
        for name, dataset in self.datasets.items():
            logger.info(f"Evaluating on {name}")
            
            # Get evaluation data
            examples = dataset.get_evaluation_examples()
            corpus, doc_ids = dataset.get_corpus()
            
            # Index corpus
            model.index_documents(
                documents=corpus,
                doc_ids=doc_ids,
                batch_size=self.config.batch_size
            )
            
            # Evaluate examples
            results = self._evaluate_examples(
                model=model,
                examples=examples,
                dataset_name=name
            )
            
            all_results[name] = results
            
            # Save intermediate results
            self._save_results(name, results)
        
        # Save combined results
        self._save_results("combined", all_results)
        
        return all_results
    
    def _evaluate_examples(
        self,
        model,
        examples: List[Dict],
        dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate model on a set of examples.
        
        Args:
            model: REFRAG model instance
            examples: List of evaluation examples
            dataset_name: Name of dataset
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            "exact_match": [],
            "f1": [],
            "precision": [],
            "recall": [],
            "retrieval_precision": [],
            "retrieval_recall": [],
            "retrieval_mrr": []
        }
        
        for example in tqdm(examples, desc=f"Evaluating {dataset_name}"):
            # Get model prediction
            answer, retrieved_docs, scores = model.answer_question(
                query=example["question"],
                k=5
            )
            
            # Compute answer metrics
            em, f1 = self._compute_answer_metrics(
                prediction=answer,
                references=example["answers"]
            )
            metrics["exact_match"].append(em)
            metrics["f1"].append(f1)
            
            # Compute retrieval metrics
            ret_metrics = self._compute_retrieval_metrics(
                retrieved_docs=retrieved_docs,
                relevant_docs=example["relevant_docs"],
                scores=scores
            )
            
            for k, v in ret_metrics.items():
                metrics[k].append(v)
        
        # Compute averages
        results = {}
        for k, v in metrics.items():
            results[k] = float(np.mean(v))
            results[f"{k}_std"] = float(np.std(v))
        
        return results
    
    def _compute_answer_metrics(
        self,
        prediction: str,
        references: List[str]
    ) -> Tuple[float, float]:
        """
        Compute answer evaluation metrics.
        
        Args:
            prediction: Model's answer
            references: Ground truth answers
            
        Returns:
            Tuple of (exact_match, f1_score)
        """
        # Normalize text
        prediction = prediction.lower().strip()
        references = [r.lower().strip() for r in references]
        
        # Exact match
        em = float(any(prediction == ref for ref in references))
        
        # F1 score
        f1_scores = []
        for ref in references:
            pred_tokens = set(prediction.split())
            ref_tokens = set(ref.split())
            
            if not pred_tokens and not ref_tokens:
                f1_scores.append(1.0)
            elif not pred_tokens or not ref_tokens:
                f1_scores.append(0.0)
            else:
                common = pred_tokens & ref_tokens
                precision = len(common) / len(pred_tokens)
                recall = len(common) / len(ref_tokens)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                f1_scores.append(f1)
        
        return em, max(f1_scores)
    
    def _compute_retrieval_metrics(
        self,
        retrieved_docs: List[str],
        relevant_docs: List[str],
        scores: List[float]
    ) -> Dict[str, float]:
        """
        Compute retrieval evaluation metrics.
        
        Args:
            retrieved_docs: Retrieved documents
            relevant_docs: Relevant documents
            scores: Retrieval scores
            
        Returns:
            Dictionary of metrics
        """
        # Convert to sets
        retrieved_set = set(retrieved_docs)
        relevant_set = set(relevant_docs)
        
        # Compute metrics
        precision = len(retrieved_set & relevant_set) / len(retrieved_set)
        recall = len(retrieved_set & relevant_set) / len(relevant_set)
        
        # Compute MRR
        mrr = 0.0
        for i, doc in enumerate(retrieved_docs):
            if doc in relevant_set:
                mrr = 1.0 / (i + 1)
                break
        
        return {
            "retrieval_precision": precision,
            "retrieval_recall": recall,
            "retrieval_mrr": mrr
        }
    
    def _save_results(self, name: str, results: Dict):
        """Save evaluation results to file."""
        output_file = self.output_dir / f"{name}_results.json"
        
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Saved results to {output_file}")

def run_benchmark_evaluation(
    model,
    tokenizer: AutoTokenizer,
    config: Optional[BenchmarkConfig] = None,
    output_dir: str = "benchmark_results",
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, Dict[str, float]]:
    """
    Run complete benchmark evaluation.
    
    Args:
        model: REFRAG model instance
        tokenizer: Tokenizer for text processing
        config: Optional benchmark configuration
        output_dir: Directory to save results
        device: Device to run evaluation on
        
    Returns:
        Dictionary of evaluation results
    """
    # Use default config if not provided
    if config is None:
        config = BenchmarkConfig()
    
    # Initialize evaluator
    evaluator = BenchmarkEvaluator(
        config=config,
        output_dir=output_dir,
        device=device
    )
    
    # Run evaluation
    results = evaluator.evaluate_model(model, tokenizer)
    
    return results
