"""
Evaluation metrics and utilities for RAG system.
"""

import torch
from typing import Dict, List, Tuple
from datasets import load_dataset
import numpy as np
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tqdm import tqdm

class RAGEvaluator:
    def __init__(self):
        """Initialize RAG evaluator with metrics."""
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        self.smooth = SmoothingFunction().method1
        
    def compute_retrieval_metrics(
        self,
        retrieved_docs: List[str],
        relevant_docs: List[str]
    ) -> Dict[str, float]:
        """
        Compute retrieval metrics.
        
        Args:
            retrieved_docs: List of retrieved document IDs
            relevant_docs: List of relevant document IDs
            
        Returns:
            Dictionary of metrics
        """
        # Convert to sets
        retrieved_set = set(retrieved_docs)
        relevant_set = set(relevant_docs)
        
        # Compute metrics
        precision = len(retrieved_set & relevant_set) / len(retrieved_set)
        recall = len(retrieved_set & relevant_set) / len(relevant_set)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def compute_generation_metrics(
        self,
        generated: str,
        reference: str
    ) -> Dict[str, float]:
        """
        Compute generation quality metrics.
        
        Args:
            generated: Generated text
            reference: Reference text
            
        Returns:
            Dictionary of metrics
        """
        # Compute ROUGE scores
        rouge_scores = self.rouge_scorer.score(reference, generated)
        
        # Compute BLEU score
        bleu_score = sentence_bleu(
            [reference.split()],
            generated.split(),
            smoothing_function=self.smooth
        )
        
        return {
            "rouge1": rouge_scores["rouge1"].fmeasure,
            "rouge2": rouge_scores["rouge2"].fmeasure,
            "rougeL": rouge_scores["rougeL"].fmeasure,
            "bleu": bleu_score
        }

def evaluate_rag_system(
    rag_system,
    eval_dataset: List[Dict],
    corpus: List[str],
    corpus_ids: List[str],
    batch_size: int = 32
) -> Dict[str, float]:
    """
    Evaluate complete RAG system.
    
    Args:
        rag_system: REFRAG system instance
        eval_dataset: Evaluation examples
        corpus: Document corpus
        corpus_ids: Document IDs
        batch_size: Batch size for processing
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Index corpus
    print("Indexing corpus...")
    rag_system.index_documents(
        documents=corpus,
        doc_ids=corpus_ids,
        batch_size=batch_size
    )
    
    evaluator = RAGEvaluator()
    all_metrics = []
    
    print("Evaluating system...")
    for example in tqdm(eval_dataset):
        query = example["question"]
        reference = example["answer"]
        relevant_docs = example["relevant_docs"]
        
        # Get system response
        answer, retrieved_docs, scores = rag_system.answer_question(
            query=query,
            k=5
        )
        
        # Compute metrics
        retrieval_metrics = evaluator.compute_retrieval_metrics(
            retrieved_docs=retrieved_docs,
            relevant_docs=relevant_docs
        )
        
        generation_metrics = evaluator.compute_generation_metrics(
            generated=answer,
            reference=reference
        )
        
        # Combine metrics
        metrics = {
            **retrieval_metrics,
            **generation_metrics,
            "retrieval_score": np.mean(scores)
        }
        
        all_metrics.append(metrics)
    
    # Compute average metrics
    avg_metrics = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        avg_metrics[key] = float(np.mean(values))
        avg_metrics[f"{key}_std"] = float(np.std(values))
    
    return avg_metrics

def load_evaluation_data(
    dataset_name: str = "squad",
    split: str = "validation",
    max_samples: int = None
) -> Tuple[List[Dict], List[str], List[str]]:
    """
    Load evaluation dataset and corpus.
    
    Args:
        dataset_name: Name of dataset to load
        split: Dataset split to use
        max_samples: Maximum number of samples
        
    Returns:
        Tuple of (evaluation examples, corpus, corpus_ids)
    """
    # Load dataset
    dataset = load_dataset(dataset_name, split=split)
    
    if max_samples:
        dataset = dataset.select(range(max_samples))
    
    # Extract evaluation examples
    eval_examples = []
    corpus = []
    corpus_ids = []
    
    for idx, example in enumerate(dataset):
        # Format depends on dataset
        if dataset_name == "squad":
            eval_examples.append({
                "question": example["question"],
                "answer": example["answers"]["text"][0],
                "relevant_docs": [example["context"]],
                "id": f"example_{idx}"
            })
            
            corpus.append(example["context"])
            corpus_ids.append(f"doc_{idx}")
    
    return eval_examples, corpus, corpus_ids

if __name__ == "__main__":
    # Example usage
    from refrag.models.rag import REFRAG
    from refrag.config import ModelConfig
    
    # Load models and create REFRAG system
    # rag_system = REFRAG(...)
    
    # Load evaluation data
    eval_examples, corpus, corpus_ids = load_evaluation_data(
        max_samples=100
    )
    
    # Evaluate system
    # metrics = evaluate_rag_system(
    #     rag_system=rag_system,
    #     eval_dataset=eval_examples,
    #     corpus=corpus,
    #     corpus_ids=corpus_ids
    # )
