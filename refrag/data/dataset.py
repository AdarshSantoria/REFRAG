"""
Dataset implementations for REFRAG.
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import PreTrainedTokenizer
from typing import Dict, List, Tuple

class ToyDataset:
    """
    Helper class to create synthetic data for testing.
    """
    
    @staticmethod
    def create_synthetic_data(num_samples: int = 100) -> List[str]:
        """
        Create synthetic text data.
        
        Args:
            num_samples: Number of samples to create
            
        Returns:
            List of text strings
        """
        base_texts = [
            "This is a sample document for testing the REFRAG implementation.",
            "Another document with different content to test chunk processing.",
            "A third document to ensure we have enough data for testing.",
            "Document number four with some more test content."
        ]
        
        texts = []
        for i in range(num_samples):
            text = base_texts[i % len(base_texts)]
            # Repeat text to make it longer
            text = (text + " ") * 10
            texts.append(text)
        
        return texts

class ChunkDataset(Dataset):
    """
    Dataset that creates overlapping chunks from text documents.
    """
    
    def __init__(
        self,
        texts: List[str],
        tokenizer: PreTrainedTokenizer,
        config
    ):
        """
        Initialize dataset.
        
        Args:
            texts: List of text documents
            tokenizer: Tokenizer for text processing
            config: Model configuration
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.config = config
        self.document_chunks = self._create_document_chunks()
        
    def _create_document_chunks(self) -> List[Dict[str, torch.Tensor]]:
        """
        Create overlapping chunks from documents.
        
        Returns:
            List of dictionaries containing input_ids and attention_mask for each document
        """
        document_chunks = []
        
        for text in self.texts:
            # Tokenize full text
            tokens = self.tokenizer(
                text,
                max_length=self.config.max_chunk_size,
                truncation=True,
                padding="max_length",
                return_tensors="pt"
            )
            
            # Create overlapping chunks
            chunks = []
            chunk_masks = []
            
            for start in range(0, tokens["input_ids"].size(1), self.config.stride):
                end = min(start + self.config.chunk_size, tokens["input_ids"].size(1))
                
                # Extract chunk tokens and mask
                chunk_tokens = tokens["input_ids"][:, start:end].squeeze(0)
                chunk_mask = tokens["attention_mask"][:, start:end].squeeze(0)
                
                # Pad if needed
                if chunk_tokens.size(0) < self.config.chunk_size:
                    pad_size = self.config.chunk_size - chunk_tokens.size(0)
                    chunk_tokens = torch.nn.functional.pad(
                        chunk_tokens,
                        (0, pad_size),
                        value=self.tokenizer.pad_token_id
                    )
                    chunk_mask = torch.nn.functional.pad(
                        chunk_mask,
                        (0, pad_size),
                        value=0
                    )
                
                chunks.append(chunk_tokens)
                chunk_masks.append(chunk_mask)
                
                if len(chunks) >= self.config.max_chunks:
                    break
            
            # Pad to max_chunks if needed
            while len(chunks) < self.config.max_chunks:
                pad_chunk = torch.full(
                    (self.config.chunk_size,),
                    self.tokenizer.pad_token_id,
                    dtype=torch.long
                )
                pad_mask = torch.zeros(self.config.chunk_size, dtype=torch.long)
                chunks.append(pad_chunk)
                chunk_masks.append(pad_mask)
            
            # Stack chunks for the document
            document_chunks.append({
                "input_ids": torch.stack(chunks),
                "attention_mask": torch.stack(chunk_masks)
            })
        
        return document_chunks
    
    def __len__(self) -> int:
        """Get number of documents."""
        return len(self.document_chunks)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get document chunks by index."""
        return self.document_chunks[idx]

def create_dataloaders(
    dataset: Dataset,
    batch_size: int,
    eval_split: float = 0.1,
    num_workers: int = 4,
    min_eval_size: int = 2
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and evaluation data loaders.
    
    Args:
        dataset: Dataset to split
        batch_size: Batch size
        eval_split: Fraction of data to use for evaluation
        num_workers: Number of worker processes
        min_eval_size: Minimum number of samples in evaluation set
        
    Returns:
        Tuple of (train_loader, eval_loader)
        
    Raises:
        ValueError: If dataset is too small for the requested split
    """
    total_size = len(dataset)
    if total_size < min_eval_size * 2:  # Need at least double min_eval_size
        raise ValueError(
            f"Dataset too small ({total_size} samples) for evaluation. "
            f"Need at least {min_eval_size * 2} samples."
        )
    
    # Calculate split sizes ensuring minimum eval size
    eval_size = max(min_eval_size, int(total_size * eval_split))
    train_size = total_size - eval_size
    
    # Verify we still have enough training data
    if train_size < min_eval_size:
        raise ValueError(
            f"Not enough training data ({train_size} samples) after ensuring "
            f"minimum evaluation size. Reduce eval_split or min_eval_size."
        )
    
    # Split dataset
    train_dataset, eval_dataset = random_split(
        dataset,
        [train_size, eval_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, eval_loader