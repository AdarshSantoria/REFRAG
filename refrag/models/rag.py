"""
REFRAG model implementation.
"""

import torch
import torch.nn as nn
import faiss
from transformers import AutoModelForSeq2SeqLM
from typing import Dict, List, Optional, Tuple

class RAGRetriever:
    """
    FAISS-based retriever for REFRAG.
    """
    
    def __init__(
        self,
        index_dimension: int,
        device: str = "cuda"
    ):
        """
        Initialize retriever.
        
        Args:
            index_dimension: Dimension of index vectors
            device: Device to use
        """
        self.device = device
        self.index = faiss.IndexFlatIP(index_dimension)  # Inner product similarity
        if device == "cuda":
            self.index = faiss.index_cpu_to_gpu(
                faiss.StandardGpuResources(),
                0,
                self.index
            )
        
    def add_documents(
        self,
        document_embeddings: torch.Tensor,
        document_ids: List[str]
    ):
        """
        Add documents to the index.
        
        Args:
            document_embeddings: Document embeddings [num_docs, index_dimension]
            document_ids: List of document IDs
        """
        self.document_ids = document_ids
        self.index.add(document_embeddings.cpu().numpy())
        
    def retrieve(
        self,
        query_embeddings: torch.Tensor,
        num_docs: int = 5
    ) -> Tuple[torch.Tensor, List[str]]:
        """
        Retrieve documents for queries.
        
        Args:
            query_embeddings: Query embeddings [batch_size, index_dimension]
            num_docs: Number of documents to retrieve
            
        Returns:
            Tuple of:
            - Document scores [batch_size, num_docs]
            - Retrieved document IDs
        """
        scores, indices = self.index.search(
            query_embeddings.cpu().numpy(),
            num_docs
        )
        retrieved_ids = [
            [self.document_ids[idx] for idx in query_indices]
            for query_indices in indices
        ]
        return torch.tensor(scores, device=query_embeddings.device), retrieved_ids

class RAGGenerator:
    """
    Generator component for REFRAG.
    """
    
    def __init__(
        self,
        model_name: str,
        device: str = "cuda"
    ):
        """
        Initialize generator.
        
        Args:
            model_name: Name of pre-trained model
            device: Device to use
        """
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.device = device
        
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_length: int = 128,
        num_beams: int = 4,
        temperature: float = 0.7
    ) -> torch.Tensor:
        """
        Generate text.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            
        Returns:
            Generated token IDs [batch_size, max_length]
        """
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            temperature=temperature,
            do_sample=True
        )

class REFRAG(nn.Module):
    """
    REFRAG model combining retrieval and generation.
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        projection: nn.Module,
        generator_model_name: str,
        index_dimension: int,
        device: str = "cuda"
    ):
        """
        Initialize REFRAG model.
        
        Args:
            encoder: Chunk encoder module
            projection: Compression projection module
            generator_model_name: Name of generator model
            index_dimension: Dimension of index vectors
            device: Device to use
        """
        super().__init__()
        
        self.encoder = encoder
        self.projection = projection
        self.retriever = RAGRetriever(index_dimension, device)
        self.generator = RAGGenerator(generator_model_name, device)
        self.device = device
        
    def encode_documents(
        self,
        document_ids: List[str],
        document_embeddings: torch.Tensor
    ):
        """
        Encode and index documents.
        
        Args:
            document_ids: List of document IDs
            document_embeddings: Document embeddings [num_docs, hidden_size]
        """
        # Project embeddings to index dimension
        projected_embeddings = self.projection(document_embeddings)
        
        # Add to retriever index
        self.retriever.add_documents(projected_embeddings, document_ids)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        max_length: int = 128,
        num_beams: int = 4,
        temperature: float = 0.7,
        return_dict: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through REFRAG model.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Optional target token IDs [batch_size, seq_len]
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            return_dict: Whether to return a dictionary of outputs
            
        Returns:
            Dictionary containing:
            - loss: Training loss (if labels provided)
            - generated_ids: Generated token IDs
            - retrieval_scores: Document retrieval scores
            - encoder_outputs: Encoder hidden states
        """
        # Get encoder outputs
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Project query embeddings
        query_embeddings = self.projection(encoder_outputs["last_hidden_state"])
        
        # Retrieve documents
        retrieval_scores, retrieved_docs = self.retriever.retrieve(
            query_embeddings=query_embeddings.mean(dim=1)  # Pool to single vector per query
        )
        
        # Generate output
        generated_ids = self.generator.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            temperature=temperature
        )
        
        outputs = {
            "generated_ids": generated_ids,
            "retrieval_scores": retrieval_scores,
            "encoder_outputs": encoder_outputs
        }
        
        # Compute loss if labels provided
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                generated_ids.view(-1, generated_ids.size(-1)),
                labels.view(-1)
            )
            outputs["loss"] = loss
        
        if not return_dict:
            return generated_ids
            
        return outputs