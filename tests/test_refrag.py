"""
Tests for REFRAG implementation.
"""

import torch
import pytest
from transformers import RobertaTokenizer

from refrag.config import ModelConfig, DataConfig
from refrag.models.encoder import ChunkEncoder
from refrag.models.projection import CompressionProjection
from refrag.models.reconstruction import ReconstructionModel
from refrag.models.compression_policy import SelectiveCompressionPolicy
from refrag.models.rag import REFRAG, RAGRetriever, RAGGenerator
from refrag.data.dataset import ToyDataset, ChunkDataset, create_dataloaders

@pytest.fixture
def model_config():
    return ModelConfig()

@pytest.fixture
def data_config():
    return DataConfig()

@pytest.fixture
def tokenizer():
    return RobertaTokenizer.from_pretrained("roberta-base")

@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def test_encoder(model_config, tokenizer, device):
    """Test chunk encoder."""
    encoder = ChunkEncoder(
        model_name=model_config.encoder_model_name,
        projection_dim=model_config.hidden_size,
        max_chunk_size=model_config.max_chunk_size
    ).to(device)
    
    # Create sample input
    text = "This is a test input."
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)
    
    # Get embeddings
    outputs = encoder(
        inputs["input_ids"],
        inputs["attention_mask"],
        return_pooled=True
    )
    
    assert outputs.shape == (1, model_config.hidden_size)
    assert not torch.isnan(outputs).any()

def test_compression_policy(model_config, device):
    """Test selective compression policy."""
    policy = SelectiveCompressionPolicy(
        input_dim=model_config.hidden_size,
        hidden_dim=model_config.compression_hidden_dim,
        num_compression_levels=model_config.num_compression_levels,
        importance_threshold=model_config.importance_threshold,
        min_compression_ratio=model_config.min_compression_ratio,
        dropout=model_config.compression_dropout
    ).to(device)
    
    # Create sample input
    batch_size = 4
    seq_len = 3
    inputs = torch.randn(batch_size, seq_len, model_config.hidden_size).to(device)
    
    # Get compression ratios
    ratios, outputs = policy(inputs)
    
    assert ratios.shape == (batch_size, seq_len)
    assert torch.all(ratios >= model_config.min_compression_ratio)
    assert torch.all(ratios <= 1.0)

def test_reconstruction(model_config, device):
    """Test reconstruction model."""
    reconstruction = ReconstructionModel(
        compressed_dim=model_config.projection_dim,
        original_dim=model_config.hidden_size,
        hidden_dim=model_config.projection_hidden_dim,
        num_layers=model_config.reconstruction_num_layers,
        dropout=model_config.reconstruction_dropout
    ).to(device)
    
    # Create sample input
    batch_size = 4
    inputs = torch.randn(batch_size, model_config.projection_dim).to(device)
    
    # Get reconstructed embeddings
    outputs = reconstruction(inputs)
    
    assert outputs.shape == (batch_size, model_config.hidden_size)
    assert not torch.isnan(outputs).any()

def test_rag_system(model_config, tokenizer, device):
    """Test complete RAG system."""
    # Create encoder and projection models first
    encoder = ChunkEncoder(
        model_name=model_config.encoder_model_name,
        projection_dim=model_config.hidden_size,
        max_chunk_size=model_config.max_chunk_size
    ).to(device)
    
    projection = CompressionProjection(
        input_dim=model_config.hidden_size,
        output_dim=model_config.projection_dim,
        hidden_dim=model_config.projection_hidden_dim,
        dropout=model_config.projection_dropout
    ).to(device)
    
    model = REFRAG(
        encoder=encoder,
        projection=projection,
        generator_model_name=model_config.generator_model_name,
        index_dimension=model_config.projection_dim,
        device=device
    )
    
    # Test document indexing
    documents = [
        "Paris is the capital of France.",
        "London is the capital of England.",
        "Berlin is the capital of Germany."
    ]
    doc_ids = [f"doc_{i}" for i in range(len(documents))]
    
    model.index_documents(documents, doc_ids)
    
    # Test question answering
    question = "What is the capital of France?"
    answer, retrieved_docs, scores = model.answer_question(
        query=question,
        k=2
    )
    
    assert isinstance(answer, str)
    assert len(retrieved_docs) == 2
    assert len(scores) == 2
    assert all(isinstance(score, float) for score in scores)

def test_dataset(model_config, tokenizer):
    """Test dataset creation and processing."""
    # Create toy dataset
    texts = ToyDataset.create_synthetic_data(num_samples=10)
    dataset = ChunkDataset(
        texts=texts,
        tokenizer=tokenizer,
        max_length=model_config.max_chunk_size
    )
    
    assert len(dataset) > 0
    
    # Test batch creation
    batch = dataset[0]
    assert "input_ids" in batch
    assert "attention_mask" in batch
    assert batch["input_ids"].shape[0] <= model_config.max_chunk_size

def test_end_to_end(model_config, data_config, tokenizer, device):
    """Test end-to-end pipeline."""
    from refrag.training.trainer import REFRAGTrainer
    
    # Create trainer
    trainer = REFRAGTrainer(
        model_config=model_config,
        data_config=data_config,
        output_dir="test_outputs",
        device=device
    )
    
    # Create small dataset
    texts = ToyDataset.create_synthetic_data(num_samples=4)
    dataset = ChunkDataset(texts=texts, tokenizer=tokenizer)
    train_loader, eval_loader = create_dataloaders(
        dataset=dataset,
        batch_size=2,
        eval_split=0.5,
        num_workers=0
    )
    
    # Run training for one step
    trainer.train(
        train_loader=train_loader,
        eval_loader=eval_loader
    )
    
    assert True  # If we got here without errors, test passed

if __name__ == "__main__":
    pytest.main([__file__])
