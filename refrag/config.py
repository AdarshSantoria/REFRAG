"""
Configuration classes for REFRAG.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict

@dataclass
class ModelConfig:
    """Model configuration."""
    
    # Base model
    base_model_name: str = "t5-base"
    hidden_size: int = 768  # T5-base hidden size
    
    # Chunking
    max_chunk_size: int = 512
    chunk_size: int = 128
    stride: int = 64
    max_chunks: int = 8
    
    # Projection
    projection_dim: int = 256
    projection_hidden_dim: int = 512
    projection_dropout: float = 0.1
    
    # Graph compression
    graph_num_heads: int = 4
    graph_hidden_dim: int = 512
    graph_num_layers: int = 2
    graph_dropout: float = 0.1
    graph_temperature: float = 0.1
    graph_sparsity_threshold: float = 0.1
    use_edge_weights: bool = True
    
    # Chunk selection
    num_selection_levels: int = 3
    selection_ratios: List[float] = field(default_factory=lambda: [0.75, 0.5, 0.25])
    min_chunks_per_level: int = 2
    
    # Compression
    min_compression_rate: float = 0.1
    max_compression_rate: float = 0.9
    num_compression_rates: int = 8
    compression_temperature: float = 1.0
    compression_hidden_dim: int = 512
    compression_dropout: float = 0.1
    use_global_context: bool = True
    
    # Attention
    num_attention_heads: int = 8
    attention_dropout: float = 0.1
    attention_window_size: int = 4
    
    # Reconstruction
    reconstruction_hidden_dim: int = 512
    reconstruction_num_layers: int = 2
    reconstruction_dropout: float = 0.1
    reconstruction_alpha: float = 0.1
    
    # Training
    batch_size: int = 32
    learning_rate: float = 1e-5
    warmup_steps: int = 1000
    max_steps: int = 100000
    temperature: float = 0.1
    
    # Evaluation
    eval_batch_size: int = 64
    num_eval_samples: int = 1000
    
    # Reconstruction training
    reconstruction_lr: float = 2e-4
    reconstruction_steps: int = 50000
    
    # Continual learning
    continual_buffer_size: int = 10000
    continual_ewc_importance: float = 1000.0
    continual_replay_alpha: float = 0.5
    continual_steps: int = 25000
    
    # RAG
    generator_model_name: str = "facebook/bart-large"
    max_seq_length: int = 1024
    num_retrieved_docs: int = 5
    max_new_tokens: int = 128
    num_beams: int = 4
    
    # Evaluation datasets
    eval_dataset: str = "squad"
    eval_split: str = "validation"
    max_eval_samples: int = 1000
    benchmark_datasets: List[str] = field(default_factory=lambda: [
        "squad",
        "nq_open",
        "trivia_qa",
        "hotpot_qa",
        "msmarco"
    ])
    benchmark_splits: Dict[str, str] = field(default_factory=lambda: {
        "squad": "validation",
        "nq_open": "validation",
        "trivia_qa": "validation",
        "hotpot_qa": "validation",
        "msmarco": "dev"
    })
    benchmark_max_samples: Dict[str, int] = field(default_factory=lambda: {
        "squad": 1000,
        "nq_open": 1000,
        "trivia_qa": 1000,
        "hotpot_qa": 1000,
        "msmarco": 1000
    })
    benchmark_batch_size: int = 32
    benchmark_num_workers: int = 4

@dataclass
class ToyModelConfig(ModelConfig):
    """Model configuration for toy/testing scenarios."""
    
    def __post_init__(self):
        # Override parent class attributes with smaller and more stable values
        # Training parameters
        self.max_steps = 1000  # Reduced from 100000
        self.warmup_steps = 200  # Increased for more stable start
        self.batch_size = 4  # Reduced from 32
        self.eval_batch_size = 4  # Reduced from 64
        
        # Learning rates and optimization (ultra-conservative for stability)
        self.learning_rate = 1e-5  # Ultra-low learning rate
        self.reconstruction_lr = 1e-5  # Ultra-low learning rate
        self.temperature = 2.0  # Even higher temperature for stability
        self.compression_temperature = 2.0  # Even higher temperature for stability
        
        # Additional stability parameters
        self.gradient_clip_norm = 0.5  # Gradient clipping
        self.weight_decay = 0.001  # Weight decay for regularization
        
        # Model architecture
        self.max_chunks = 4  # Reduced from 8
        self.chunk_size = 64  # Reduced from 128
        self.stride = 32  # Reduced from 64
        self.reconstruction_steps = 500  # Reduced from 50000
        self.continual_steps = 500  # Reduced from 25000
        
        # Attention and compression
        self.num_attention_heads = 4  # Reduced from 8
        self.graph_num_heads = 2  # Reduced from 4
        self.graph_num_layers = 1  # Reduced from 2
        self.reconstruction_num_layers = 1  # Reduced from 2
        
        # Dropout and regularization
        self.attention_dropout = 0.05  # Reduced from 0.1
        self.projection_dropout = 0.05  # Reduced from 0.1
        self.graph_dropout = 0.05  # Reduced from 0.1
        self.compression_dropout = 0.05  # Reduced from 0.1
        self.reconstruction_dropout = 0.05  # Reduced from 0.1
        
        # Selection and compression parameters
        self.num_selection_levels = 2  # Reduced from 3
        self.selection_ratios = [0.5, 0.25]  # Simplified from [0.75, 0.5, 0.25]
        self.num_compression_rates = 4  # Reduced from 8
        self.graph_sparsity_threshold = 0.2  # Increased from 0.1 for more connections
        self.min_compression_rate = 0.2  # Increased from 0.1
        self.max_compression_rate = 0.8  # Reduced from 0.9

@dataclass
class DataConfig:
    """Data configuration."""
    
    train_data_path: str = "data/train"
    eval_data_path: str = "data/eval"
    max_examples: Optional[int] = None
    cache_dir: str = ".cache"
    num_proc: int = 4