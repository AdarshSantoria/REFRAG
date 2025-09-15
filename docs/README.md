# REFRAG Documentation

## Table of Contents
1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Architecture](#architecture)
5. [Training Pipeline](#training-pipeline)
6. [Evaluation](#evaluation)
7. [Configuration](#configuration)
8. [Examples](#examples)
9. [Benchmarks](#benchmarks)

## Introduction

REFRAG (Retrieval-Enhanced Framework with Reduced Attention Graph) is an efficient retrieval-augmented generation framework that uses selective compression to reduce memory and computational requirements while maintaining performance.

### Key Features
- Learned selective compression policy
- Multi-phase training pipeline
- Continual pre-training support
- Comprehensive benchmark suite
- Efficient retrieval and generation

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/refrag.git
cd refrag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training a Model

```python
from refrag.config import ModelConfig, DataConfig
from refrag.training.trainer import REFRAGTrainer

# Initialize configurations
model_config = ModelConfig()
data_config = DataConfig()

# Create trainer
trainer = REFRAGTrainer(
    model_config=model_config,
    data_config=data_config,
    output_dir="outputs",
    use_wandb=True
)

# Start training
trainer.train(
    train_loader=train_loader,
    eval_loader=eval_loader
)
```

### Using a Trained Model

```python
from refrag.models.rag import REFRAG

# Load model
model = REFRAG.from_pretrained("path/to/checkpoint")

# Index documents
model.index_documents(documents, doc_ids)

# Answer questions
answer, retrieved_docs, scores = model.answer_question(
    "What is the capital of France?",
    k=5
)
```

## Architecture

REFRAG consists of several key components:

### 1. Encoder
- Based on RoBERTa
- Processes input text into dense embeddings
- Configurable chunk size and pooling strategy

### 2. Compression Policy
- Learns to selectively compress chunks
- ImportanceEstimator for chunk importance
- CompressionSelector for compression ratios
- Multi-objective optimization

### 3. Reconstruction Model
- Recovers original embeddings from compressed ones
- Multi-layer architecture
- Contrastive learning objectives

### 4. RAG System
- Efficient retrieval using FAISS
- Generation using pre-trained language models
- Dynamic context integration

## Training Pipeline

The training process consists of three phases:

### Phase 1: Basic Training
- Encoder and projection training
- Contrastive learning
- Compression policy initialization

### Phase 2: Reconstruction
- Reconstruction model training
- Continual pre-training
- Experience replay and EWC

### Phase 3: Fine-tuning
- RAG system integration
- End-to-end optimization
- Benchmark evaluation

## Evaluation

REFRAG includes a comprehensive evaluation suite:

### Metrics
- Answer Quality: Exact Match, F1
- Retrieval: Precision, Recall, MRR
- Compression: Ratio, Semantic Similarity

### Supported Datasets
- SQuAD
- Natural Questions
- TriviaQA
- HotpotQA
- MS MARCO

## Configuration

All aspects of REFRAG can be configured through the configuration system:

```python
@dataclass
class ModelConfig:
    # Model architecture
    encoder_model_name: str = "roberta-base"
    projection_dim: int = 256
    
    # Training
    batch_size: int = 32
    learning_rate: float = 1e-5
    
    # Compression
    num_compression_levels: int = 4
    min_compression_ratio: float = 0.25
```

See [config.py](../refrag/config.py) for full configuration options.

## Examples

### 1. Basic Usage

```python
# Example of basic question answering
from refrag.models.rag import REFRAG

model = REFRAG(...)
documents = ["Paris is the capital of France.", ...]
model.index_documents(documents)
answer = model.answer_question("What is France's capital?")
```

### 2. Custom Training

```python
# Example of custom training loop
from refrag.training.trainer import REFRAGTrainer

trainer = REFRAGTrainer(...)
trainer.train_phase_1(...)  # Basic training
trainer.train_phase_2(...)  # Reconstruction
trainer.train_phase_3(...)  # Fine-tuning
```

### 3. Evaluation

```python
# Example of running benchmarks
from refrag.evaluation.benchmarks import run_benchmark_evaluation

results = run_benchmark_evaluation(
    model=model,
    tokenizer=tokenizer,
    datasets=["squad", "nq_open"]
)
```

## Benchmarks

### Running Benchmarks

```bash
# Run full benchmark suite
python -m refrag.run_benchmarks \
    --model_path outputs/best_model.pt \
    --output_dir benchmark_results \
    --use_wandb

# Run specific datasets
python -m refrag.run_benchmarks \
    --model_path outputs/best_model.pt \
    --datasets squad nq_open \
    --max_samples 1000
```

### Current Results

| Dataset | EM | F1 | Retrieval Precision | MRR |
|---------|----|----|-------------------|-----|
| SQuAD | - | - | - | - |
| NQ | - | - | - | - |
| TriviaQA | - | - | - | - |
| HotpotQA | - | - | - | - |
| MS MARCO | - | - | - | - |

## Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) for details on how to submit pull requests, report issues, and contribute to the project.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use REFRAG in your research, please cite:

```bibtex
@article{refrag2023,
    title={REFRAG: Retrieval-Enhanced Framework with Reduced Attention Graph},
    author={...},
    journal={...},
    year={2023}
}
```
