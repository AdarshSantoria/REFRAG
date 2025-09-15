# REFRAG Implementation

This is an implementation of the REFRAG (Retrieval-Enhanced Framework with Reduced Attention Graph) paper, which introduces a novel approach to efficient retrieval-augmented generation.

## Project Structure

```
refrag/
├── data/               # Data processing and dataset utilities
├── models/            # Model implementations
│   ├── encoder.py    # Chunk encoder (RoBERTa-based)
│   ├── projection.py # Compression projection layer
│   └── rag.py        # RAG implementation
├── training/          # Training scripts and utilities
│   ├── reconstruction.py
│   ├── pretraining.py
│   └── compression.py
├── evaluation/        # Evaluation scripts and metrics
└── utils/            # Helper functions and utilities

```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Implementation Phases

### Phase 1: Proof of Concept
- Basic chunk encoder using RoBERTa
- Simple projection layer
- Toy dataset evaluation

### Phase 2: Scaled Prototype
- Reconstruction training
- Small-scale continual pre-training
- Basic RAG evaluation

### Phase 3: Full System
- Complete training pipeline
- Selective compression policy
- Full benchmark evaluation

## References

[REFRAG Paper](https://arxiv.org/abs/xxx)
