"""
Hierarchical chunk selection mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

class ChunkScorer(nn.Module):
    """
    Scores chunks based on their content and context.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        """
        Initialize chunk scorer.
        
        Args:
            hidden_size: Size of hidden states
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.score_network = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        
    def forward(
        self,
        chunk_states: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Score chunks.
        
        Args:
            chunk_states: Chunk hidden states [batch_size, num_chunks, hidden_size]
            attention_mask: Attention mask [batch_size, num_chunks]
            
        Returns:
            Dictionary containing:
            - scores: Chunk scores [batch_size, num_chunks]
            - attention_weights: Attention weights
        """
        # Convert attention mask to float and then bool for MultiheadAttention
        attention_mask = attention_mask.float()
        attention_mask = attention_mask.bool()
        
        # Self-attention over chunks
        attended_chunks, attention_weights = self.self_attention(
            query=chunk_states,
            key=chunk_states,
            value=chunk_states,
            key_padding_mask=attention_mask,
            need_weights=True
        )
        
        # Score chunks
        scores = self.score_network(attended_chunks).squeeze(-1)  # [batch_size, num_chunks]
        
        # Mask scores
        scores = scores.masked_fill(~attention_mask, float("-inf"))
        
        return {
            "scores": scores,
            "attention_weights": attention_weights
        }

class HierarchicalChunkSelector(nn.Module):
    """
    Hierarchically selects chunks based on importance.
    """
    
    def __init__(
        self,
        config
    ):
        """
        Initialize chunk selector.
        
        Args:
            config: Model configuration
        """
        super().__init__()
        
        self.config = config
        
        # Initialize scorer
        self.scorer = ChunkScorer(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout
        )
        
        # Initialize selection ratios
        self.selection_ratios = config.selection_ratios
        self.min_chunks_per_level = config.min_chunks_per_level
        
    def _select_chunks(
        self,
        chunk_states: torch.Tensor,
        attention_mask: torch.Tensor,
        ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select top chunks at current level.
        
        Args:
            chunk_states: Chunk hidden states [batch_size, num_chunks, hidden_size]
            attention_mask: Attention mask [batch_size, num_chunks]
            ratio: Selection ratio for this level
            
        Returns:
            Tuple of:
            - Selected chunks [batch_size, num_selected, hidden_size]
            - Selected mask [batch_size, num_selected]
            - Selection scores [batch_size, num_chunks]
        """
        # Get chunk scores
        score_outputs = self.scorer(chunk_states, attention_mask)
        scores = score_outputs["scores"]
        
        # Calculate number of chunks to select
        batch_size, num_chunks = scores.size()
        num_to_select = max(
            self.min_chunks_per_level,
            int(num_chunks * ratio)
        )
        
        # Select top chunks
        _, indices = torch.topk(scores, k=num_to_select, dim=1)  # [batch_size, num_selected]
        
        # Gather selected chunks and masks
        batch_indices = torch.arange(batch_size, device=scores.device).unsqueeze(1)
        selected_chunks = chunk_states[batch_indices, indices]  # [batch_size, num_selected, hidden_size]
        selected_mask = attention_mask[batch_indices, indices]  # [batch_size, num_selected]
        
        return selected_chunks, selected_mask, scores
        
    def forward(
        self,
        chunk_states: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through chunk selector.
        
        Args:
            chunk_states: Chunk hidden states [batch_size, num_chunks, hidden_size]
            attention_mask: Attention mask [batch_size, num_chunks]
            
        Returns:
            Dictionary containing:
            - selected_chunks: Final selected chunks
            - final_mask: Final attention mask
            - selection_scores: Selection scores at each level
        """
        current_chunks = chunk_states
        current_mask = attention_mask
        selection_scores = []
        
        # Apply hierarchical selection
        for ratio in self.selection_ratios:
            selected_chunks, selected_mask, scores = self._select_chunks(
                current_chunks,
                current_mask,
                ratio
            )
            selection_scores.append(scores)
            
            current_chunks = selected_chunks
            current_mask = selected_mask
        
        return {
            "selected_chunks": current_chunks,
            "final_mask": current_mask,
            "selection_scores": selection_scores
        }