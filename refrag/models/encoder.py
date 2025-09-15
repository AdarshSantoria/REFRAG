"""
Chunk encoder implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

from .attention import REFRAGAttention
from .projection import CompressionProjection
from .graph_compression import GraphCompressor
from .chunk_selection import HierarchicalChunkSelector
from .adaptive_compression import AdaptiveCompressor

class ChunkEncoder(nn.Module):
    """
    Encoder that processes text in chunks and applies compression.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Initialize base encoder
        self.base_encoder = T5EncoderModel.from_pretrained(config.base_model_name)
        self.hidden_size = self.base_encoder.config.hidden_size  # 768 for t5-base
        
        # Initialize compression components
        self.projection = CompressionProjection(
            input_dim=self.hidden_size,  # 768
            output_dim=config.projection_dim,  # 256
            hidden_dim=config.projection_hidden_dim,
            dropout=config.projection_dropout
        )
        
        self.graph_compressor = GraphCompressor(
            hidden_size=self.hidden_size,  # 768
            compression_dim=config.projection_dim,  # 256
            num_heads=config.graph_num_heads,
            dropout=config.graph_dropout,
            temperature=config.graph_temperature,
            sparsity_threshold=config.graph_sparsity_threshold
        )
        
        self.chunk_selector = HierarchicalChunkSelector(config)
        
        self.adaptive_compressor = AdaptiveCompressor(
            input_dim=self.hidden_size,  # 768
            output_dim=config.projection_dim,  # 256
            hidden_dim=config.compression_hidden_dim,
            num_compression_rates=config.num_compression_rates,
            dropout=config.compression_dropout,
            use_global_context=config.use_global_context
        )
        
        # Initialize attention layers
        self.attention_layers = nn.ModuleList([
            REFRAGAttention(
                config=config,
                input_dim=config.projection_dim,  # 256
                output_dim=config.projection_dim  # 256
            )
            for _ in range(2)
        ])
        
        # Layer norm on compressed dimension
        self.layer_norm = nn.LayerNorm(config.projection_dim)  # 256
        
    def forward(
        self,
        input_ids: torch.Tensor,  # (batch_size, num_chunks, seq_len)
        attention_mask: torch.Tensor,  # (batch_size, num_chunks, seq_len)
        return_dict: bool = True,
        return_pooled: bool = False
    ) -> Dict[str, torch.Tensor]:
        batch_size, num_chunks, seq_len = input_ids.size()
        
        # Reshape for base encoder
        flat_input_ids = input_ids.view(-1, seq_len)  # (batch_size * num_chunks, seq_len)
        flat_attention_mask = attention_mask.view(-1, seq_len)  # (batch_size * num_chunks, seq_len)
        
        # Validate input tensors
        logger.debug(f"Input shapes - ids: {input_ids.shape}, mask: {attention_mask.shape}")
        logger.debug(f"Input stats - ids range: [{input_ids.min()}, {input_ids.max()}], "
                    f"mask sum: {attention_mask.sum().item()}")
        
        # Get base embeddings
        base_outputs = self.base_encoder(
            input_ids=flat_input_ids,
            attention_mask=flat_attention_mask,
            return_dict=True
        )
        hidden_states = base_outputs.last_hidden_state  # (batch_size * num_chunks, seq_len, hidden_size)
        
        # Validate hidden states
        if torch.isnan(hidden_states).any():
            raise ValueError("NaN values detected in base encoder output")
        logger.debug(f"Hidden states shape: {hidden_states.shape}, "
                    f"range: [{hidden_states.min().item():.3f}, {hidden_states.max().item():.3f}]")
        
        # Pool sequence dimension
        pooled_chunk_embeddings = (
            hidden_states * flat_attention_mask.unsqueeze(-1)
        ).sum(dim=1) / flat_attention_mask.sum(dim=1).unsqueeze(-1)
        # pooled_chunk_embeddings: (batch_size * num_chunks, hidden_size)
        
        # Reshape for chunk selection
        chunk_states = pooled_chunk_embeddings.view(batch_size, num_chunks, self.hidden_size)
        # chunk_states: (batch_size, num_chunks, hidden_size)
        
        # Get chunk mask
        chunk_mask = (attention_mask.sum(dim=-1) > 0)  # (batch_size, num_chunks)
        
        # Select important chunks
        selection_outputs = self.chunk_selector(
            chunk_states=chunk_states,
            attention_mask=chunk_mask
        )
        selected_states = selection_outputs["selected_chunks"]  # (batch_size, num_selected, hidden_size)
        final_mask = selection_outputs["final_mask"]  # (batch_size, num_selected)
        
        # Apply compression methods
        # 1. Projection
        projected_states = self.projection(selected_states)  # (batch_size, num_selected, projection_dim)
        
        # 2. Graph compression
        graph_outputs = self.graph_compressor(
            hidden_states=selected_states,  # (batch_size, num_selected, hidden_size)
            attention_mask=final_mask  # (batch_size, num_selected)
        )
        # graph_compressed: (batch_size, num_selected, projection_dim)
        
        # 3. Adaptive compression
        adaptive_outputs = self.adaptive_compressor(
            states=selected_states,  # (batch_size, num_selected, hidden_size)
            global_context=chunk_states.mean(dim=1),  # (batch_size, hidden_size)
            attention_mask=final_mask,  # (batch_size, num_selected)
            temperature=self.config.compression_temperature
        )
        # adaptive_compressed: (batch_size, num_selected, projection_dim)
        
        # Validate compression outputs
        logger.debug(f"Projected states shape: {projected_states.shape}, "
                    f"range: [{projected_states.min().item():.3f}, {projected_states.max().item():.3f}]")
        logger.debug(f"Graph compressed shape: {graph_outputs['compressed_embeddings'].shape}, "
                    f"range: [{graph_outputs['compressed_embeddings'].min().item():.3f}, "
                    f"{graph_outputs['compressed_embeddings'].max().item():.3f}]")
        logger.debug(f"Adaptive compressed shape: {adaptive_outputs['compressed_states'].shape}, "
                    f"range: [{adaptive_outputs['compressed_states'].min().item():.3f}, "
                    f"{adaptive_outputs['compressed_states'].max().item():.3f}]")
        
        # Combine compression methods with scaled weights
        # Combine compression methods with fixed weights and better stability
        # First, ensure all components are valid
        for name, tensor in [
            ("adaptive", adaptive_outputs["compressed_states"]),
            ("projected", projected_states),
            ("graph", graph_outputs["compressed_embeddings"])
        ]:
            if torch.isnan(tensor).any():
                raise ValueError(f"NaN values detected in {name} compression output")
            if torch.isinf(tensor).any():
                raise ValueError(f"Inf values detected in {name} compression output")
            logger.debug(f"{name} compression range: [{tensor.min().item():.3f}, {tensor.max().item():.3f}]")
        
        # Use fixed weights instead of learned ones to prevent instability
        compression_weights = torch.tensor(
            [0.4, 0.3, 0.3],
            device=projected_states.device,
            dtype=projected_states.dtype,
            requires_grad=False  # Prevent gradient computation for fixed weights
        )
        
        # Log weights
        logger.debug(f"Using fixed compression weights: {compression_weights.tolist()}")
        
        # Scale and normalize each component with safe normalization
        def safe_normalize(x, dim=-1, eps=1e-6):
            """Safe normalization that prevents NaN gradients."""
            # Clamp input to prevent extreme values
            x = torch.clamp(x, min=-10.0, max=10.0)
            
            # Compute norm with numerical stability
            x_norm = x.norm(p=2, dim=dim, keepdim=True)
            x_norm = torch.clamp(x_norm, min=eps, max=100.0)  # Prevent both zero and extreme norms
            
            # Normalize
            normalized = x / x_norm
            
            # Final clamp to ensure bounded output
            normalized = torch.clamp(normalized, min=-5.0, max=5.0)
            
            return normalized
        
        adaptive_comp = safe_normalize(adaptive_outputs["compressed_states"])
        projected_comp = safe_normalize(projected_states)
        graph_comp = safe_normalize(graph_outputs["compressed_embeddings"])
        
        # Combine with weighted average
        compressed_states = (
            compression_weights[0] * adaptive_comp +
            compression_weights[1] * projected_comp +
            compression_weights[2] * graph_comp
        )
        
        # Final normalization to ensure bounded output
        compressed_states = safe_normalize(compressed_states)
        
        # Validate final compressed states
        if torch.isnan(compressed_states).any():
            raise ValueError("NaN values detected in compressed states")
        logger.debug(f"Compressed states shape: {compressed_states.shape}, "
                    f"range: [{compressed_states.min().item():.3f}, {compressed_states.max().item():.3f}]")
        # compressed_states: (batch_size, num_selected, projection_dim)
        
        # Apply attention layers
        attention_outputs = []
        current_states = compressed_states
        
        for layer in self.attention_layers:
            attn_output, attn_output_dict = layer(
                hidden_states=current_states,  # (batch_size, num_selected, projection_dim)
                attention_mask=final_mask  # (batch_size, num_selected)
            )
            current_states = attn_output
            attention_outputs.append(attn_output_dict)
        
        # Final layer norm
        output_states = self.layer_norm(current_states)  # (batch_size, num_selected, projection_dim)
        
        if return_pooled:
            # Return mean pooled embeddings for evaluation
            pooled_output = output_states.mean(dim=1)  # (batch_size, projection_dim)
            if not return_dict:
                return pooled_output
            return {
                "pooled_output": pooled_output,
                "last_hidden_state": output_states
            }
            
        if not return_dict:
            return output_states
        
        return {
            "last_hidden_state": output_states,  # (batch_size, num_selected, projection_dim)
            "attention_outputs": attention_outputs,
            "graph_outputs": graph_outputs,
            "compressed_states": compressed_states,  # (batch_size, num_selected, projection_dim)
            "selection_outputs": selection_outputs,
            "adaptive_outputs": adaptive_outputs,
            "compression_weights": compression_weights,
            "original_states": selected_states,  # (batch_size, num_selected, hidden_size)
            "original_pooled_embeddings": chunk_states  # (batch_size, num_chunks, hidden_size)
        }