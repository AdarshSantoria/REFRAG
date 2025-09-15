"""
Initialization utilities for REFRAG models.
"""

import math
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

def init_linear(layer: nn.Linear, gain: float = 1.0, fan_in_scaling: bool = True) -> nn.Linear:
    """
    Initialize linear layer with Xavier uniform initialization.
    
    Args:
        layer: Linear layer to initialize
        gain: Gain factor for Xavier initialization
        fan_in_scaling: Whether to scale by fan_in for stability
        
    Returns:
        Initialized layer
    """
    if fan_in_scaling:
        fan_in = layer.weight.size(1)
        gain = gain / math.sqrt(fan_in)
        
    nn.init.xavier_uniform_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer

def init_attention(layer: nn.Module, dim: int) -> nn.Module:
    """
    Initialize attention layer with stable initialization.
    
    Args:
        layer: Attention layer to initialize
        dim: Input dimension
        
    Returns:
        Initialized layer
    """
    # Initialize query/key with small weights to prevent dot product scaling issues
    if hasattr(layer, "query"):
        init_linear(layer.query, gain=1/math.sqrt(2))
    if hasattr(layer, "key"):
        init_linear(layer.key, gain=1/math.sqrt(2))
    if hasattr(layer, "value"):
        init_linear(layer.value)
        
    # Initialize output projection with small weights for residual stability
    if hasattr(layer, "output_projection"):
        init_linear(layer.output_projection, gain=0.1)
        
    return layer

def init_transformer(model: nn.Module) -> nn.Module:
    """
    Initialize transformer model with stable initialization scheme.
    
    Args:
        model: Transformer model to initialize
        
    Returns:
        Initialized model
    """
    # Initialize embedding layer
    if hasattr(model, "embedding"):
        nn.init.normal_(model.embedding.weight, mean=0.0, std=0.02)
        
    # Initialize position embeddings
    if hasattr(model, "position_embedding"):
        nn.init.normal_(model.position_embedding.weight, mean=0.0, std=0.02)
        
    # Initialize layer norms
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
            
    return model

def init_weights_from_pretrained(
    model: nn.Module,
    pretrained_model: nn.Module,
    layer_map: dict = None
) -> nn.Module:
    """
    Initialize weights from pretrained model.
    
    Args:
        model: Model to initialize
        pretrained_model: Pretrained model to copy weights from
        layer_map: Dictionary mapping target layers to source layers
        
    Returns:
        Initialized model
    """
    if layer_map is None:
        # Try to match layers by name
        layer_map = {}
        for name, _ in model.named_parameters():
            if hasattr(pretrained_model, name):
                layer_map[name] = name
                
    # Copy weights
    for target_name, source_name in layer_map.items():
        if hasattr(model, target_name) and hasattr(pretrained_model, source_name):
            target_param = getattr(model, target_name)
            source_param = getattr(pretrained_model, source_name)
            
            if target_param.shape == source_param.shape:
                target_param.data.copy_(source_param.data)
                logger.debug(f"Copied weights from {source_name} to {target_name}")
            else:
                logger.warning(
                    f"Shape mismatch for {target_name}: "
                    f"target={target_param.shape}, source={source_param.shape}"
                )
                
    return model

def reset_parameters(model: nn.Module) -> nn.Module:
    """
    Reset all parameters in model with appropriate initialization.
    
    Args:
        model: Model to reset
        
    Returns:
        Model with reset parameters
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            # Use smaller initialization for stability
            init_linear(module, gain=0.5)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)  # Smaller std
        elif isinstance(module, nn.MultiheadAttention):
            # Initialize attention components with small weights
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param, gain=0.1)
                elif 'bias' in name:
                    nn.init.zeros_(param)
                    
    # Clamp all parameters to prevent extreme values
    for param in model.parameters():
        if param.requires_grad:
            param.data = torch.clamp(param.data, min=-1.0, max=1.0)
            
    return model

def init_optimizer(
    optimizer: torch.optim.Optimizer,
    scale_factor: float = 1.0
) -> torch.optim.Optimizer:
    """
    Initialize optimizer with scaled learning rates.
    
    Args:
        optimizer: Optimizer to initialize
        scale_factor: Factor to scale learning rates by
        
    Returns:
        Initialized optimizer
    """
    for param_group in optimizer.param_groups:
        # Scale learning rate
        param_group["lr"] *= scale_factor
        
        # Ensure reasonable bounds
        param_group["lr"] = max(param_group["lr"], 1e-6)  # Minimum learning rate
        param_group["lr"] = min(param_group["lr"], 1e-2)  # Maximum learning rate
        
        # Add weight decay if not present
        if "weight_decay" not in param_group:
            param_group["weight_decay"] = 0.001
        else:
            param_group["weight_decay"] = min(param_group["weight_decay"], 0.01)
            
        # Conservative momentum/beta values for stability
        if "momentum" in param_group:
            param_group["momentum"] = min(param_group["momentum"], 0.9)
        if "betas" in param_group:
            param_group["betas"] = (min(param_group["betas"][0], 0.9), param_group["betas"][1])
            
    return optimizer
