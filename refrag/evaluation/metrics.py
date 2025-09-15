"""
Evaluation metrics for REFRAG model.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Union
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)

class RetrievalMetrics:
    """Metrics for evaluating retrieval performance."""
    
    @staticmethod
    def compute_similarity(
        query_embeds: torch.Tensor,
        doc_embeds: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cosine similarity between queries and documents.
        
        Args:
            query_embeds: Query embeddings [num_queries, embed_dim]
            doc_embeds: Document embeddings [num_docs, embed_dim]
            
        Returns:
            Similarity matrix [num_queries, num_docs]
        """
        # Normalize embeddings
        query_embeds = F.normalize(query_embeds, p=2, dim=-1)
        doc_embeds = F.normalize(doc_embeds, p=2, dim=-1)
        
        # Compute similarities
        return torch.matmul(query_embeds, doc_embeds.t())
    
    @staticmethod
    def recall_at_k(
        similarity_matrix: torch.Tensor,
        true_indices: torch.Tensor,
        k: int
    ) -> float:
        """
        Compute Recall@K metric.
        
        Args:
            similarity_matrix: Similarity scores [num_queries, num_docs]
            true_indices: Ground truth relevant doc indices [num_queries]
            k: Number of top documents to consider
            
        Returns:
            Recall@K score
        """
        # Validate inputs
        num_queries, num_docs = similarity_matrix.shape
        
        # Ensure k doesn't exceed number of documents
        k_actual = min(k, num_docs)
        if k_actual != k:
            logger.debug(f"Adjusted k from {k} to {k_actual} (num_docs={num_docs})")
        
        # Get top-k indices
        _, top_indices = torch.topk(similarity_matrix, k_actual, dim=-1)
        
        # Check if true indices are in top-k
        correct = torch.any(
            top_indices == true_indices.unsqueeze(-1),
            dim=-1
        )
        
        return correct.float().mean().item()
    
    @staticmethod
    def mean_reciprocal_rank(
        similarity_matrix: torch.Tensor,
        true_indices: torch.Tensor
    ) -> float:
        """
        Compute Mean Reciprocal Rank (MRR).
        
        Args:
            similarity_matrix: Similarity scores [num_queries, num_docs]
            true_indices: Ground truth relevant doc indices [num_queries]
            
        Returns:
            MRR score
        """
        # Get rankings of true indices
        rankings = torch.argsort(
            torch.argsort(similarity_matrix, dim=-1, descending=True),
            dim=-1
        )
        ranks = rankings[torch.arange(rankings.size(0)), true_indices] + 1
        
        # Compute reciprocal rank
        rr = 1.0 / ranks.float()
        return rr.mean().item()

class DimensionProjection:
    """Helper class for projecting tensors to common dimension."""
    
    def __init__(self, input_dim: int, target_dim: int, device: str = "cpu"):
        """
        Initialize projection.
        
        Args:
            input_dim: Input dimension
            target_dim: Target dimension
            device: Device to use
        """
        self.input_dim = input_dim
        self.target_dim = target_dim
        self.device = device
        
        # Initialize projection matrix
        self.projection = torch.randn(input_dim, target_dim, device=device)
        self.projection = F.normalize(self.projection, p=2, dim=0)
        
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Project input tensor."""
        return x @ self.projection

class CompressionMetrics:
    """Metrics for evaluating compression quality."""
    
    @staticmethod
    def compression_ratio(
        original_size: int,
        compressed_size: int
    ) -> float:
        """
        Compute compression ratio.
        
        Args:
            original_size: Size of original embeddings
            compressed_size: Size of compressed embeddings
            
        Returns:
            Compression ratio (original/compressed)
        """
        return original_size / compressed_size
    
    @staticmethod
    def semantic_similarity(
        original_embeds: torch.Tensor,
        compressed_embeds: torch.Tensor
    ) -> float:
        """
        Compute semantic similarity between original and compressed embeddings.
        
        Args:
            original_embeds: Original embeddings [num_samples, orig_dim] or [num_samples]
            compressed_embeds: Compressed embeddings [num_samples, comp_dim] or [num_samples]
            
        Returns:
            Average cosine similarity
        """
        # Log input shapes
        logger.debug(f"Computing semantic similarity between shapes: {original_embeds.shape} and {compressed_embeds.shape}")
        
        # Ensure both tensors have at least 2 dimensions
        if original_embeds.dim() == 1:
            original_embeds = original_embeds.unsqueeze(-1)
        if compressed_embeds.dim() == 1:
            compressed_embeds = compressed_embeds.unsqueeze(-1)
            
        # Validate dimensions
        try:
            orig_dim = original_embeds.size(1)
            comp_dim = compressed_embeds.size(1)
            
            logger.debug(f"Original dimension: {orig_dim}, Compressed dimension: {comp_dim}")
            
            # Check for extreme dimension differences
            dim_ratio = max(orig_dim, comp_dim) / min(orig_dim, comp_dim)
            if dim_ratio > 100:
                logger.warning(
                    f"Large dimension ratio ({dim_ratio:.1f}x) may affect similarity computation"
                )
            
            # Project to common space if dimensions are different
            if orig_dim != comp_dim:
                # Calculate target dimension - use the smaller one or a reasonable middle ground
                target_dim = min(orig_dim, comp_dim, 32)  # Cap at 32 for efficiency
                if target_dim < 2:
                    target_dim = 2  # Minimum dimension for meaningful comparison
                    
                device = original_embeds.device
                logger.debug(f"Creating projections to target dimension: {target_dim}")
                
                # Create and apply projections with validation
                try:
                    # Always project both to the target dimension for consistency
                    if orig_dim != target_dim:
                        proj_orig = DimensionProjection(orig_dim, target_dim, device)
                        original_embeds = proj_orig(original_embeds)
                        if torch.isnan(original_embeds).any():
                            raise ValueError("NaN values in projected original embeddings")
                        logger.debug(f"Projected original embeddings from {orig_dim} to {target_dim}")
                        
                    if comp_dim != target_dim:
                        proj_comp = DimensionProjection(comp_dim, target_dim, device)
                        compressed_embeds = proj_comp(compressed_embeds)
                        if torch.isnan(compressed_embeds).any():
                            raise ValueError("NaN values in projected compressed embeddings")
                        logger.debug(f"Projected compressed embeddings from {comp_dim} to {target_dim}")
                        
                    # Validate final dimensions
                    final_orig_dim = original_embeds.size(1)
                    final_comp_dim = compressed_embeds.size(1)
                    if final_orig_dim != final_comp_dim:
                        raise ValueError(
                            f"Projection failed: dimensions still don't match "
                            f"({final_orig_dim} != {final_comp_dim})"
                        )
                        
                    logger.debug(f"Both embeddings now have dimension: {target_dim}")
                    
                except Exception as e:
                    logger.error(f"Projection failed: {str(e)}")
                    logger.error(f"Original shape: {original_embeds.shape}")
                    logger.error(f"Compressed shape: {compressed_embeds.shape}")
                    raise ValueError("Failed to project embeddings to common space") from e
                    
        except Exception as e:
            logger.error("Failed to handle dimension mismatch")
            logger.error(f"Original tensor: shape={original_embeds.shape}, "
                        f"range=[{original_embeds.min().item():.3f}, {original_embeds.max().item():.3f}]")
            logger.error(f"Compressed tensor: shape={compressed_embeds.shape}, "
                        f"range=[{compressed_embeds.min().item():.3f}, {compressed_embeds.max().item():.3f}]")
            raise ValueError("Failed to handle dimension mismatch") from e
            
        # Normalize embeddings
        original_embeds = F.normalize(original_embeds, p=2, dim=-1)
        compressed_embeds = F.normalize(compressed_embeds, p=2, dim=-1)
        
        # Project to common space using SVD
        try:
            U1, S1, _ = torch.svd(original_embeds)
            U2, S2, _ = torch.svd(compressed_embeds)
            
            # Take first k components where k is min of dimensions
            k = min(
                min(original_embeds.size(1), compressed_embeds.size(1)),
                min(U1.size(1), U2.size(1))
            )
            
            # Weight components by singular values
            U1_k = U1[:, :k] * F.softmax(S1[:k], dim=0)
            U2_k = U2[:, :k] * F.softmax(S2[:k], dim=0)
            
            # Compute similarities in common space
            similarities = F.cosine_similarity(U1_k, U2_k, dim=1)
            
            logger.debug(f"Computed similarities with shape: {similarities.shape}")
            logger.debug(f"Similarity range: [{similarities.min().item():.3f}, {similarities.max().item():.3f}]")
            
            return float(similarities.mean().item())
            
        except RuntimeError as e:
            logger.error(f"SVD computation failed: {str(e)}")
            logger.error(f"Shapes - Original: {original_embeds.shape}, Compressed: {compressed_embeds.shape}")
            raise ValueError("Failed to compute semantic similarity") from e

def evaluate_model(
    models: Tuple[torch.nn.Module, ...],
    eval_loader,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Evaluate model performance.
    
    Args:
        models: Tuple of model components (encoder, projection, etc.)
        eval_loader: Evaluation data loader
        device: Device to run evaluation on
        
    Returns:
        Dictionary of metric names and values
        
    Raises:
        ValueError: If eval_loader is empty or models tuple is invalid
    """
    # Validate inputs with detailed logging
    logger.info("Starting model evaluation...")
    
    if not models or len(models) < 2:
        raise ValueError("Models tuple must contain at least encoder and projection")
    logger.debug(f"Evaluating {len(models)} models")
    
    if not eval_loader or len(eval_loader) == 0:
        raise ValueError("Evaluation data loader is empty")
    logger.debug(f"Evaluation loader has {len(eval_loader)} batches")
    
    # Validate models and set eval mode
    for i, model in enumerate(models):
        if not isinstance(model, torch.nn.Module):
            raise ValueError(f"Invalid model type: {type(model)}")
        model.eval()
        logger.debug(f"Model {i} ({type(model).__name__}) set to eval mode")
        
        # Log model device information
        model_device = next(model.parameters()).device
        logger.debug(f"Model {i} is on device: {model_device}")
    
    metrics = {}
    logger.info("Input validation complete, starting evaluation...")
    
    # Unpack models
    encoder, projection = models
    
    # Collect embeddings and labels
    all_orig_embeds = []
    all_comp_embeds = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(eval_loader):
            try:
                logger.debug(f"Processing evaluation batch {batch_idx}")
                
                # Move to device and validate batch
                batch = {k: v.to(device) for k, v in batch.items()}
                logger.debug(f"Batch shapes - ids: {batch['input_ids'].shape}, "
                           f"mask: {batch['attention_mask'].shape}")
                
                # Get original and compressed embeddings
                logger.debug("Getting encoder outputs...")
                encoder_outputs = encoder(
                    batch["input_ids"],
                    batch["attention_mask"],
                    return_dict=True,
                    return_pooled=True
                )
                orig_embeds = encoder_outputs["pooled_output"]
                logger.debug(f"Original embeddings shape: {orig_embeds.shape}, "
                           f"range: [{orig_embeds.min().item():.3f}, {orig_embeds.max().item():.3f}]")
                
                # Get compression policy outputs
                logger.debug("Getting compression outputs...")
                comp_outputs = projection(orig_embeds)
                if isinstance(comp_outputs, dict):
                    comp_embeds = (comp_outputs["compressed_states"] 
                                 if "compressed_states" in comp_outputs 
                                 else comp_outputs["selected_rates"])
                    logger.debug("Using compressed states from policy outputs")
                else:
                    comp_embeds = comp_outputs
                    logger.debug("Using direct projection outputs")
                
                logger.debug(f"Compressed embeddings shape: {comp_embeds.shape}, "
                           f"range: [{comp_embeds.min().item():.3f}, {comp_embeds.max().item():.3f}]")
                
                # Validate embeddings
                if torch.isnan(orig_embeds).any() or torch.isnan(comp_embeds).any():
                    raise ValueError("NaN values detected in embeddings")
                if torch.isinf(orig_embeds).any() or torch.isinf(comp_embeds).any():
                    raise ValueError("Inf values detected in embeddings")
                
                # Skip empty batches
                if orig_embeds.size(0) > 0:
                    all_orig_embeds.append(orig_embeds)
                    all_comp_embeds.append(comp_embeds)
                    logger.debug(f"Added batch {batch_idx} to evaluation tensors")
                else:
                    logger.warning(f"Skipping empty batch {batch_idx}")
                    
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx}: {str(e)}")
                raise
    
    # Check if we have any embeddings to concatenate
    if not all_orig_embeds:
        raise ValueError("No valid embeddings were collected during evaluation")
    
    logger.info(f"Concatenating {len(all_orig_embeds)} embedding tensors")
    
    # Validate and normalize embeddings before concatenation
    def prepare_embeddings(embeds_list, name):
        normalized_embeds = []
        for i, embeds in enumerate(embeds_list):
            # Validate tensor
            if torch.isnan(embeds).any():
                raise ValueError(f"NaN values in {name} embeddings tensor {i}")
            if torch.isinf(embeds).any():
                raise ValueError(f"Inf values in {name} embeddings tensor {i}")
                
            # Normalize and clip values
            embeds = F.normalize(embeds, p=2, dim=-1)
            embeds = torch.clamp(embeds, min=-5.0, max=5.0)
            normalized_embeds.append(embeds)
            
            logger.debug(f"{name} tensor {i} shape: {embeds.shape}, "
                        f"range: [{embeds.min().item():.3f}, {embeds.max().item():.3f}]")
        return normalized_embeds
    
    # Prepare embeddings
    all_orig_embeds = prepare_embeddings(all_orig_embeds, "Original")
    all_comp_embeds = prepare_embeddings(all_comp_embeds, "Compressed")
    
    # Validate shapes before concatenation
    orig_shapes = [t.shape for t in all_orig_embeds]
    comp_shapes = [t.shape for t in all_comp_embeds]
    
    logger.debug(f"Original shapes before concatenation: {orig_shapes}")
    logger.debug(f"Compressed shapes before concatenation: {comp_shapes}")
    
    # Ensure all tensors in each list have the same shape
    if len(set(str(s) for s in orig_shapes)) > 1:
        raise ValueError(f"Inconsistent original embedding shapes: {orig_shapes}")
    if len(set(str(s) for s in comp_shapes)) > 1:
        raise ValueError(f"Inconsistent compressed embedding shapes: {comp_shapes}")
    
    # Ensure both lists have the same number of tensors
    if len(all_orig_embeds) != len(all_comp_embeds):
        raise ValueError(
            f"Mismatch in number of tensors: original={len(all_orig_embeds)}, "
            f"compressed={len(all_comp_embeds)}"
        )
    
    # Concatenate with error handling
    try:
        orig_embeds = torch.cat(all_orig_embeds, dim=0)
        comp_embeds = torch.cat(all_comp_embeds, dim=0)
        
        # Validate concatenated shapes
        if orig_embeds.size(0) != comp_embeds.size(0):
            raise ValueError(
                f"Mismatch in batch dimension after concatenation: "
                f"original={orig_embeds.size(0)}, compressed={comp_embeds.size(0)}"
            )
            
        logger.debug(f"Concatenated shapes - Original: {orig_embeds.shape}, Compressed: {comp_embeds.shape}")
        logger.debug(f"Original range: [{orig_embeds.min().item():.3f}, {orig_embeds.max().item():.3f}]")
        logger.debug(f"Compressed range: [{comp_embeds.min().item():.3f}, {comp_embeds.max().item():.3f}]")
        
    except Exception as e:
        logger.error("Failed to concatenate embeddings")
        logger.error(f"Original shapes: {orig_shapes}")
        logger.error(f"Compressed shapes: {comp_shapes}")
        raise ValueError("Failed to concatenate embeddings") from e
    
    # Compute metrics with validation
    try:
        logger.info("Computing evaluation metrics...")
        
        # Compute and validate compression ratio
        compression_ratio = CompressionMetrics.compression_ratio(
            orig_embeds.size(-1),
            comp_embeds.size(-1)
        )
        if compression_ratio <= 0 or compression_ratio > 100:
            raise ValueError(f"Invalid compression ratio: {compression_ratio}")
        metrics["compression_ratio"] = compression_ratio
        logger.debug(f"Compression ratio: {compression_ratio:.2f}")
        
        # Compute and validate semantic similarity
        semantic_sim = CompressionMetrics.semantic_similarity(
            orig_embeds,
            comp_embeds
        )
        if not (-1.0 <= semantic_sim <= 1.0):
            raise ValueError(f"Invalid semantic similarity: {semantic_sim}")
        metrics["semantic_similarity"] = semantic_sim
        logger.debug(f"Semantic similarity: {semantic_sim:.4f}")
        
        # Compute total loss with bounds
        total_loss = -semantic_sim
        metrics["total_loss"] = max(-1.0, min(1.0, total_loss))  # Use Python clamp instead of torch.clamp
        logger.debug(f"Total loss: {metrics['total_loss']:.4f}")
        
        # Compute retrieval metrics with validation
        logger.debug("Computing similarity matrix...")
        
        # Ensure compressed embeddings are 2D for similarity computation
        if comp_embeds.dim() == 1:
            comp_embeds_2d = comp_embeds.unsqueeze(-1)  # [N] -> [N, 1]
        else:
            comp_embeds_2d = comp_embeds
        
        logger.debug(f"Computing similarity with shape: {comp_embeds_2d.shape}")
        sim_matrix = RetrievalMetrics.compute_similarity(
            comp_embeds_2d,
            comp_embeds_2d
        )
        
        # Validate similarity matrix
        if torch.isnan(sim_matrix).any():
            raise ValueError("NaN values in similarity matrix")
        if not (-1.1 <= sim_matrix.min() <= sim_matrix.max() <= 1.1):
            raise ValueError(f"Invalid similarity range: [{sim_matrix.min():.3f}, {sim_matrix.max():.3f}]")
        
        # Use diagonal as ground truth
        true_indices = torch.arange(len(comp_embeds)).to(device)
        
        # Compute retrieval metrics
        logger.debug("Computing retrieval metrics...")
        num_samples = len(comp_embeds)
        
        metrics["recall@1"] = RetrievalMetrics.recall_at_k(
            sim_matrix, true_indices, k=1
        )
        
        # Always try to compute recall@5, let the function handle k adjustment
        metrics["recall@5"] = RetrievalMetrics.recall_at_k(
            sim_matrix, true_indices, k=5
        )
            
        metrics["mrr"] = RetrievalMetrics.mean_reciprocal_rank(
            sim_matrix, true_indices
        )
        
        # Validate final metrics
        for name, value in metrics.items():
            if not isinstance(value, (int, float)) or torch.isnan(torch.tensor(value)) or torch.isinf(torch.tensor(value)):
                raise ValueError(f"Invalid metric value for {name}: {value}")
            logger.debug(f"{name}: {value:.4f}")
            
    except Exception as e:
        logger.error("Failed to compute metrics")
        logger.error(f"Current metrics state: {metrics}")
        raise ValueError("Failed to compute evaluation metrics") from e
    
    return metrics
