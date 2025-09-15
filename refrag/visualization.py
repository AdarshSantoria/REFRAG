"""
Visualization utilities for REFRAG analysis.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from typing import Dict, List, Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def plot_compression_rates(
    rates: torch.Tensor,
    save_path: Optional[str] = None
) -> None:
    """
    Plot distribution of compression rates.
    
    Args:
        rates: Compression rates [batch_size, seq_len]
        save_path: Optional path to save plot
    """
    rates_np = rates.detach().cpu().numpy().flatten()
    
    plt.figure(figsize=(10, 6))
    sns.histplot(rates_np, bins=20)
    plt.title("Distribution of Compression Rates")
    plt.xlabel("Compression Rate")
    plt.ylabel("Count")
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def visualize_document_graph(
    graph: nx.Graph,
    node_scores: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Visualize document graph with node importance.
    
    Args:
        graph: NetworkX graph
        node_scores: Optional node importance scores
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(12, 8))
    
    # Set up layout
    pos = nx.spring_layout(graph)
    
    # Draw edges
    nx.draw_networkx_edges(
        graph,
        pos,
        alpha=0.2,
        edge_color='gray'
    )
    
    # Draw nodes
    if node_scores is not None:
        scores_np = node_scores.detach().cpu().numpy()
        node_colors = plt.cm.viridis(scores_np)
        nx.draw_networkx_nodes(
            graph,
            pos,
            node_color=node_colors,
            node_size=500
        )
    else:
        nx.draw_networkx_nodes(
            graph,
            pos,
            node_color='lightblue',
            node_size=500
        )
    
    plt.title("Document Chunk Graph")
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_attention_patterns(
    attention_weights: torch.Tensor,
    save_path: Optional[str] = None
) -> None:
    """
    Plot attention patterns between chunks.
    
    Args:
        attention_weights: Attention weights [batch_size, num_heads, seq_len, seq_len]
        save_path: Optional path to save plot
    """
    # Average over batch and heads
    avg_attention = attention_weights.mean(dim=(0, 1)).detach().cpu().numpy()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        avg_attention,
        cmap='viridis',
        xticklabels=False,
        yticklabels=False
    )
    plt.title("Chunk Attention Patterns")
    plt.xlabel("Target Chunks")
    plt.ylabel("Source Chunks")
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def visualize_hierarchical_selection(
    selection_outputs: Dict[str, torch.Tensor],
    save_path: Optional[str] = None
) -> None:
    """
    Visualize hierarchical chunk selection process.
    
    Args:
        selection_outputs: Outputs from chunk selector
        save_path: Optional path to save plot
    """
    level_states = selection_outputs["level_states"]
    level_scores = selection_outputs["level_scores"]
    
    num_levels = len(level_states)
    fig = make_subplots(
        rows=num_levels,
        cols=1,
        subplot_titles=[f"Level {i+1}" for i in range(num_levels)]
    )
    
    for i, (states, scores) in enumerate(zip(level_states, level_scores)):
        states_np = states.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy().squeeze(-1)
        
        # Plot chunk representations (first 2 PCA components)
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        states_2d = pca.fit_transform(states_np.reshape(-1, states_np.shape[-1]))
        
        fig.add_trace(
            go.Scatter(
                x=states_2d[:, 0],
                y=states_2d[:, 1],
                mode='markers',
                marker=dict(
                    size=10,
                    color=scores_np,
                    colorscale='Viridis',
                    showscale=True
                ),
                name=f"Level {i+1}"
            ),
            row=i+1,
            col=1
        )
    
    fig.update_layout(
        height=300 * num_levels,
        title_text="Hierarchical Chunk Selection",
        showlegend=False
    )
    
    if save_path:
        fig.write_html(save_path)
    else:
        fig.show()

def plot_compression_analysis(
    original_states: torch.Tensor,
    compressed_states: torch.Tensor,
    compression_rates: torch.Tensor,
    save_path: Optional[str] = None
) -> None:
    """
    Plot comprehensive compression analysis.
    
    Args:
        original_states: Original hidden states
        compressed_states: Compressed hidden states
        compression_rates: Applied compression rates
        save_path: Optional path to save plot
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Information Preservation",
            "Compression Rate Distribution",
            "Dimensionality Reduction",
            "Compression vs. Information"
        ]
    )
    
    # Information preservation (cosine similarity)
    orig_norm = torch.nn.functional.normalize(original_states, dim=-1)
    comp_norm = torch.nn.functional.normalize(compressed_states, dim=-1)
    similarities = torch.sum(orig_norm * comp_norm, dim=-1)
    sim_np = similarities.detach().cpu().numpy().flatten()
    
    fig.add_trace(
        go.Histogram(x=sim_np, name="Similarity"),
        row=1,
        col=1
    )
    
    # Compression rate distribution
    rates_np = compression_rates.detach().cpu().numpy().flatten()
    fig.add_trace(
        go.Histogram(x=rates_np, name="Rates"),
        row=1,
        col=2
    )
    
    # Dimensionality reduction visualization
    pca = PCA(n_components=2)
    orig_2d = pca.fit_transform(original_states.detach().cpu().numpy().reshape(-1, original_states.shape[-1]))
    comp_2d = pca.transform(compressed_states.detach().cpu().numpy().reshape(-1, compressed_states.shape[-1]))
    
    fig.add_trace(
        go.Scatter(
            x=orig_2d[:, 0],
            y=orig_2d[:, 1],
            mode='markers',
            name='Original',
            marker_color='blue'
        ),
        row=2,
        col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=comp_2d[:, 0],
            y=comp_2d[:, 1],
            mode='markers',
            name='Compressed',
            marker_color='red'
        ),
        row=2,
        col=1
    )
    
    # Compression vs. Information scatter
    info_content = torch.norm(original_states, dim=-1).detach().cpu().numpy().flatten()
    
    fig.add_trace(
        go.Scatter(
            x=rates_np,
            y=info_content,
            mode='markers',
            marker=dict(
                color=sim_np,
                colorscale='Viridis',
                showscale=True
            ),
            name='Rate vs. Info'
        ),
        row=2,
        col=2
    )
    
    fig.update_layout(
        height=800,
        title_text="Compression Analysis",
        showlegend=True
    )
    
    if save_path:
        fig.write_html(save_path)
    else:
        fig.show()

def create_analysis_report(
    model_outputs: Dict[str, torch.Tensor],
    save_dir: str
) -> None:
    """
    Create comprehensive analysis report with visualizations.
    
    Args:
        model_outputs: Model forward pass outputs
        save_dir: Directory to save report files
    """
    from pathlib import Path
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot compression rates
    plot_compression_rates(
        model_outputs["adaptive_outputs"]["compression_rates"],
        save_path=str(save_dir / "compression_rates.png")
    )
    
    # Visualize document graph
    if "graph_outputs" in model_outputs:
        graph = model_outputs["graph_outputs"]["adjacency_matrix"]
        node_scores = model_outputs.get("selection_outputs", {}).get("final_scores")
        visualize_document_graph(
            graph,
            node_scores,
            save_path=str(save_dir / "document_graph.png")
        )
    
    # Plot attention patterns
    if "attention_outputs" in model_outputs:
        for i, attn in enumerate(model_outputs["attention_outputs"]):
            plot_attention_patterns(
                attn["attention_probs"],
                save_path=str(save_dir / f"attention_layer_{i}.png")
            )
    
    # Visualize hierarchical selection
    if "selection_outputs" in model_outputs:
        visualize_hierarchical_selection(
            model_outputs["selection_outputs"],
            save_path=str(save_dir / "hierarchical_selection.html")
        )
    
    # Plot compression analysis
    plot_compression_analysis(
        model_outputs["last_hidden_state"],
        model_outputs["compressed_states"],
        model_outputs["adaptive_outputs"]["compression_rates"],
        save_path=str(save_dir / "compression_analysis.html")
    )
    
    # Generate summary statistics
    stats = {
        "avg_compression_rate": float(model_outputs["adaptive_outputs"]["compression_rates"].mean()),
        "compression_std": float(model_outputs["adaptive_outputs"]["compression_rates"].std()),
        "num_selected_chunks": len(model_outputs["selection_outputs"]["selected_chunks"]),
        "graph_sparsity": float((model_outputs["graph_outputs"]["adjacency_matrix"] > 0).float().mean())
    }
    
    with open(save_dir / "summary_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
