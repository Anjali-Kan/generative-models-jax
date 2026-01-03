"""
Visualization utilities for generative models.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional, Tuple


plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
})


def plot_2d_samples(
    samples: np.ndarray,
    title: str = "Samples",
    xlim: Tuple[float, float] = (-4, 4),
    ylim: Tuple[float, float] = (-4, 4),
    alpha: float = 0.3,
    s: float = 1,
    ax=None,
    save_path: Optional[str] = None
):
    """
    Plot 2D samples.
    
    Args:
        samples: Array of shape (n_samples, 2)
        title: Plot title
        xlim: X-axis limits
        ylim: Y-axis limits
        alpha: Point transparency
        s: Point size
        ax: Matplotlib axis (creates new if None)
        save_path: Path to save figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    
    ax.scatter(samples[:, 0], samples[:, 1], alpha=alpha, s=s)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    return ax


def plot_flow_results(
    original_data: np.ndarray,
    latent_samples: np.ndarray,
    generated_samples: np.ndarray,
    title: str = "RealNVP Results",
    save_path: Optional[str] = None
):
    """
    Plot 1x3 panel comparing original data, latent space, and generated samples.
    
    Args:
        original_data: Original training data
        latent_samples: Latent representations z = f(x)
        generated_samples: Generated samples x = f^{-1}(z)
        title: Overall figure title
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original data
    axes[0].scatter(original_data[:, 0], original_data[:, 1], alpha=0.3, s=1)
    axes[0].set_xlim(-4, 4)
    axes[0].set_ylim(-4, 4)
    axes[0].set_xlabel('$x_1$')
    axes[0].set_ylabel('$x_2$')
    axes[0].set_title('(a) Original Data')
    axes[0].set_aspect('equal')
    
    # Latent space
    axes[1].scatter(latent_samples[:, 0], latent_samples[:, 1], alpha=0.3, s=1)
    axes[1].set_xlim(-4, 4)
    axes[1].set_ylim(-4, 4)
    axes[1].set_xlabel('$z_1$')
    axes[1].set_ylabel('$z_2$')
    axes[1].set_title('(b) Latent Space $z = f(x)$')
    axes[1].set_aspect('equal')
    
    # Generated samples
    axes[2].scatter(generated_samples[:, 0], generated_samples[:, 1], alpha=0.3, s=1)
    axes[2].set_xlim(-4, 4)
    axes[2].set_ylim(-4, 4)
    axes[2].set_xlabel('$x_1$')
    axes[2].set_ylabel('$x_2$')
    axes[2].set_title('(c) Generated $x = f^{-1}(z)$')
    axes[2].set_aspect('equal')
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()


def plot_diffusion_results(
    original_data: np.ndarray,
    noised_data: np.ndarray,
    generated_samples: np.ndarray,
    title: str = "DDPM Results",
    save_path: Optional[str] = None
):
    """
    Plot 1x3 panel for diffusion model results.
    
    Args:
        original_data: Original training data x_0
        noised_data: Fully noised data x_L
        generated_samples: Generated samples
        title: Overall figure title
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original data
    axes[0].scatter(original_data[:, 0], original_data[:, 1], alpha=0.3, s=1)
    axes[0].set_xlim(-4, 4)
    axes[0].set_ylim(-4, 4)
    axes[0].set_xlabel('$x_1$')
    axes[0].set_ylabel('$x_2$')
    axes[0].set_title('(a) Original Data $x_0$')
    axes[0].set_aspect('equal')
    
    # Noised data
    axes[1].scatter(noised_data[:, 0], noised_data[:, 1], alpha=0.3, s=1)
    axes[1].set_xlim(-4, 4)
    axes[1].set_ylim(-4, 4)
    axes[1].set_xlabel('$x_1$')
    axes[1].set_ylabel('$x_2$')
    axes[1].set_title('(b) Forward Diffused $x_L$')
    axes[1].set_aspect('equal')
    
    # Generated samples
    axes[2].scatter(generated_samples[:, 0], generated_samples[:, 1], alpha=0.3, s=1)
    axes[2].set_xlim(-4, 4)
    axes[2].set_ylim(-4, 4)
    axes[2].set_xlabel('$x_1$')
    axes[2].set_ylabel('$x_2$')
    axes[2].set_title('(c) Generated Samples')
    axes[2].set_aspect('equal')
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()


def plot_training_loss(
    epoch_losses: List[float],
    title: str = "Training Loss",
    save_path: Optional[str] = None
):
    """
    Plot training loss curve.
    
    Args:
        epoch_losses: List of loss values per epoch
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    epochs = range(1, len(epoch_losses) + 1)
    ax.plot(epochs, epoch_losses, 'b-', lw=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (Negative Log-Likelihood)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()


def plot_dataset_comparison(
    datasets: Dict[str, np.ndarray],
    save_path: Optional[str] = None
):
    """
    Plot multiple datasets in a grid.
    
    Args:
        datasets: Dictionary mapping names to data arrays
        save_path: Path to save figure
    """
    n_datasets = len(datasets)
    n_cols = min(3, n_datasets)
    n_rows = (n_datasets + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_datasets == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for ax, (name, data) in zip(axes, datasets.items()):
        ax.scatter(data[:, 0], data[:, 1], alpha=0.3, s=1)
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_title(name.capitalize())
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    # Hide unused axes
    for ax in axes[n_datasets:]:
        ax.set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()


def plot_model_comparison(
    original: np.ndarray,
    flow_samples: np.ndarray,
    ddpm_samples: np.ndarray,
    dataset_name: str = "Dataset",
    save_path: Optional[str] = None
):
    """
    Compare RealNVP and DDPM samples side by side.
    
    Args:
        original: Original data
        flow_samples: Samples from RealNVP
        ddpm_samples: Samples from DDPM
        dataset_name: Name of dataset
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    axes[0].scatter(original[:, 0], original[:, 1], alpha=0.3, s=1)
    axes[0].set_title(f'Original ({dataset_name})')
    axes[0].set_aspect('equal')
    
    # RealNVP
    axes[1].scatter(flow_samples[:, 0], flow_samples[:, 1], alpha=0.3, s=1, c='green')
    axes[1].set_title('RealNVP Samples')
    axes[1].set_aspect('equal')
    
    # DDPM
    axes[2].scatter(ddpm_samples[:, 0], ddpm_samples[:, 1], alpha=0.3, s=1, c='orange')
    axes[2].set_title('DDPM Samples')
    axes[2].set_aspect('equal')
    
    for ax in axes:
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Model Comparison on {dataset_name}', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
