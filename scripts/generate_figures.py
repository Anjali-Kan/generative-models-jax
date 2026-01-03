#!/usr/bin/env python3
"""
Generate all showcase figures for the portfolio.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
from jax import random, vmap
from tqdm import tqdm

from data import load_dataset, DATASETS
from models import RealNVP, DDPM
from training import train_realnvp, train_ddpm

FIGURES_DIR = Path(__file__).parent.parent / 'results' / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("GENERATING PORTFOLIO FIGURES")
print("="*60)
print(f"JAX devices: {jax.devices()}")
print()

# ============================================================
# 1. Dataset Overview Figure
# ============================================================
print("1. Generating dataset overview...")

datasets = {name: load_dataset(name, n_samples=5000) for name in DATASETS.keys()}

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()

for ax, (name, data) in zip(axes, datasets.items()):
    ax.scatter(data[:, 0], data[:, 1], alpha=0.4, s=2, c='steelblue')
    ax.set_title(name.replace('_', ' ').title(), fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')

plt.suptitle('2D Benchmark Datasets for Generative Modeling', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'all_datasets.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: all_datasets.png")

# ============================================================
# 2. Train RealNVP on Multiple Datasets
# ============================================================
print("\n2. Training RealNVP models...")

flow_results = {}
for dataset_name in ['moons', '8gaussians', 'checkerboard']:
    print(f"\n   Training on {dataset_name}...")
    
    data = load_dataset(dataset_name, n_samples=30000, seed=42)
    
    flow = RealNVP(n_layers=4, d=2, n_hidden=2, n_units=64)
    key = random.PRNGKey(42)
    params = flow.init(key)
    
    # Train (reduced epochs for speed)
    params, epoch_losses, _ = train_realnvp(
        flow, params, data,
        n_epochs=300,
        batch_size=512,
        lr=1e-3,
        print_every=100
    )
    
    # Generate samples
    key = random.PRNGKey(123)
    z_samples, _ = flow.forward_batch(params, jnp.array(data[:10000]))
    generated = flow.sample(params, key, 10000)
    
    flow_results[dataset_name] = {
        'data': data[:10000],
        'latent': np.array(z_samples),
        'generated': np.array(generated),
        'losses': epoch_losses
    }
    
    # Individual result figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    
    axes[0].scatter(data[:10000, 0], data[:10000, 1], alpha=0.3, s=1, c='steelblue')
    axes[0].set_title('(a) Original Data', fontsize=12)
    axes[0].set_xlim(-3.5, 3.5); axes[0].set_ylim(-3.5, 3.5)
    
    axes[1].scatter(z_samples[:, 0], z_samples[:, 1], alpha=0.3, s=1, c='darkorange')
    axes[1].set_title('(b) Latent Space $z = f(x)$', fontsize=12)
    axes[1].set_xlim(-4, 4); axes[1].set_ylim(-4, 4)
    
    axes[2].scatter(generated[:, 0], generated[:, 1], alpha=0.3, s=1, c='forestgreen')
    axes[2].set_title('(c) Generated Samples $x = f^{-1}(z)$', fontsize=12)
    axes[2].set_xlim(-3.5, 3.5); axes[2].set_ylim(-3.5, 3.5)
    
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'RealNVP on {dataset_name.title()}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'realnvp_{dataset_name}_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: realnvp_{dataset_name}_results.png")

# ============================================================
# 3. Train DDPM on Multiple Datasets
# ============================================================
print("\n3. Training DDPM models...")

ddpm_results = {}
for dataset_name in ['moons', '8gaussians']:
    print(f"\n   Training on {dataset_name}...")
    
    data = load_dataset(dataset_name, n_samples=30000, seed=42)
    
    # Use 200 steps (faster sampling while still good quality)
    ddpm = DDPM(d=2, n_steps=200, hidden_dim=256, n_hidden_layers=4)
    key = random.PRNGKey(42)
    params = ddpm.init(key)
    
    # Train with lower LR for stability
    params, epoch_losses, _ = train_ddpm(
        ddpm, params, data,
        n_epochs=600,
        batch_size=256,
        lr=3e-4,
        print_every=100
    )
    
    # Generate samples
    print("   Generating samples (this takes a moment)...")
    key = random.PRNGKey(123)
    generated = ddpm.sample(params, key, 5000)
    
    # Get noised data for viz (forward diffusion to last step)
    key = random.PRNGKey(456)
    keys = random.split(key, 5000)
    # q_sample now returns (x_t, noise), we only need x_t
    noised, _ = vmap(ddpm.q_sample, in_axes=(0, None, 0))(jnp.array(data[:5000]), ddpm.n_steps - 1, keys)
    
    ddpm_results[dataset_name] = {
        'data': data[:5000],
        'noised': np.array(noised),
        'generated': np.array(generated),
        'losses': epoch_losses
    }
    
    # Individual result figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    
    axes[0].scatter(data[:5000, 0], data[:5000, 1], alpha=0.3, s=1, c='steelblue')
    axes[0].set_title('(a) Original Data $x_0$', fontsize=12)
    axes[0].set_xlim(-3.5, 3.5); axes[0].set_ylim(-3.5, 3.5)
    
    axes[1].scatter(noised[:, 0], noised[:, 1], alpha=0.3, s=1, c='gray')
    axes[1].set_title(f'(b) Noised $x_L$ (L={ddpm.n_steps})', fontsize=12)
    axes[1].set_xlim(-4, 4); axes[1].set_ylim(-4, 4)
    
    axes[2].scatter(generated[:, 0], generated[:, 1], alpha=0.3, s=1, c='crimson')
    axes[2].set_title('(c) Generated Samples', fontsize=12)
    axes[2].set_xlim(-3.5, 3.5); axes[2].set_ylim(-3.5, 3.5)
    
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'DDPM on {dataset_name.title()}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'ddpm_{dataset_name}_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: ddpm_{dataset_name}_results.png")

# ============================================================
# 4. Model Comparison Figure
# ============================================================
print("\n4. Generating model comparison...")

for dataset_name in ['moons', '8gaussians']:
    if dataset_name in flow_results and dataset_name in ddpm_results:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        
        data = flow_results[dataset_name]['data']
        flow_gen = flow_results[dataset_name]['generated']
        ddpm_gen = ddpm_results[dataset_name]['generated']
        
        axes[0].scatter(data[:, 0], data[:, 1], alpha=0.3, s=1, c='steelblue')
        axes[0].set_title(f'Original ({dataset_name.title()})', fontsize=12)
        
        axes[1].scatter(flow_gen[:, 0], flow_gen[:, 1], alpha=0.3, s=1, c='forestgreen')
        axes[1].set_title('RealNVP Samples', fontsize=12)
        
        axes[2].scatter(ddpm_gen[:, 0], ddpm_gen[:, 1], alpha=0.3, s=1, c='crimson')
        axes[2].set_title('DDPM Samples', fontsize=12)
        
        for ax in axes:
            ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)
            ax.set_aspect('equal')
            ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'Model Comparison on {dataset_name.title()}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f'comparison_{dataset_name}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   Saved: comparison_{dataset_name}.png")

# ============================================================
# 5. Training Loss Curves
# ============================================================
print("\n5. Generating training loss curves...")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# RealNVP losses
for name, res in flow_results.items():
    axes[0].plot(res['losses'], label=name.title(), alpha=0.8)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Negative Log-Likelihood')
axes[0].set_title('RealNVP Training Loss', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# DDPM losses
for name, res in ddpm_results.items():
    axes[1].plot(res['losses'], label=name.title(), alpha=0.8)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('DDPM Training Loss', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'training_losses.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: training_losses.png")

# ============================================================
# 6. Hero Figure for README
# ============================================================
print("\n6. Generating hero figure for README...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Top row: Moons
data = flow_results['moons']['data']
axes[0, 0].scatter(data[:, 0], data[:, 1], alpha=0.3, s=1, c='steelblue')
axes[0, 0].set_title('Original (Moons)', fontweight='bold')

axes[0, 1].scatter(flow_results['moons']['latent'][:, 0], flow_results['moons']['latent'][:, 1], alpha=0.3, s=1, c='darkorange')
axes[0, 1].set_title('RealNVP Latent')

axes[0, 2].scatter(flow_results['moons']['generated'][:, 0], flow_results['moons']['generated'][:, 1], alpha=0.3, s=1, c='forestgreen')
axes[0, 2].set_title('RealNVP Generated')

axes[0, 3].scatter(ddpm_results['moons']['generated'][:, 0], ddpm_results['moons']['generated'][:, 1], alpha=0.3, s=1, c='crimson')
axes[0, 3].set_title('DDPM Generated')

# Bottom row: 8 Gaussians
data = flow_results['8gaussians']['data']
axes[1, 0].scatter(data[:, 0], data[:, 1], alpha=0.3, s=1, c='steelblue')
axes[1, 0].set_title('Original (8 Gaussians)', fontweight='bold')

axes[1, 1].scatter(flow_results['8gaussians']['latent'][:, 0], flow_results['8gaussians']['latent'][:, 1], alpha=0.3, s=1, c='darkorange')
axes[1, 1].set_title('RealNVP Latent')

axes[1, 2].scatter(flow_results['8gaussians']['generated'][:, 0], flow_results['8gaussians']['generated'][:, 1], alpha=0.3, s=1, c='forestgreen')
axes[1, 2].set_title('RealNVP Generated')

axes[1, 3].scatter(ddpm_results['8gaussians']['generated'][:, 0], ddpm_results['8gaussians']['generated'][:, 1], alpha=0.3, s=1, c='crimson')
axes[1, 3].set_title('DDPM Generated')

for ax in axes.flatten():
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

plt.suptitle('Generative Models: RealNVP vs DDPM', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'hero_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: hero_comparison.png")

# ============================================================
# Done!
# ============================================================
print("\n" + "="*60)
print("All figures generated!")
print("="*60)

import os
print("\nFigures in results/figures/:")
for f in sorted(os.listdir(FIGURES_DIR)):
    if f.endswith('.png'):
        size = os.path.getsize(FIGURES_DIR / f) / 1024
        print(f"   {f} ({size:.1f} KB)")
