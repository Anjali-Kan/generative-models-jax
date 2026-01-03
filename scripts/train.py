#!/usr/bin/env python3
"""
Train generative models (RealNVP and DDPM) on 2D datasets.

Examples:
    python scripts/train.py --model realnvp --dataset moons
    python scripts/train.py --model ddpm --dataset 8gaussians
    python scripts/train.py --model both --dataset all
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import jax
from jax import random

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data import load_dataset, DATASETS
from models import RealNVP, DDPM
from training import train_realnvp, train_ddpm
from utils import (
    plot_flow_results,
    plot_diffusion_results,
    plot_training_loss,
    plot_dataset_comparison,
    plot_model_comparison,
)

# Paths
ROOT_DIR = Path(__file__).parent.parent
RESULTS_DIR = ROOT_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures'


def train_flow_on_dataset(dataset_name: str, n_samples: int = 50000, seed: int = 42):
    """Train RealNVP on a dataset."""
    print(f"\n{'='*60}")
    print(f"Training RealNVP on {dataset_name}")
    print('='*60)
    
    # Load data
    data = load_dataset(dataset_name, n_samples=n_samples, seed=seed)
    print(f"Data shape: {data.shape}")
    
    # Initialize model
    flow = RealNVP(n_layers=4, d=2, n_hidden=2, n_units=64)
    key = random.PRNGKey(seed)
    params = flow.init(key)
    print(f"Parameters: {flow.count_parameters(params):,}")
    
    # Train
    params, epoch_losses, loss_records = train_realnvp(
        flow, params, data,
        n_epochs=500,
        batch_size=512,
        lr=1e-3
    )
    
    # Generate samples
    key = random.PRNGKey(seed + 1)
    z_samples, _ = flow.forward_batch(params, data[:10000])
    generated = flow.sample(params, key, 10000)
    
    # Plot results
    plot_flow_results(
        data[:10000], 
        np.array(z_samples), 
        np.array(generated),
        title=f"RealNVP on {dataset_name.capitalize()}",
        save_path=str(FIGURES_DIR / f"realnvp_{dataset_name}_results.png")
    )
    
    plot_training_loss(
        epoch_losses,
        title=f"RealNVP Training Loss ({dataset_name})",
        save_path=str(FIGURES_DIR / f"realnvp_{dataset_name}_loss.png")
    )
    
    return params, flow, generated


def train_ddpm_on_dataset(dataset_name: str, n_samples: int = 50000, seed: int = 42):
    """Train DDPM on a dataset."""
    print(f"\n{'='*60}")
    print(f"Training DDPM on {dataset_name}")
    print('='*60)
    
    # Load data
    data = load_dataset(dataset_name, n_samples=n_samples, seed=seed)
    print(f"Data shape: {data.shape}")
    
    # Initialize model
    ddpm = DDPM(d=2, n_steps=1000, hidden_dim=256, n_hidden_layers=3)
    key = random.PRNGKey(seed)
    params = ddpm.init(key)
    print(f"Parameters: {ddpm.network.count_parameters(params):,}")
    
    # Train
    params, epoch_losses, loss_records = train_ddpm(
        ddpm, params, data,
        n_epochs=500,
        batch_size=256,
        lr=1e-3
    )
    
    # Generate samples
    key = random.PRNGKey(seed + 1)
    generated = ddpm.sample(params, key, 10000)
    
    # Get noised data for visualization
    key = random.PRNGKey(seed + 2)
    keys = random.split(key, 10000)
    from jax import vmap
    noised = vmap(ddpm.q_sample, in_axes=(0, None, 0))(data[:10000], ddpm.n_steps, keys)
    
    # Plot results
    plot_diffusion_results(
        data[:10000],
        np.array(noised),
        np.array(generated),
        title=f"DDPM on {dataset_name.capitalize()}",
        save_path=str(FIGURES_DIR / f"ddpm_{dataset_name}_results.png")
    )
    
    plot_training_loss(
        epoch_losses,
        title=f"DDPM Training Loss ({dataset_name})",
        save_path=str(FIGURES_DIR / f"ddpm_{dataset_name}_loss.png")
    )
    
    return params, ddpm, generated


def main():
    parser = argparse.ArgumentParser(description='Train generative models')
    parser.add_argument('--model', type=str, default='both',
                       choices=['realnvp', 'ddpm', 'both'],
                       help='Model to train')
    parser.add_argument('--dataset', type=str, default='moons',
                       choices=list(DATASETS.keys()) + ['all'],
                       help='Dataset to use')
    parser.add_argument('--n-samples', type=int, default=50000,
                       help='Number of training samples')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    args = parser.parse_args()
    
    # Setup directories
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("GENERATIVE MODELS TRAINING")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {jax.devices()[0]}")
    
    # Determine datasets
    if args.dataset == 'all':
        datasets = list(DATASETS.keys())
    else:
        datasets = [args.dataset]
    
    # Plot all datasets
    if args.dataset == 'all':
        all_data = {name: load_dataset(name, n_samples=5000) for name in datasets}
        plot_dataset_comparison(all_data, save_path=str(FIGURES_DIR / "all_datasets.png"))
    
    # Train on each dataset
    for dataset_name in datasets:
        if args.model in ['realnvp', 'both']:
            flow_params, flow, flow_samples = train_flow_on_dataset(
                dataset_name, args.n_samples, args.seed
            )
        
        if args.model in ['ddpm', 'both']:
            ddpm_params, ddpm, ddpm_samples = train_ddpm_on_dataset(
                dataset_name, args.n_samples, args.seed
            )
        
        # Compare models if both trained
        if args.model == 'both':
            data = load_dataset(dataset_name, n_samples=10000, seed=args.seed)
            plot_model_comparison(
                data,
                np.array(flow_samples),
                np.array(ddpm_samples),
                dataset_name=dataset_name.capitalize(),
                save_path=str(FIGURES_DIR / f"comparison_{dataset_name}.png")
            )
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Results saved to: {FIGURES_DIR}")
    print("="*60)


if __name__ == '__main__':
    main()
