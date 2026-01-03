#!/usr/bin/env python3
"""
Generate showcase figures with FIXED DDPM training.
Key fixes:
- Lower learning rate (1e-4 instead of 1e-3)
- More epochs (500-800)
- Larger network for complex distributions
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
from jax import random, vmap, jit, value_and_grad
import optax
from tqdm import tqdm

from data import load_dataset, DATASETS
from models import RealNVP, DDPM

FIGURES_DIR = Path(__file__).parent.parent / 'results' / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("GENERATING PORTFOLIO FIGURES (FIXED DDPM)")
print("="*60)
print(f"JAX devices: {jax.devices()}")
print()


def train_ddpm_fixed(ddpm, params, data, n_epochs=500, batch_size=128, lr=1e-4, seed=42):
    """
    Fixed DDPM training with better hyperparameters.
    """
    key = random.PRNGKey(seed)
    data_jnp = jnp.array(data)
    n_samples = data_jnp.shape[0]
    n_batches = max(1, n_samples // batch_size)
    
    # Use lower learning rate with warmup
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=100,
        decay_steps=n_epochs * n_batches,
        end_value=lr * 0.1
    )
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(params)
    
    @jit
    def train_step(params, opt_state, x_batch, timesteps, batch_keys):
        def loss_fn(p):
            return ddpm.loss_batch(p, x_batch, timesteps, batch_keys)
        loss, grads = value_and_grad(loss_fn)(params)
        # Gradient clipping for stability
        grads = jax.tree_util.tree_map(lambda g: jnp.clip(g, -1.0, 1.0), grads)
        updates, opt_state_new = optimizer.update(grads, opt_state, params)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss
    
    epoch_losses = []
    
    for epoch in tqdm(range(n_epochs), desc="Training DDPM"):
        key, subkey = random.split(key)
        perm = random.permutation(subkey, n_samples)
        data_shuffled = data_jnp[perm]
        
        epoch_loss = 0.0
        for b in range(n_batches):
            x_batch = data_shuffled[b * batch_size : (b + 1) * batch_size]
            actual_batch_size = x_batch.shape[0]
            
            key, subkey = random.split(key)
            timesteps = random.randint(subkey, (actual_batch_size,), 0, ddpm.n_steps)
            
            key, subkey = random.split(key)
            batch_keys = random.split(subkey, actual_batch_size)
            
            params, opt_state, loss = train_step(params, opt_state, x_batch, timesteps, batch_keys)
            epoch_loss += loss
        
        avg_loss = epoch_loss / n_batches
        epoch_losses.append(float(avg_loss))
        
        if (epoch + 1) % 100 == 0:
            tqdm.write(f"  Epoch {epoch + 1}: loss = {avg_loss:.4f}")
    
    return params, epoch_losses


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
# 2. Train RealNVP on Moons (quick, always works)
# ============================================================
print("\n2. Training RealNVP on moons...")

from training import train_realnvp

data_moons = load_dataset('moons', n_samples=30000, seed=42)
flow = RealNVP(n_layers=4, d=2, n_hidden=2, n_units=64)
key = random.PRNGKey(42)
params_flow = flow.init(key)

params_flow, flow_losses, _ = train_realnvp(
    flow, params_flow, data_moons,
    n_epochs=300, batch_size=512, lr=1e-3, print_every=100
)

# Generate RealNVP samples
key = random.PRNGKey(123)
z_moons, _ = flow.forward_batch(params_flow, jnp.array(data_moons[:10000]))
gen_moons_flow = flow.sample(params_flow, key, 10000)

# Plot RealNVP results
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].scatter(data_moons[:10000, 0], data_moons[:10000, 1], alpha=0.3, s=1, c='steelblue')
axes[0].set_title('(a) Original Data', fontsize=12)
axes[1].scatter(z_moons[:, 0], z_moons[:, 1], alpha=0.3, s=1, c='darkorange')
axes[1].set_title('(b) Latent Space $z = f(x)$', fontsize=12)
axes[2].scatter(gen_moons_flow[:, 0], gen_moons_flow[:, 1], alpha=0.3, s=1, c='forestgreen')
axes[2].set_title('(c) Generated Samples $x = f^{-1}(z)$', fontsize=12)
for ax in axes:
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
plt.suptitle('RealNVP on Moons', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'realnvp_moons_results.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: realnvp_moons_results.png")


# ============================================================
# 3. Train DDPM on Moons with FIXED hyperparameters
# ============================================================
print("\n3. Training DDPM on moons (FIXED)...")

# Key changes:
# - Fewer diffusion steps (200 instead of 500-1000) for 2D data
# - Lower learning rate (1e-4)
# - More epochs (500)
# - Larger hidden dim

ddpm_moons = DDPM(d=2, n_steps=200, hidden_dim=256, n_hidden_layers=4, time_emb_dim=64)
key = random.PRNGKey(42)
params_ddpm_moons = ddpm_moons.init(key)

params_ddpm_moons, ddpm_losses_moons = train_ddpm_fixed(
    ddpm_moons, params_ddpm_moons, data_moons,
    n_epochs=500, batch_size=128, lr=2e-4, seed=42
)

print("   Generating DDPM samples...")
key = random.PRNGKey(456)
gen_moons_ddpm = ddpm_moons.sample(params_ddpm_moons, key, 5000)

# Get noised data for visualization
key = random.PRNGKey(789)
keys = random.split(key, 5000)
noised_moons = vmap(lambda x, k: ddpm_moons.q_sample(x, ddpm_moons.n_steps-1, k)[0])(
    jnp.array(data_moons[:5000]), keys
)

# Plot DDPM results
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].scatter(data_moons[:5000, 0], data_moons[:5000, 1], alpha=0.3, s=1, c='steelblue')
axes[0].set_title('(a) Original Data', fontsize=12)
axes[1].scatter(noised_moons[:, 0], noised_moons[:, 1], alpha=0.3, s=1, c='gray')
axes[1].set_title(f'(b) Noised (L={ddpm_moons.n_steps})', fontsize=12)
axes[2].scatter(gen_moons_ddpm[:, 0], gen_moons_ddpm[:, 1], alpha=0.3, s=1, c='crimson')
axes[2].set_title('(c) Generated Samples', fontsize=12)
for ax in axes:
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
plt.suptitle('DDPM on Moons', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'ddpm_moons_results.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: ddpm_moons_results.png")


# ============================================================
# 4. Train on 8 Gaussians
# ============================================================
print("\n4. Training models on 8gaussians...")

data_8g = load_dataset('8gaussians', n_samples=30000, seed=42)

# RealNVP
flow_8g = RealNVP(n_layers=4, d=2, n_hidden=2, n_units=64)
key = random.PRNGKey(42)
params_flow_8g = flow_8g.init(key)
params_flow_8g, flow_losses_8g, _ = train_realnvp(
    flow_8g, params_flow_8g, data_8g,
    n_epochs=300, batch_size=512, lr=1e-3, print_every=100
)

key = random.PRNGKey(123)
z_8g, _ = flow_8g.forward_batch(params_flow_8g, jnp.array(data_8g[:10000]))
gen_8g_flow = flow_8g.sample(params_flow_8g, key, 10000)

# Plot RealNVP 8gaussians
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].scatter(data_8g[:10000, 0], data_8g[:10000, 1], alpha=0.3, s=1, c='steelblue')
axes[0].set_title('(a) Original Data', fontsize=12)
axes[1].scatter(z_8g[:, 0], z_8g[:, 1], alpha=0.3, s=1, c='darkorange')
axes[1].set_title('(b) Latent Space $z = f(x)$', fontsize=12)
axes[2].scatter(gen_8g_flow[:, 0], gen_8g_flow[:, 1], alpha=0.3, s=1, c='forestgreen')
axes[2].set_title('(c) Generated Samples $x = f^{-1}(z)$', fontsize=12)
for ax in axes:
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
plt.suptitle('RealNVP on 8 Gaussians', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'realnvp_8gaussians_results.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: realnvp_8gaussians_results.png")

# DDPM on 8gaussians
print("\n   Training DDPM on 8gaussians...")
ddpm_8g = DDPM(d=2, n_steps=200, hidden_dim=256, n_hidden_layers=4, time_emb_dim=64)
key = random.PRNGKey(42)
params_ddpm_8g = ddpm_8g.init(key)

params_ddpm_8g, ddpm_losses_8g = train_ddpm_fixed(
    ddpm_8g, params_ddpm_8g, data_8g,
    n_epochs=500, batch_size=128, lr=2e-4, seed=42
)

print("   Generating DDPM samples for 8gaussians...")
key = random.PRNGKey(456)
gen_8g_ddpm = ddpm_8g.sample(params_ddpm_8g, key, 5000)

key = random.PRNGKey(789)
keys = random.split(key, 5000)
noised_8g = vmap(lambda x, k: ddpm_8g.q_sample(x, ddpm_8g.n_steps-1, k)[0])(
    jnp.array(data_8g[:5000]), keys
)

# Plot DDPM 8gaussians
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].scatter(data_8g[:5000, 0], data_8g[:5000, 1], alpha=0.3, s=1, c='steelblue')
axes[0].set_title('(a) Original Data $x_0$', fontsize=12)
axes[1].scatter(noised_8g[:, 0], noised_8g[:, 1], alpha=0.3, s=1, c='gray')
axes[1].set_title(f'(b) Noised $x_L$ (L={ddpm_8g.n_steps})', fontsize=12)
axes[2].scatter(gen_8g_ddpm[:, 0], gen_8g_ddpm[:, 1], alpha=0.3, s=1, c='crimson')
axes[2].set_title('(c) Generated Samples', fontsize=12)
for ax in axes:
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
plt.suptitle('DDPM on 8 Gaussians', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'ddpm_8gaussians_results.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: ddpm_8gaussians_results.png")


# ============================================================
# 5. Comparison figures
# ============================================================
print("\n5. Generating comparison figures...")

# Moons comparison
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].scatter(data_moons[:5000, 0], data_moons[:5000, 1], alpha=0.3, s=1, c='steelblue')
axes[0].set_title('Original (Moons)', fontsize=12)
axes[1].scatter(gen_moons_flow[:5000, 0], gen_moons_flow[:5000, 1], alpha=0.3, s=1, c='forestgreen')
axes[1].set_title('RealNVP Samples', fontsize=12)
axes[2].scatter(gen_moons_ddpm[:, 0], gen_moons_ddpm[:, 1], alpha=0.3, s=1, c='crimson')
axes[2].set_title('DDPM Samples', fontsize=12)
for ax in axes:
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
plt.suptitle('Model Comparison on Moons', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'comparison_moons.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: comparison_moons.png")

# 8gaussians comparison
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].scatter(data_8g[:5000, 0], data_8g[:5000, 1], alpha=0.3, s=1, c='steelblue')
axes[0].set_title('Original (8 Gaussians)', fontsize=12)
axes[1].scatter(gen_8g_flow[:5000, 0], gen_8g_flow[:5000, 1], alpha=0.3, s=1, c='forestgreen')
axes[1].set_title('RealNVP Samples', fontsize=12)
axes[2].scatter(gen_8g_ddpm[:, 0], gen_8g_ddpm[:, 1], alpha=0.3, s=1, c='crimson')
axes[2].set_title('DDPM Samples', fontsize=12)
for ax in axes:
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
plt.suptitle('Model Comparison on 8 Gaussians', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'comparison_8gaussians.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: comparison_8gaussians.png")


# ============================================================
# 6. Training loss curves
# ============================================================
print("\n6. Generating training loss curves...")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# RealNVP losses
axes[0].plot(flow_losses, label='Moons', alpha=0.8)
axes[0].plot(flow_losses_8g, label='8 Gaussians', alpha=0.8)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Negative Log-Likelihood')
axes[0].set_title('RealNVP Training Loss', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# DDPM losses
axes[1].plot(ddpm_losses_moons, label='Moons', alpha=0.8)
axes[1].plot(ddpm_losses_8g, label='8 Gaussians', alpha=0.8)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MSE Loss')
axes[1].set_title('DDPM Training Loss', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'training_losses.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: training_losses.png")


# ============================================================
# 7. Hero comparison figure
# ============================================================
print("\n7. Generating hero figure...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Row 1: Moons
axes[0, 0].scatter(data_moons[:5000, 0], data_moons[:5000, 1], alpha=0.3, s=1, c='steelblue')
axes[0, 0].set_title('Original (Moons)', fontweight='bold')
axes[0, 1].scatter(z_moons[:5000, 0], z_moons[:5000, 1], alpha=0.3, s=1, c='darkorange')
axes[0, 1].set_title('RealNVP Latent')
axes[0, 2].scatter(gen_moons_flow[:5000, 0], gen_moons_flow[:5000, 1], alpha=0.3, s=1, c='forestgreen')
axes[0, 2].set_title('RealNVP Generated')
axes[0, 3].scatter(gen_moons_ddpm[:, 0], gen_moons_ddpm[:, 1], alpha=0.3, s=1, c='crimson')
axes[0, 3].set_title('DDPM Generated')

# Row 2: 8 Gaussians
axes[1, 0].scatter(data_8g[:5000, 0], data_8g[:5000, 1], alpha=0.3, s=1, c='steelblue')
axes[1, 0].set_title('Original (8 Gaussians)', fontweight='bold')
axes[1, 1].scatter(z_8g[:5000, 0], z_8g[:5000, 1], alpha=0.3, s=1, c='darkorange')
axes[1, 1].set_title('RealNVP Latent')
axes[1, 2].scatter(gen_8g_flow[:5000, 0], gen_8g_flow[:5000, 1], alpha=0.3, s=1, c='forestgreen')
axes[1, 2].set_title('RealNVP Generated')
axes[1, 3].scatter(gen_8g_ddpm[:, 0], gen_8g_ddpm[:, 1], alpha=0.3, s=1, c='crimson')
axes[1, 3].set_title('DDPM Generated')

for ax in axes.flatten():
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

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
