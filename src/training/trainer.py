"""
Training utilities for generative models.
"""

import jax
import jax.numpy as jnp
from jax import random, jit, value_and_grad
import optax
from typing import Dict, List, Tuple, Any, Callable
from tqdm import tqdm


def train_realnvp(
    flow,
    params: List,
    data: jnp.ndarray,
    n_epochs: int = 500,
    batch_size: int = 512,
    lr: float = 1e-3,
    lr_decay_epochs: List[int] = None,
    print_every: int = 50,
    seed: int = 42
) -> Tuple[List, List[float], List[Tuple[int, float]]]:
    """
    Train RealNVP normalizing flow.
    
    Args:
        flow: RealNVP model instance
        params: Initial parameters
        data: Training data of shape (n_samples, d)
        n_epochs: Number of training epochs
        batch_size: Batch size
        lr: Initial learning rate
        lr_decay_epochs: Epochs at which to decay LR by 0.5
        print_every: Print progress every N epochs
        seed: Random seed
        
    Returns:
        Tuple of (trained_params, epoch_losses, loss_records)
    """
    if lr_decay_epochs is None:
        lr_decay_epochs = [150, 300]
    
    key = random.PRNGKey(seed)
    
    # Learning rate schedule
    schedule = optax.piecewise_constant_schedule(
        init_value=lr,
        boundaries_and_scales={e: 0.5 for e in lr_decay_epochs}
    )
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(params)
    
    # Loss function
    def loss_fn(params, x_batch):
        log_probs = flow.log_prob_batch(params, x_batch)
        return -jnp.mean(log_probs)  # Negative log likelihood
    
    # JIT-compiled train step
    @jit
    def train_step(params, opt_state, x_batch):
        loss, grads = value_and_grad(loss_fn)(params, x_batch)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss
    
    data_jnp = jnp.array(data)
    n_samples = data_jnp.shape[0]
    n_batches = n_samples // batch_size
    
    epoch_losses = []
    loss_records = []
    
    print(f"Training RealNVP")
    print(f"  Epochs: {n_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")
    print(f"  LR decay at epochs: {lr_decay_epochs}")
    print()
    
    for epoch in tqdm(range(n_epochs), desc="Training"):
        # Shuffle data
        key, subkey = random.split(key)
        perm = random.permutation(subkey, n_samples)
        data_shuffled = data_jnp[perm]
        
        epoch_loss = 0.0
        for b in range(n_batches):
            batch = data_shuffled[b * batch_size : (b + 1) * batch_size]
            params, opt_state, loss = train_step(params, opt_state, batch)
            epoch_loss += loss
        
        avg_loss = epoch_loss / n_batches
        epoch_losses.append(float(avg_loss))
        
        if (epoch + 1) % print_every == 0:
            loss_records.append((epoch + 1, float(avg_loss)))
            tqdm.write(f"  Epoch {epoch + 1}: loss = {avg_loss:.4f}")
    
    print(f"\nFinal loss: {epoch_losses[-1]:.4f}")
    
    return params, epoch_losses, loss_records


def train_ddpm(
    ddpm,
    params: Dict,
    data: jnp.ndarray,
    n_epochs: int = 500,
    batch_size: int = 256,
    lr: float = 1e-3,
    print_every: int = 50,
    seed: int = 42
) -> Tuple[Dict, List[float], List[Tuple[int, float]]]:
    """
    Train DDPM diffusion model.
    
    Args:
        ddpm: DDPM model instance
        params: Initial parameters
        data: Training data of shape (n_samples, d)
        n_epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        print_every: Print progress every N epochs
        seed: Random seed
        
    Returns:
        Tuple of (trained_params, epoch_losses, loss_records)
    """
    key = random.PRNGKey(seed)
    
    data_jnp = jnp.array(data)
    n_samples = data_jnp.shape[0]
    n_batches = max(1, n_samples // batch_size)
    
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)
    
    # JIT-compiled train step
    @jit
    def train_step(params, opt_state, x_batch, timesteps, batch_keys):
        def loss_fn(p):
            return ddpm.loss_batch(p, x_batch, timesteps, batch_keys)
        loss, grads = value_and_grad(loss_fn)(params)
        updates, opt_state_new = optimizer.update(grads, opt_state, params)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss
    
    epoch_losses = []
    loss_records = []
    
    print(f"Training DDPM")
    print(f"  Epochs: {n_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")
    print(f"  Diffusion steps: {ddpm.n_steps}")
    print()
    
    for epoch in tqdm(range(n_epochs), desc="Training"):
        # Shuffle data
        key, subkey = random.split(key)
        perm = random.permutation(subkey, n_samples)
        data_shuffled = data_jnp[perm]
        
        epoch_loss = 0.0
        for b in range(n_batches):
            x_batch = data_shuffled[b * batch_size : (b + 1) * batch_size]
            actual_batch_size = x_batch.shape[0]
            
            # Sample random timesteps [0, L-1]
            key, subkey = random.split(key)
            timesteps = random.randint(subkey, (actual_batch_size,), 0, ddpm.n_steps)
            
            # Keys for sampling x_{i+1}
            key, subkey = random.split(key)
            batch_keys = random.split(subkey, actual_batch_size)
            
            params, opt_state, loss = train_step(params, opt_state, x_batch, timesteps, batch_keys)
            epoch_loss += loss
        
        avg_loss = epoch_loss / n_batches
        epoch_losses.append(float(avg_loss))
        
        if (epoch + 1) % print_every == 0:
            loss_records.append((epoch + 1, float(avg_loss)))
            tqdm.write(f"  Epoch {epoch + 1}: loss = {avg_loss:.4f}")
    
    print(f"\nFinal loss: {epoch_losses[-1]:.4f}")
    
    return params, epoch_losses, loss_records
