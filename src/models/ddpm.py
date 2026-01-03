"""
Denoising Diffusion Probabilistic Models (DDPM) implementation in JAX.

Paper: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
https://arxiv.org/abs/2006.11239

This implementation uses the standard NOISE PREDICTION approach (predict epsilon).
"""

import jax
import jax.numpy as jnp
from jax import random, vmap, jit
import numpy as np
from typing import Dict, Tuple, Any


class DDPM:
    """
    Denoising Diffusion Probabilistic Model with noise prediction.
    
    Standard DDPM formulation:
    - Forward: q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
    - Network predicts the noise epsilon
    - Reverse: x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta) + sigma_t * z
    
    Args:
        d: Data dimension
        n_steps: Number of diffusion steps (T)
        beta_start: Starting noise level
        beta_end: Ending noise level
        hidden_dim: Network hidden dimension
        n_hidden_layers: Number of hidden layers
        time_emb_dim: Dimension of time embedding
    """
    
    def __init__(
        self,
        d: int = 2,
        n_steps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        hidden_dim: int = 256,
        n_hidden_layers: int = 4,
        time_emb_dim: int = 64
    ):
        self.d = d
        self.n_steps = n_steps
        self.hidden_dim = hidden_dim
        self.n_hidden_layers = n_hidden_layers
        self.time_emb_dim = time_emb_dim
        
        # Linear beta schedule
        self.betas = jnp.linspace(beta_start, beta_end, n_steps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = jnp.cumprod(self.alphas)
        
        # Precompute useful quantities
        self.sqrt_alpha_bars = jnp.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = jnp.sqrt(1.0 - self.alpha_bars)
        self.sqrt_alphas = jnp.sqrt(self.alphas)
        
        # For sampling - posterior variance
        alpha_bars_prev = jnp.concatenate([jnp.array([1.0]), self.alpha_bars[:-1]])
        self.posterior_variance = self.betas * (1.0 - alpha_bars_prev) / (1.0 - self.alpha_bars)
        self.posterior_variance = jnp.clip(self.posterior_variance, 1e-20, None)
    
    def sinusoidal_embedding(self, t: jnp.ndarray) -> jnp.ndarray:
        """
        Sinusoidal timestep embedding.
        """
        half_dim = self.time_emb_dim // 2
        emb_scale = jnp.log(10000.0) / (half_dim - 1)
        emb = jnp.exp(-emb_scale * jnp.arange(half_dim))
        emb = t * emb
        return jnp.concatenate([jnp.sin(emb), jnp.cos(emb)])
    
    def init(self, key: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Initialize network parameters."""
        params = {}
        input_dim = self.d + self.time_emb_dim
        
        keys = random.split(key, self.n_hidden_layers + 2)
        
        # Input -> first hidden
        params['W0'] = random.normal(keys[0], (input_dim, self.hidden_dim)) * jnp.sqrt(2.0 / input_dim)
        params['b0'] = jnp.zeros(self.hidden_dim)
        
        # Hidden layers
        for i in range(1, self.n_hidden_layers):
            scale = jnp.sqrt(2.0 / self.hidden_dim)
            params[f'W{i}'] = random.normal(keys[i], (self.hidden_dim, self.hidden_dim)) * scale
            params[f'b{i}'] = jnp.zeros(self.hidden_dim)
        
        # Output layer - initialize small for stable start
        params[f'W{self.n_hidden_layers}'] = random.normal(keys[self.n_hidden_layers], (self.hidden_dim, self.d)) * 0.02
        params[f'b{self.n_hidden_layers}'] = jnp.zeros(self.d)
        
        return params
    
    def network_forward(self, params: Dict, x_t: jnp.ndarray, t: int) -> jnp.ndarray:
        """
        Network forward pass - predict noise epsilon.
        """
        # Time embedding
        t_emb = self.sinusoidal_embedding(jnp.float32(t))
        
        # Concatenate input with time embedding
        h = jnp.concatenate([x_t, t_emb])
        
        # Hidden layers with SiLU activation
        for i in range(self.n_hidden_layers):
            h = jnp.dot(h, params[f'W{i}']) + params[f'b{i}']
            h = jax.nn.silu(h)
        
        # Output layer - predict noise
        eps_pred = jnp.dot(h, params[f'W{self.n_hidden_layers}']) + params[f'b{self.n_hidden_layers}']
        
        return eps_pred
    
    def q_sample(self, x_0: jnp.ndarray, t: int, key: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Sample x_t from q(x_t | x_0).
        
        Returns both x_t and the noise used.
        """
        noise = random.normal(key, x_0.shape)
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t]
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t]
        x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise
        return x_t, noise
    
    def loss_single(self, params: Dict, x_0: jnp.ndarray, t: int, key: jnp.ndarray) -> float:
        """
        Compute simple MSE loss between predicted and actual noise.
        """
        # Get noised sample and the noise used
        x_t, noise = self.q_sample(x_0, t, key)
        
        # Predict noise
        eps_pred = self.network_forward(params, x_t, t)
        
        # Simple MSE loss
        loss = jnp.mean((eps_pred - noise) ** 2)
        
        return loss
    
    def loss_batch(
        self, 
        params: Dict, 
        x_0_batch: jnp.ndarray, 
        timesteps: jnp.ndarray, 
        keys: jnp.ndarray
    ) -> float:
        """Compute mean loss over batch."""
        losses = vmap(self.loss_single, in_axes=(None, 0, 0, 0))(
            params, x_0_batch, timesteps, keys
        )
        return jnp.mean(losses)
    
    def p_sample(
        self, 
        params: Dict, 
        x_t: jnp.ndarray, 
        t: int, 
        key: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Single reverse diffusion step: sample x_{t-1} from p(x_{t-1} | x_t).
        """
        # Predict noise
        eps_pred = self.network_forward(params, x_t, t)
        
        # Get schedule values
        beta_t = self.betas[t]
        sqrt_alpha_t = self.sqrt_alphas[t]
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t]
        
        # Compute mean: mu = (1/sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps_pred)
        coef = beta_t / sqrt_one_minus_alpha_bar_t
        mean = (1.0 / sqrt_alpha_t) * (x_t - coef * eps_pred)
        
        # Add noise (except at t=0)
        noise = random.normal(key, x_t.shape)
        sigma_t = jnp.sqrt(self.posterior_variance[t])
        x_t_minus_1 = jnp.where(t > 0, mean + sigma_t * noise, mean)
        
        return x_t_minus_1
    
    def sample(
        self, 
        params: Dict, 
        key: jnp.ndarray, 
        n_samples: int
    ) -> jnp.ndarray:
        """
        Generate samples by reverse diffusion.
        """
        # Start from pure noise x_T ~ N(0, I)
        key, subkey = random.split(key)
        x = random.normal(subkey, (n_samples, self.d))
        
        # Reverse diffusion: T-1, T-2, ..., 0
        for t in range(self.n_steps - 1, -1, -1):
            key, subkey = random.split(key)
            keys = random.split(subkey, n_samples)
            x = vmap(lambda x_single, k: self.p_sample(params, x_single, t, k))(x, keys)
        
        return x
