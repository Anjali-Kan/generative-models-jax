"""
RealNVP Normalizing Flow implementation in JAX.

Paper: "Density estimation using Real-NVP" (Dinh et al., 2016)
https://arxiv.org/abs/1605.08803
"""

import jax
import jax.numpy as jnp
from jax import random, vmap, jit
from typing import List, Tuple, Dict, Any


def mlp_init(
    key: jnp.ndarray,
    in_dim: int,
    out_dim: int,
    n_hidden: int = 2,
    n_units: int = 64,
    zero_init_last: bool = True
) -> List[Tuple[jnp.ndarray, jnp.ndarray]]:
    """
    Initialize MLP parameters.
    
    Args:
        key: JAX random key
        in_dim: Input dimension
        out_dim: Output dimension
        n_hidden: Number of hidden layers
        n_units: Hidden layer width
        zero_init_last: If True, initialize last layer to zero for stable training
        
    Returns:
        List of (weight, bias) tuples for each layer
    """
    params = []
    keys = random.split(key, n_hidden + 1)
    
    # Input -> first hidden
    W = random.normal(keys[0], (in_dim, n_units)) * jnp.sqrt(2.0 / in_dim)
    b = jnp.zeros(n_units)
    params.append((W, b))
    
    # Hidden layers
    for i in range(1, n_hidden):
        W = random.normal(keys[i], (n_units, n_units)) * jnp.sqrt(2.0 / n_units)
        b = jnp.zeros(n_units)
        params.append((W, b))
    
    # Output layer
    if zero_init_last:
        W = jnp.zeros((n_units, out_dim))
        b = jnp.zeros(out_dim)
    else:
        W = random.normal(keys[n_hidden], (n_units, out_dim)) * jnp.sqrt(2.0 / n_units)
        b = jnp.zeros(out_dim)
    params.append((W, b))
    
    return params


def mlp_forward(params: List[Tuple[jnp.ndarray, jnp.ndarray]], x: jnp.ndarray) -> jnp.ndarray:
    """
    MLP forward pass with ReLU activations.
    
    Args:
        params: List of (weight, bias) tuples
        x: Input tensor
        
    Returns:
        Output tensor
    """
    h = x
    for W, b in params[:-1]:
        h = jnp.dot(h, W) + b
        h = jax.nn.relu(h)
    
    W_last, b_last = params[-1]
    return jnp.dot(h, W_last) + b_last


def coupling_forward(
    x: jnp.ndarray,
    mlp_params: List[Tuple[jnp.ndarray, jnp.ndarray]],
    flip: bool
) -> Tuple[jnp.ndarray, float]:
    """
    Single affine coupling layer forward pass.
    
    Splits input into two halves, transforms one half conditioned on the other.
    
    Args:
        x: Input tensor of shape (d,)
        mlp_params: MLP parameters for scale/translation
        flip: If True, reverse the split order
        
    Returns:
        Tuple of (output, log_determinant)
    """
    d = x.shape[0]
    half = d // 2
    
    if flip:
        xa, xb = x[half:], x[:half]
    else:
        xa, xb = x[:half], x[half:]
    
    # MLP outputs [scale, translation]
    st = mlp_forward(mlp_params, xa)
    s, t = st[:half], st[half:]
    
    # Bounded scale for numerical stability
    s = 0.9 * jnp.tanh(s)
    
    # Affine transformation: z = x * exp(s) + t
    zb = xb * jnp.exp(s) + t
    za = xa
    
    log_det = jnp.sum(s)
    
    if flip:
        z = jnp.concatenate([zb, za])
    else:
        z = jnp.concatenate([za, zb])
    
    return z, log_det


def coupling_inverse(
    z: jnp.ndarray,
    mlp_params: List[Tuple[jnp.ndarray, jnp.ndarray]],
    flip: bool
) -> jnp.ndarray:
    """
    Single affine coupling layer inverse.
    
    Args:
        z: Latent tensor of shape (d,)
        mlp_params: MLP parameters for scale/translation
        flip: If True, reverse the split order
        
    Returns:
        Reconstructed input tensor
    """
    d = z.shape[0]
    half = d // 2
    
    if flip:
        za, zb = z[half:], z[:half]
    else:
        za, zb = z[:half], z[half:]
    
    xa = za
    
    st = mlp_forward(mlp_params, xa)
    s, t = st[:half], st[half:]
    s = 0.9 * jnp.tanh(s)
    
    # Inverse: x = (z - t) * exp(-s)
    xb = (zb - t) * jnp.exp(-s)
    
    if flip:
        x = jnp.concatenate([xb, xa])
    else:
        x = jnp.concatenate([xa, xb])
    
    return x


# Batched versions
coupling_forward_batch = vmap(coupling_forward, in_axes=(0, None, None))
coupling_inverse_batch = vmap(coupling_inverse, in_axes=(0, None, None))


class RealNVP:
    """
    RealNVP Normalizing Flow.
    
    Stacks multiple affine coupling layers with alternating split patterns.
    Maps complex data distribution to simple Gaussian latent space.
    
    Args:
        n_layers: Number of coupling layers
        d: Data dimension
        n_hidden: Hidden layers per coupling MLP
        n_units: Units per hidden layer
        
    Example:
        >>> flow = RealNVP(n_layers=4, d=2)
        >>> params = flow.init(random.PRNGKey(0))
        >>> z, log_det = flow.forward(params, x)
        >>> x_rec = flow.inverse(params, z)
    """
    
    def __init__(
        self,
        n_layers: int = 4,
        d: int = 2,
        n_hidden: int = 2,
        n_units: int = 64
    ):
        self.n_layers = n_layers
        self.d = d
        self.n_hidden = n_hidden
        self.n_units = n_units
    
    def init(self, key: jnp.ndarray) -> List[List[Tuple[jnp.ndarray, jnp.ndarray]]]:
        """Initialize all coupling layer parameters."""
        params = []
        half = self.d // 2
        
        for i in range(self.n_layers):
            key, subkey = random.split(key)
            mlp_params = mlp_init(
                subkey, 
                in_dim=half, 
                out_dim=self.d,
                n_hidden=self.n_hidden,
                n_units=self.n_units
            )
            params.append(mlp_params)
        
        return params
    
    def forward(
        self, 
        params: List, 
        x: jnp.ndarray
    ) -> Tuple[jnp.ndarray, float]:
        """
        Forward pass: data -> latent.
        
        Args:
            params: Flow parameters
            x: Input data point of shape (d,)
            
        Returns:
            Tuple of (latent z, log_determinant)
        """
        z = x
        total_log_det = 0.0
        
        for i, mlp_params in enumerate(params):
            flip = (i % 2 == 1)
            z, log_det = coupling_forward(z, mlp_params, flip)
            total_log_det += log_det
        
        return z, total_log_det
    
    def inverse(self, params: List, z: jnp.ndarray) -> jnp.ndarray:
        """
        Inverse pass: latent -> data.
        
        Args:
            params: Flow parameters
            z: Latent point of shape (d,)
            
        Returns:
            Reconstructed data point
        """
        x = z
        
        for i in range(len(params) - 1, -1, -1):
            mlp_params = params[i]
            flip = (i % 2 == 1)
            x = coupling_inverse(x, mlp_params, flip)
        
        return x
    
    def forward_batch(
        self, 
        params: List, 
        x_batch: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Batched forward pass."""
        return vmap(self.forward, in_axes=(None, 0))(params, x_batch)
    
    def inverse_batch(self, params: List, z_batch: jnp.ndarray) -> jnp.ndarray:
        """Batched inverse pass."""
        return vmap(self.inverse, in_axes=(None, 0))(params, z_batch)
    
    def log_prob(self, params: List, x: jnp.ndarray) -> float:
        """
        Compute log probability of a data point.
        
        Uses change of variables: log p(x) = log p(z) + log |det J|
        
        Args:
            params: Flow parameters
            x: Data point
            
        Returns:
            Log probability
        """
        z, log_det = self.forward(params, x)
        
        # Standard normal prior
        d = z.shape[0]
        log_pz = -0.5 * jnp.sum(z ** 2) - 0.5 * d * jnp.log(2 * jnp.pi)
        
        return log_pz + log_det
    
    def log_prob_batch(self, params: List, x_batch: jnp.ndarray) -> jnp.ndarray:
        """Batched log probability computation."""
        return vmap(self.log_prob, in_axes=(None, 0))(params, x_batch)
    
    def sample(
        self, 
        params: List, 
        key: jnp.ndarray, 
        n_samples: int
    ) -> jnp.ndarray:
        """
        Generate samples from the model.
        
        Args:
            params: Flow parameters
            key: JAX random key
            n_samples: Number of samples to generate
            
        Returns:
            Samples of shape (n_samples, d)
        """
        z = random.normal(key, (n_samples, self.d))
        return self.inverse_batch(params, z)
    
    def count_parameters(self, params: List) -> int:
        """Count total number of parameters."""
        count = 0
        for layer_params in params:
            for W, b in layer_params:
                count += W.size + b.size
        return count
