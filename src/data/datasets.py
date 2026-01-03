"""
Standard 2D datasets for generative modeling experiments.

These datasets are commonly used in normalizing flow and diffusion model papers
including the original RealNVP and DDPM papers.
"""

import numpy as np
from typing import Tuple, Optional


def make_moons(n_samples: int = 10000, noise: float = 0.05, seed: int = 42) -> np.ndarray:
    """
    Generate two interleaving half circles (moons).
    
    Classic sklearn dataset used in many flow papers.
    
    Args:
        n_samples: Number of points to generate
        noise: Standard deviation of Gaussian noise
        seed: Random seed
        
    Returns:
        Array of shape (n_samples, 2)
    """
    from sklearn.datasets import make_moons as sklearn_moons
    X, _ = sklearn_moons(n_samples=n_samples, noise=noise, random_state=seed)
    return X.astype(np.float32)


def make_circles(n_samples: int = 10000, noise: float = 0.05, factor: float = 0.5, seed: int = 42) -> np.ndarray:
    """
    Generate concentric circles.
    
    Args:
        n_samples: Number of points to generate
        noise: Standard deviation of Gaussian noise
        factor: Scale factor between inner and outer circle
        seed: Random seed
        
    Returns:
        Array of shape (n_samples, 2)
    """
    np.random.seed(seed)
    
    n_samples_out = n_samples // 2
    n_samples_in = n_samples - n_samples_out
    
    # Outer circle
    linspace_out = np.linspace(0, 2 * np.pi, n_samples_out, endpoint=False)
    outer_circ_x = np.cos(linspace_out)
    outer_circ_y = np.sin(linspace_out)
    
    # Inner circle
    linspace_in = np.linspace(0, 2 * np.pi, n_samples_in, endpoint=False)
    inner_circ_x = np.cos(linspace_in) * factor
    inner_circ_y = np.sin(linspace_in) * factor
    
    X = np.vstack([
        np.append(outer_circ_x, inner_circ_x),
        np.append(outer_circ_y, inner_circ_y)
    ]).T
    
    X += np.random.normal(scale=noise, size=X.shape)
    
    return X.astype(np.float32)


def make_8gaussians(n_samples: int = 10000, scale: float = 0.5, radius: float = 2.0, seed: int = 42) -> np.ndarray:
    """
    Generate 8 Gaussians arranged in a circle.
    
    Used in the original RealNVP paper.
    
    Args:
        n_samples: Number of points to generate
        scale: Standard deviation of each Gaussian
        radius: Radius of the circle on which centers are placed
        seed: Random seed
        
    Returns:
        Array of shape (n_samples, 2)
    """
    np.random.seed(seed)
    
    # 8 centers arranged in a circle
    centers = []
    for i in range(8):
        angle = i * np.pi / 4
        centers.append([radius * np.cos(angle), radius * np.sin(angle)])
    centers = np.array(centers)
    
    # Assign each sample to a random center
    assignments = np.random.randint(0, 8, size=n_samples)
    
    # Sample from Gaussians
    X = centers[assignments] + np.random.normal(scale=scale, size=(n_samples, 2))
    
    return X.astype(np.float32)


def make_checkerboard(n_samples: int = 10000, seed: int = 42) -> np.ndarray:
    """
    Generate samples from a 2D checkerboard pattern.
    
    Used in several normalizing flow papers.
    
    Args:
        n_samples: Number of points to generate
        seed: Random seed
        
    Returns:
        Array of shape (n_samples, 2)
    """
    np.random.seed(seed)
    
    X = []
    while len(X) < n_samples:
        # Sample uniformly in [-2, 2] x [-2, 2]
        x = np.random.uniform(-2, 2, size=2)
        
        # Check if in a "black" square of checkerboard
        i, j = int(np.floor(x[0])), int(np.floor(x[1]))
        if (i + j) % 2 == 0:
            X.append(x)
    
    X = np.array(X[:n_samples])
    
    return X.astype(np.float32)


def make_spirals(n_samples: int = 10000, noise: float = 0.2, seed: int = 42) -> np.ndarray:
    """
    Generate two interleaving spirals.
    
    A challenging distribution for generative models.
    
    Args:
        n_samples: Number of points to generate
        noise: Standard deviation of Gaussian noise
        seed: Random seed
        
    Returns:
        Array of shape (n_samples, 2)
    """
    np.random.seed(seed)
    
    n = n_samples // 2
    
    # First spiral
    theta1 = np.sqrt(np.random.rand(n)) * 2 * np.pi
    r1 = theta1 / (2 * np.pi)
    x1 = r1 * np.cos(theta1) + np.random.normal(scale=noise, size=n) * 0.1
    y1 = r1 * np.sin(theta1) + np.random.normal(scale=noise, size=n) * 0.1
    
    # Second spiral (rotated by pi)
    theta2 = np.sqrt(np.random.rand(n_samples - n)) * 2 * np.pi
    r2 = theta2 / (2 * np.pi)
    x2 = -r2 * np.cos(theta2) + np.random.normal(scale=noise, size=n_samples - n) * 0.1
    y2 = -r2 * np.sin(theta2) + np.random.normal(scale=noise, size=n_samples - n) * 0.1
    
    X = np.vstack([
        np.concatenate([x1, x2]),
        np.concatenate([y1, y2])
    ]).T
    
    return X.astype(np.float32)


def make_pinwheel(n_samples: int = 10000, n_arms: int = 5, seed: int = 42) -> np.ndarray:
    """
    Generate a pinwheel pattern with multiple arms.
    
    Args:
        n_samples: Number of points to generate
        n_arms: Number of pinwheel arms
        seed: Random seed
        
    Returns:
        Array of shape (n_samples, 2)
    """
    np.random.seed(seed)
    
    radial = np.random.rand(n_samples) * 0.8 + 0.2
    angles = np.random.rand(n_samples) * 0.5
    arms = np.random.randint(0, n_arms, size=n_samples)
    
    angles += arms * (2 * np.pi / n_arms)
    angles += radial * 0.7
    
    X = np.vstack([
        radial * np.cos(angles),
        radial * np.sin(angles)
    ]).T
    
    return X.astype(np.float32)


# Dictionary of all available datasets
DATASETS = {
    'moons': make_moons,
    'circles': make_circles,
    '8gaussians': make_8gaussians,
    'checkerboard': make_checkerboard,
    'spirals': make_spirals,
    'pinwheel': make_pinwheel,
}


def load_dataset(name: str, n_samples: int = 10000, seed: int = 42, **kwargs) -> np.ndarray:
    """
    Load a 2D dataset by name.
    
    Args:
        name: Dataset name (moons, circles, 8gaussians, checkerboard, spirals, pinwheel)
        n_samples: Number of samples to generate
        seed: Random seed
        **kwargs: Additional arguments for specific datasets
        
    Returns:
        Array of shape (n_samples, 2)
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASETS.keys())}")
    
    return DATASETS[name](n_samples=n_samples, seed=seed, **kwargs)


def get_train_val_test_split(
    data: np.ndarray, 
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train/validation/test sets.
    
    Args:
        data: Input data array
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        seed: Random seed
        
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    np.random.seed(seed)
    n = len(data)
    indices = np.random.permutation(n)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_data = data[indices[:train_end]]
    val_data = data[indices[train_end:val_end]]
    test_data = data[indices[val_end:]]
    
    return train_data, val_data, test_data


def visualize_dataset(data: np.ndarray, title: str = "Dataset", ax=None):
    """
    Visualize a 2D dataset.
    
    Args:
        data: Array of shape (n_samples, 2)
        title: Plot title
        ax: Matplotlib axis (creates new figure if None)
    """
    import matplotlib.pyplot as plt
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    
    ax.scatter(data[:, 0], data[:, 1], alpha=0.3, s=1)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    return ax
