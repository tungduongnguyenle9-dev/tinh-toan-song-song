"""
Dataset generators and loaders for Large-Scale Classification benchmarks.
Supports:
  1. Fast, deterministic, non-linear multi-class synthetic datasets (100k -> 1M+ rows)
  2. Real-world Forest Covertype dataset (581,012 samples, 54 features, 7 classes)
"""

import os
import numpy as np


def generate_synthetic_dataset(
    n_samples: int = 400_000,
    n_features: int = 20,
    n_classes: int = 5,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Generate a reproducible large-scale non-linear multi-class classification dataset.
    Uses a multi-cluster Gaussian mixture with non-linear feature interactions so that
    deep decision trees / Random Forests achieve high accuracy (~88-93%) and construct
    realistic, non-trivial trees.
    """
    rng = np.random.default_rng(seed)
    n_informative = min(12, n_features)
    n_clusters_per_class = 3

    # Generate well-separated cluster centers in informative subspace
    centers = rng.uniform(-3.0, 3.0, size=(n_classes, n_clusters_per_class, n_informative)).astype(np.float32)

    # Assign classes and clusters
    y = rng.integers(0, n_classes, size=n_samples, dtype=np.int32)
    cluster_ids = rng.integers(0, n_clusters_per_class, size=n_samples)

    X = np.empty((n_samples, n_features), dtype=np.float32)
    # Informative features: cluster center + Gaussian noise
    noise_std = np.float32(1.15)
    X[:, :n_informative] = centers[y, cluster_ids] + rng.normal(
        0.0, noise_std, size=(n_samples, n_informative)
    ).astype(np.float32)

    # Add non-linear redundant/interaction features + noise features
    idx = n_informative
    if idx < n_features:
        # Pairwise quadratic & sinusoidal interactions
        for j in range(idx, min(idx + 4, n_features)):
            a = (j - idx) % n_informative
            b = (j - idx + 1) % n_informative
            X[:, j] = (
                0.5 * X[:, a] * X[:, b]
                + np.sin(X[:, a])
                + rng.normal(0.0, 0.5, size=n_samples)
            ).astype(np.float32)
        idx = min(idx + 4, n_features)

    if idx < n_features:
        X[:, idx:] = rng.normal(0.0, 1.5, size=(n_samples, n_features - idx)).astype(np.float32)

    # Deterministic train/test split
    n_test = int(n_samples * test_ratio)
    n_train = n_samples - n_test
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:], n_classes


def load_covertype_dataset(data_home: str = r"D:\Tính toán song song\data", test_ratio: float = 0.2, seed: int = 42):
    """
    Load the real-world UCI Forest Covertype dataset (581,012 samples, 54 features, 7 classes).
    Classes are mapped from 1..7 to 0..6.
    """
    from sklearn.datasets import fetch_covtype

    os.makedirs(data_home, exist_ok=True)
    X, y = fetch_covtype(data_home=data_home, return_X_y=True)
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y - 1, dtype=np.int32)  # 0..6
    n_classes = int(y.max()) + 1

    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    n_test = int(X.shape[0] * test_ratio)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    return (
        np.ascontiguousarray(X[train_idx]),
        np.ascontiguousarray(y[train_idx]),
        np.ascontiguousarray(X[test_idx]),
        np.ascontiguousarray(y[test_idx]),
        n_classes,
    )
