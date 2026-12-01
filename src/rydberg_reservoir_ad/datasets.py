"""One-class anomaly-detection tasks built from data bundled with scikit-learn (no downloads).

Every task returns normal samples and anomalous samples. Training uses normal samples only;
the test set mixes held-out normals with an equal number of anomalies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine

DATASETS: tuple[str, ...] = ("breast_cancer", "digits", "wine", "manifold")


@dataclass
class OneClassSplit:
    """Train/test split for one-class detection."""

    x_train: np.ndarray  # normal samples only
    x_test: np.ndarray
    y_test: np.ndarray  # 1 = anomaly, 0 = normal


def _manifold_task(rng: np.random.Generator, n: int = 400, dim: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Normal data on a curved 2-D manifold in ``dim`` dimensions; anomalies are Gaussian with the
    same mean and covariance, so a linear (second-moment) detector cannot separate them."""
    task_rng = np.random.default_rng(12345)  # fixed manifold, independent of the split seed
    a = task_rng.normal(size=(2, dim))
    b = task_rng.normal(size=(dim,))
    z = rng.uniform(-1.5, 1.5, size=(n, 2))
    normal = np.tanh(z @ a + 0.5 * b) + 0.05 * rng.normal(size=(n, dim))
    mu, cov = normal.mean(0), np.cov(normal.T)
    anomalies = rng.multivariate_normal(mu, cov, size=n)
    return normal, anomalies


def load_task(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(normal, anomalous)`` arrays for task ``name``."""
    if name == "breast_cancer":
        d = load_breast_cancer()
        return d.data[d.target == 1], d.data[d.target == 0]  # benign normal, malignant anomaly
    if name == "digits":
        d = load_digits()
        return d.data[d.target == 0], d.data[d.target != 0]
    if name == "wine":
        d = load_wine()
        return d.data[d.target == 1], d.data[d.target != 1]
    if name == "manifold":
        return _manifold_task(rng)
    raise ValueError(f"unknown dataset {name!r}")


def make_split(name: str, seed: int, train_frac: float = 0.6, max_train: int = 200,
               max_test_normal: int = 150) -> OneClassSplit:
    """Build a seeded one-class split: train on normals, test on held-out normals + equal anomalies."""
    rng = np.random.default_rng(seed)
    normal, anomalous = load_task(name, rng)
    normal = normal[rng.permutation(len(normal))]
    n_train = min(max_train, int(train_frac * len(normal)))
    x_train = normal[:n_train]
    test_norm = normal[n_train:n_train + max_test_normal]
    n_anom = min(len(test_norm), len(anomalous))
    test_anom = anomalous[rng.choice(len(anomalous), size=n_anom, replace=False)]
    x_test = np.vstack([test_norm, test_anom])
    y_test = np.r_[np.zeros(len(test_norm)), np.ones(n_anom)].astype(int)
    return OneClassSplit(x_train.astype(float), x_test.astype(float), y_test)
