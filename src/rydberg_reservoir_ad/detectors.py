"""Classical feature maps and one-class detectors. Scores: higher = more anomalous."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def mahalanobis_scores(f_train: np.ndarray, f_test: np.ndarray) -> np.ndarray:
    """Shrinkage (Ledoit-Wolf) Gaussian detector on standardised features: the fixed linear readout."""
    sc = StandardScaler().fit(f_train)
    a, b = sc.transform(f_train), np.nan_to_num(sc.transform(f_test))
    lw = LedoitWolf().fit(a)
    return lw.mahalanobis(b)


def ocsvm_rbf_scores(x_train: np.ndarray, x_test: np.ndarray, nu: float = 0.1) -> np.ndarray:
    """One-class support vector machine, radial-basis-function kernel, gamma='scale'."""
    m = OneClassSVM(kernel="rbf", gamma="scale", nu=nu).fit(x_train)
    return -m.decision_function(x_test)


def iforest_scores(x_train: np.ndarray, x_test: np.ndarray, seed: int) -> np.ndarray:
    """Isolation forest with 200 trees."""
    m = IsolationForest(n_estimators=200, random_state=seed).fit(x_train)
    return -m.score_samples(x_test)


def ocsvm_precomputed_scores(k_train: np.ndarray, k_test_train: np.ndarray, nu: float = 0.1) -> np.ndarray:
    """One-class SVM on a precomputed (quantum) kernel."""
    m = OneClassSVM(kernel="precomputed", nu=nu).fit(k_train)
    return -m.decision_function(k_test_train)


def random_fourier_features(x: np.ndarray, dim: int, seed: int) -> np.ndarray:
    """Random Fourier features cos(Wx + b) of an RBF kernel with unit length scale per input."""
    rng = np.random.default_rng(10_000 + seed)
    w = rng.normal(size=(x.shape[1], dim)) / np.sqrt(x.shape[1]) * 2.0
    b = rng.uniform(0, 2 * np.pi, size=dim)
    return np.sqrt(2.0 / dim) * np.cos(x @ w + b)


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Area under the receiver operating characteristic curve (AUROC)."""
    return float(roc_auc_score(y, scores))
