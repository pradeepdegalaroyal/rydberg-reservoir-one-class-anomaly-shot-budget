"""End-to-end evaluation: preprocessing, feature maps, detectors, area under the ROC curve."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import detectors as det
from .datasets import make_split
from .quantum_kernel import choose_bandwidth, fidelity_kernel, shot_kernel, zz_states
from .reservoir import ReservoirConfig, evolve_probabilities, features_from_probabilities, n_features, sampled_features

METHODS: tuple[str, ...] = (
    "rydberg_reservoir",  # proposed: interacting reservoir + shrinkage Gaussian readout
    "ablation_no_interaction",  # V_nn = 0: product-state reservoir
    "ablation_density_only",  # no pair correlators
    "random_fourier",  # classical random-feature reservoir, same feature count
    "raw_mahalanobis",  # linear Gaussian detector on the inputs
    "raw_ocsvm_rbf",  # classical kernel one-class SVM
    "isolation_forest",
    "quantum_kernel_ocsvm",  # standard quantum baseline: ZZ fidelity kernel + one-class SVM
)


@dataclass
class Prepared:
    """Inputs in reservoir units: PCA to ``n`` components, each scaled to ~[-1, 1] on train normals."""

    z_train: np.ndarray
    z_test: np.ndarray
    y_test: np.ndarray


def prepare(dataset: str, n: int, seed: int) -> Prepared:
    """Standardise, project to ``n`` principal components (fit on train normals), rescale, clip."""
    s = make_split(dataset, seed)
    sc = StandardScaler().fit(s.x_train)
    pca = PCA(n_components=n, random_state=seed).fit(sc.transform(s.x_train))
    a = pca.transform(sc.transform(s.x_train))
    b = pca.transform(sc.transform(s.x_test))
    scale = 2.0 * a.std(0) + 1e-12
    return Prepared(np.clip(a / scale, -2, 2), np.clip(b / scale, -2, 2), s.y_test)


def split_probabilities(p: Prepared, cfg: ReservoirConfig) -> tuple[np.ndarray, np.ndarray]:
    """Reservoir output distributions for train and test inputs (one batched simulation)."""
    allp = evolve_probabilities(np.vstack([p.z_train, p.z_test]), cfg, batch=1024)
    return allp[:len(p.z_train)], allp[len(p.z_train):]


def reservoir_auroc(p: Prepared, cfg: ReservoirConfig, shots: int | None = None, readout_eps: float = 0.0,
                    seed: int = 0, probs: tuple[np.ndarray, np.ndarray] | None = None) -> float:
    """AUROC of reservoir features + shrinkage Gaussian readout (optionally finite shots)."""
    if probs is None:
        probs = split_probabilities(p, cfg)
    if shots is None:
        f_tr = features_from_probabilities(probs[0], cfg.n_atoms, cfg.correlators)
        f_te = features_from_probabilities(probs[1], cfg.n_atoms, cfg.correlators)
    else:
        rng = np.random.default_rng(777 + seed)
        f_tr = sampled_features(probs[0], cfg.n_atoms, shots, readout_eps, rng, cfg.correlators)
        f_te = sampled_features(probs[1], cfg.n_atoms, shots, readout_eps, rng, cfg.correlators)
    return det.auroc(p.y_test, det.mahalanobis_scores(f_tr, f_te))


def quantum_kernel_auroc(p: Prepared, shots: int | None = None, seed: int = 0) -> tuple[float, float]:
    """AUROC of the ZZ fidelity-kernel one-class SVM; returns (auroc, bandwidth)."""
    bw, k_tr = choose_bandwidth(p.z_train)
    k_te = fidelity_kernel(zz_states(bw * p.z_test), zz_states(bw * p.z_train))
    if shots is not None:
        rng = np.random.default_rng(999 + seed)
        k_tr, k_te = shot_kernel(k_tr, shots, rng, True), shot_kernel(k_te, shots, rng, False)
    return det.auroc(p.y_test, det.ocsvm_precomputed_scores(k_tr, k_te)), bw


def evaluate_all(dataset: str, n: int, seed: int, cfg: ReservoirConfig | None = None) -> dict[str, float]:
    """Exact-expectation AUROC of every method for one (dataset, size, seed) cell."""
    cfg = replace(cfg or ReservoirConfig(), n_atoms=n)
    p = prepare(dataset, n, seed)
    out: dict[str, float] = {}
    out["rydberg_reservoir"] = reservoir_auroc(p, cfg)
    out["ablation_no_interaction"] = reservoir_auroc(p, replace(cfg, v_nn=0.0))
    out["ablation_density_only"] = reservoir_auroc(p, replace(cfg, correlators=False))
    d = n_features(cfg)
    out["random_fourier"] = det.auroc(p.y_test, det.mahalanobis_scores(
        det.random_fourier_features(p.z_train, d, seed), det.random_fourier_features(p.z_test, d, seed)))
    out["raw_mahalanobis"] = det.auroc(p.y_test, det.mahalanobis_scores(p.z_train, p.z_test))
    out["raw_ocsvm_rbf"] = det.auroc(p.y_test, det.ocsvm_rbf_scores(p.z_train, p.z_test))
    out["isolation_forest"] = det.auroc(p.y_test, det.iforest_scores(p.z_train, p.z_test, seed))
    out["quantum_kernel_ocsvm"], _ = quantum_kernel_auroc(p)
    return out
