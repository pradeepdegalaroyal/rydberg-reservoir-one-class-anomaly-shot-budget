"""Fidelity quantum kernel with the ZZ feature map (full entanglement), simulated as statevectors.

Matches Qiskit's ``zz_feature_map`` convention: per repetition, Hadamards on all qubits, then phase
2*phi_i on |1> of qubit i and 2*phi_ij on odd parity of (i, j), with phi_i = x_i and
phi_ij = (pi - x_i)(pi - x_j). Kernel k(x, x') = |<psi(x)|psi(x')>|^2.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .reservoir import basis_bits


def _hadamard_all(psi: np.ndarray, n: int) -> np.ndarray:
    t = psi.reshape((len(psi),) + (2,) * n)
    for k in range(n):
        a = np.take(t, 0, axis=k + 1)
        b = np.take(t, 1, axis=k + 1)
        t = np.stack([(a + b), (a - b)], axis=k + 1) / np.sqrt(2.0)
    return t.reshape(len(psi), 2**n)


def zz_states(x: np.ndarray, reps: int = 2) -> np.ndarray:
    """Statevectors of the ZZ feature map for rows of ``x`` (already scaled to angles)."""
    m, n = x.shape
    bits = basis_bits(n)
    phase = 2.0 * x @ bits.T  # single-qubit terms, (m, 2^n)
    for i, j in combinations(range(n), 2):
        parity = np.logical_xor(bits[:, i], bits[:, j]).astype(float)
        phase += 2.0 * ((np.pi - x[:, i]) * (np.pi - x[:, j]))[:, None] * parity[None, :]
    psi = np.zeros((m, 2**n), dtype=complex)
    psi[:, 0] = 1.0
    for _ in range(reps):
        psi = _hadamard_all(psi, n)
        psi = psi * np.exp(1j * phase)
    return psi


def fidelity_kernel(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """|<a|b>|^2 for all pairs of statevectors."""
    return np.abs(sa.conj() @ sb.T) ** 2


def shot_kernel(k: np.ndarray, shots: int, rng: np.random.Generator, symmetric: bool) -> np.ndarray:
    """Estimate each kernel entry from ``shots`` compute-uncompute runs (all-zero frequency)."""
    est = rng.binomial(shots, np.clip(k, 0.0, 1.0)) / shots
    if symmetric:
        est = np.triu(est, 1)
        est = est + est.T + np.eye(len(k))
    return est


def choose_bandwidth(x_train: np.ndarray,
                     grid: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8, 1.6)) -> tuple[float, np.ndarray]:
    """Label-free bandwidth: pick the scale whose mean off-diagonal train kernel is closest to 0.5.

    Returns the chosen bandwidth and the corresponding train Gram matrix.
    """
    best, best_gap, best_k = grid[0], np.inf, np.empty(0)
    for b in grid:
        s = zz_states(b * x_train)
        k = fidelity_kernel(s, s)
        off = k[~np.eye(len(k), dtype=bool)].mean()
        if abs(off - 0.5) < best_gap:
            best, best_gap, best_k = b, abs(off - 0.5), k
    return best, best_k
