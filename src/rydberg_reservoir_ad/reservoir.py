"""Neutral-atom (Rydberg) quantum reservoir.

Hamiltonian of a 1-D chain of ``n`` atoms (units: Rabi frequency Omega = 1, time in 1/Omega):

    H(x) = (Omega/2) sum_i X_i - sum_i Delta_i(x) n_i + sum_{i<j} V_ij n_i n_j,
    Delta_i(x) = delta_scale * x_i,     V_ij = V_nn / |i - j|^6   (van der Waals tail).

A data vector ``x`` (scaled to roughly [-1, 1]) is written into local detunings, the array starts
in |0...0>, evolves under H(x), and is measured in the computational basis at a few snapshot times.
Reservoir features are the Rydberg densities <n_i> and all pair correlators <n_i n_j>.

Time evolution uses a second-order (Strang) split-step: the diagonal part is applied exactly and
the drive is a product of exact single-atom rotations, so the propagator is unitary at every step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch


@dataclass
class ReservoirConfig:
    """Physical and readout parameters of the reservoir."""

    n_atoms: int = 8
    v_nn: float = 2.0  # nearest-neighbour interaction in units of Omega (0 = ablation)
    delta_scale: float = 2.0  # detuning per unit of input
    times: tuple[float, ...] = (1.0, 2.0, 3.0)
    dt: float = 0.01
    correlators: bool = True  # include <n_i n_j>; False = density-only ablation
    extra: dict = field(default_factory=dict)


def basis_bits(n: int) -> np.ndarray:
    """(2^n, n) array of computational-basis bits; atom 0 is the most significant bit."""
    idx = np.arange(2**n)[:, None]
    return ((idx >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.float64)


def interaction_diagonal(n: int, v_nn: float) -> np.ndarray:
    """Diagonal of sum_{i<j} V_ij n_i n_j for a 1-D chain with unit spacing."""
    bits = basis_bits(n)
    diag = np.zeros(2**n)
    for i, j in combinations(range(n), 2):
        diag += v_nn / abs(i - j) ** 6 * bits[:, i] * bits[:, j]
    return diag


def dense_hamiltonian(x: np.ndarray, cfg: ReservoirConfig) -> np.ndarray:
    """Dense H(x) (used only for validation on small ``n``)."""
    n = cfg.n_atoms
    bits = basis_bits(n)
    h = np.diag(-bits @ (cfg.delta_scale * x) + interaction_diagonal(n, cfg.v_nn)).astype(complex)
    for k in range(n):
        flip = np.arange(2**n) ^ (1 << (n - 1 - k))
        h[np.arange(2**n), flip] += 0.5
    return h


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evolve_probabilities(x: np.ndarray, cfg: ReservoirConfig, batch: int = 256) -> np.ndarray:
    """Basis-state probabilities at each snapshot time.

    Parameters
    ----------
    x : (m, n_atoms) inputs.

    Returns
    -------
    (m, len(times), 2^n) array of probabilities.
    """
    n = cfg.n_atoms
    dev = _device()
    cdt = torch.complex128 if dev.type == "cpu" else torch.complex64
    rdt = torch.float64 if dev.type == "cpu" else torch.float32
    bits = torch.tensor(basis_bits(n), dtype=rdt, device=dev)
    vdiag = torch.tensor(interaction_diagonal(n, cfg.v_nn), dtype=rdt, device=dev)
    times = np.asarray(cfg.times, dtype=float)
    n_steps = np.rint(times / cfg.dt).astype(int)
    dt = float(times[-1] / n_steps[-1])
    c, s = np.cos(0.5 * dt), np.sin(0.5 * dt)  # exp(-i (Omega/2) dt X), Omega = 1
    out = np.empty((len(x), len(times), 2**n))
    for start in range(0, len(x), batch):
        xb = torch.tensor(x[start:start + batch], dtype=rdt, device=dev)
        diag = vdiag[None, :] - (xb * cfg.delta_scale) @ bits.T  # (b, 2^n)
        half = torch.exp(-0.5j * dt * diag.to(cdt))
        full = half * half
        psi = torch.zeros((len(xb), 2**n), dtype=cdt, device=dev)
        psi[:, 0] = 1.0
        snap = 0
        psi = psi * half
        for step in range(1, n_steps[-1] + 1):
            t = psi.reshape((len(xb),) + (2,) * n)
            for k in range(n):
                t = c * t - 1j * s * t.flip(k + 1)
            psi = t.reshape(len(xb), 2**n)
            if snap < len(times) and step == n_steps[snap]:
                out[start:start + len(xb), snap] = (psi * half).abs().pow(2).cpu().numpy()
                snap += 1
            psi = psi * (full if step < n_steps[-1] else half)
    return out


def features_from_probabilities(probs: np.ndarray, n: int, correlators: bool = True) -> np.ndarray:
    """Exact readout features <n_i> and (optionally) <n_i n_j> per snapshot, flattened."""
    bits = basis_bits(n)
    obs = [bits]
    if correlators:
        pairs = list(combinations(range(n), 2))
        obs.append(np.stack([bits[:, i] * bits[:, j] for i, j in pairs], axis=1))
    o = np.concatenate(obs, axis=1)  # (2^n, n_obs)
    return (probs @ o).reshape(len(probs), -1)


def apply_readout_error(probs: np.ndarray, n: int, eps: float) -> np.ndarray:
    """Push distributions through independent symmetric bit-flip readout channels (rate ``eps``)."""
    if eps <= 0:
        return probs
    shape = probs.shape
    t = probs.reshape((-1,) + (2,) * n)
    m = np.array([[1 - eps, eps], [eps, 1 - eps]])
    for k in range(n):
        t = np.moveaxis(np.tensordot(t, m, axes=([k + 1], [1])), -1, k + 1)
    return t.reshape(shape)


def sampled_features(probs: np.ndarray, n: int, shots: int, readout_eps: float,
                     rng: np.random.Generator, correlators: bool = True) -> np.ndarray:
    """Finite-shot features: multinomial bitstring counts from the readout-corrupted distribution.

    Sampling ``shots`` bitstrings and flipping each bit with probability ``readout_eps`` is equal in
    distribution to sampling from the distribution pushed through the bit-flip channel.
    """
    m, n_t, dim = probs.shape
    flat = apply_readout_error(probs.reshape(-1, dim), n, readout_eps)
    flat = np.clip(flat, 0, None)
    flat = flat / flat.sum(1, keepdims=True)
    counts = rng.multinomial(shots, flat)
    return features_from_probabilities((counts / shots).reshape(m, n_t, dim), n, correlators)


def reservoir_features(x: np.ndarray, cfg: ReservoirConfig, shots: int | None = None,
                       readout_eps: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Reservoir feature matrix for inputs ``x``; ``shots=None`` gives exact expectations."""
    probs = evolve_probabilities(x, cfg)
    if shots is None:
        return features_from_probabilities(probs, cfg.n_atoms, cfg.correlators)
    rng = rng or np.random.default_rng(0)
    return sampled_features(probs, cfg.n_atoms, shots, readout_eps, rng, cfg.correlators)


def n_features(cfg: ReservoirConfig) -> int:
    """Number of reservoir features."""
    n = cfg.n_atoms
    return len(cfg.times) * (n + (n * (n - 1) // 2 if cfg.correlators else 0))
