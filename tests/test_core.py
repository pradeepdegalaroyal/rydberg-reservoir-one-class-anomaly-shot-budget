"""Fast correctness tests for the simulator, the quantum-kernel baseline and the pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sl

from rydberg_reservoir_ad.pipeline import evaluate_all, prepare
from rydberg_reservoir_ad.quantum_kernel import fidelity_kernel, zz_states
from rydberg_reservoir_ad.reservoir import (ReservoirConfig, apply_readout_error, dense_hamiltonian,
                                            evolve_probabilities, features_from_probabilities, n_features,
                                            sampled_features)


def test_split_step_matches_exact_propagator() -> None:
    cfg = ReservoirConfig(n_atoms=4, v_nn=3.0, times=(0.7, 2.1))
    x = np.random.default_rng(1).uniform(-1, 1, size=(3, 4))
    probs = evolve_probabilities(x, cfg)
    for i in range(3):
        for k, t in enumerate(cfg.times):
            psi = sl.expm(-1j * t * dense_hamiltonian(x[i], cfg))[:, 0]
            assert np.allclose(np.abs(psi) ** 2, probs[i, k], atol=2e-4)


def test_no_interaction_gives_product_correlators() -> None:
    cfg = ReservoirConfig(n_atoms=3, v_nn=0.0, times=(1.3,))
    x = np.array([[0.2, -0.5, 0.9]])
    f = features_from_probabilities(evolve_probabilities(x, cfg), 3)
    n, nn = f[0, :3], f[0, 3:]
    assert np.allclose(nn, [n[0] * n[1], n[0] * n[2], n[1] * n[2]], atol=1e-4)


def test_feature_count_and_readout_channel() -> None:
    cfg = ReservoirConfig(n_atoms=5)
    assert n_features(cfg) == 3 * (5 + 10)
    p = np.zeros((1, 8))
    p[0, 0] = 1.0
    q = apply_readout_error(p, 3, 0.1)
    assert np.isclose(q.sum(), 1.0) and np.isclose(q[0, 0], 0.9**3)


def test_sampled_features_converge_to_exact() -> None:
    cfg = ReservoirConfig(n_atoms=3)
    probs = evolve_probabilities(np.array([[0.1, 0.4, -0.3]]), cfg)
    exact = features_from_probabilities(probs, 3)
    est = sampled_features(probs, 3, 200_000, 0.0, np.random.default_rng(0))
    assert np.abs(est - exact).max() < 0.01


def test_zz_kernel_matches_qiskit() -> None:
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit.library import zz_feature_map
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, size=(2, 3))
    ours = fidelity_kernel(zz_states(x[:1]), zz_states(x[1:]))[0, 0]
    fm = zz_feature_map(3, reps=2, entanglement="full")
    sv = [Statevector(fm.assign_parameters(xi)).data for xi in x]
    ref = abs(np.vdot(sv[0], sv[1])) ** 2
    assert np.isclose(ours, ref, atol=1e-10)
    assert qiskit is not None


def test_pipeline_runs_and_returns_valid_auroc() -> None:
    p = prepare("wine", 4, 0)
    assert p.z_train.shape[1] == 4 and set(np.unique(p.y_test)) == {0, 1}
    r = evaluate_all("wine", 4, 0)
    assert len(r) == 8 and all(0.0 <= v <= 1.0 for v in r.values())
