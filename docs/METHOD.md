# Method

Abbreviations: area under the receiver operating characteristic curve (AUROC), principal component analysis (PCA), one-class support vector machine (OC-SVM), radial basis function (RBF), random Fourier features (RFF), Ledoit–Wolf (LW) shrinkage covariance.

## Tasks
There are four one-class tasks. Each trains on normal samples only and tests on held-out normals plus an equal number of anomalies.
- Breast cancer (benign normal, malignant anomaly), 30 features.
- Digits (digit 0 normal, other digits anomalous), 64 features.
- Wine (class 1 normal), 13 features.
- A synthetic curved manifold: 12-dimensional data on a tanh-embedded 2-D sheet. Its anomalies are Gaussian with the **same mean and covariance**, so no second-moment (linear) detector can separate them.

Preprocessing is fit on the training normals only: standardise, apply PCA to *n* components (*n* = number of atoms or qubits), scale each component by twice its training standard deviation, and clip to [−2, 2]. Every method sees the same *n*-dimensional input.

## Proposed feature map: Rydberg reservoir
A one-dimensional chain of *n* atoms (units: Rabi frequency Ω = 1):

H(x) = (Ω/2) Σᵢ Xᵢ − Σᵢ Δ·xᵢ nᵢ + Σ_{i<j} V/|i−j|⁶ nᵢ nⱼ,  with Δ = 2 and V = 2.

- The input enters through **local detunings**. The array starts in the all-ground state and is measured in the computational basis at t = 1, 2, 3.
- Features are the Rydberg densities ⟨nᵢ⟩ and all pair correlators ⟨nᵢnⱼ⟩. This gives 3·(n + n(n−1)/2) features (108 at n = 8).
- The readout is a fixed LW-shrinkage Gaussian (Mahalanobis) detector, so the quantum system is never trained.
- Simulation uses a second-order split-step (exact diagonal phase plus exact single-atom rotations, dt = 0.01). It is checked against `scipy.linalg.expm` to 2·10⁻⁴ in the tests.

## Baselines
- **Classical:** (i) RFF with the **same feature count**, plus the same LW readout. This is a classical random reservoir and isolates "random nonlinear features" from "quantum dynamics". (ii) LW Mahalanobis on the raw inputs. (iii) RBF OC-SVM (γ = "scale", ν = 0.1). (iv) Isolation forest (200 trees).
- **Standard quantum baseline:** a fidelity quantum kernel with the ZZ feature map (2 repetitions, full entanglement; matched to Qiskit in the tests), fed to an OC-SVM with a precomputed kernel (ν = 0.1). Its bandwidth is chosen label-free from {0.1, 0.2, 0.4, 0.8, 1.6}: the value whose mean off-diagonal training-kernel entry is closest to 0.5.

## Ablations
- **No interaction** (V = 0): the state stays a product state, so correlators factorise.
- **Densities only** (no ⟨nᵢnⱼ⟩).

## Robustness and noise sweeps
- **E2:** V ∈ {0, 0.5, 1, 2, 4, 8} × final time T ∈ {0.75 … 12}, with 6 atoms. This is a post-hoc sensitivity map; the defaults were fixed before it was run.
- **E3:** shots per circuit ∈ {30 … 10⁴} × symmetric readout bit-flip probability ∈ {0, 0.01, 0.03, 0.05, 0.1}, with 8 atoms. Sampling from the readout-corrupted distribution is equal in distribution to flipping bits on individual shots.
- **E4 (shot budget):** both quantum methods use finite shots at 6 qubits. The reservoir needs (N_train + N_test)·3 circuits. The kernel needs N_train(N_train−1)/2 + N_test·N_train compute–uncompute circuits, with each entry estimated as a binomial all-zero frequency.

## Statistics
- E1 uses 5 seeds (0–4); E2 and E3 use 3 seeds. The seed controls the train/test split, the synthetic data, RFF draws and shot sampling.
- Reported values are mean ± standard deviation over seeds, plus paired differences per (dataset, size, seed).
- Array sizes in E1 are n ∈ {4, 6, 8, 10}.
