# Rydberg-Array Quantum Reservoir Features for One-Class Anomaly Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-black.svg)](https://www.python.org/)
[![CI](https://github.com/pradeepdegalaroyal/rydberg-reservoir-one-class-anomaly-shot-budget/actions/workflows/ci.yml/badge.svg)](https://github.com/pradeepdegalaroyal/rydberg-reservoir-one-class-anomaly-shot-budget/actions/workflows/ci.yml)

**Abstract.** I simulate a programmable neutral-atom (Rydberg) array as a training-free *quantum reservoir*: data are written into local laser detunings, the array evolves under its native Hamiltonian, and measured Rydberg densities and pair correlations become features for a fixed, label-free anomaly detector. Across 4 one-class tasks, 4–10 atoms and 5 seeds, the atom–atom interaction raises the area under the receiver operating characteristic curve (AUROC) by **+0.127 ± 0.025** on a task built so that linear detectors fail, but gives no gain on three real tabular datasets, and an equal-size *classical* random-feature map is better on average (reservoir − best classical = **−0.019 ± 0.021**). At 6 qubits, the reservoir comes within 0.01 AUROC of its exact value using **1.5× fewer total shots** than the standard fidelity-quantum-kernel baseline (3.04 × 10⁶ vs 4.60 × 10⁶). All results are classical simulations; no quantum advantage is claimed.

## TL;DR

Test AUROC at **8 atoms**, mean ± standard deviation over 5 seeds, exact expectation values (from `results/e1_summary.csv`; dataset mean from `results/e1_dataset_mean.csv`):

| Method | Breast cancer | Digits | Wine | Curved manifold | Mean of 4 tasks |
|---|---|---|---|---|---|
| **Rydberg reservoir (proposed)** | 0.928 ± 0.013 | 0.997 ± 0.003 | 0.929 ± 0.046 | **0.894 ± 0.027** | 0.937 ± 0.013 |
| Ablation: no interaction (V = 0) | 0.944 ± 0.017 | 0.997 ± 0.004 | 0.925 ± 0.030 | 0.773 ± 0.029 | 0.910 ± 0.014 |
| Ablation: densities only | 0.932 ± 0.015 | 0.998 ± 0.002 | 0.920 ± 0.032 | 0.795 ± 0.029 | 0.911 ± 0.015 |
| Random Fourier features (same feature count) | 0.949 ± 0.016 | 0.998 ± 0.002 | 0.937 ± 0.041 | **0.907 ± 0.034** | **0.948 ± 0.014** |
| Raw Mahalanobis | 0.948 ± 0.014 | 0.999 ± 0.001 | 0.936 ± 0.037 | 0.490 ± 0.046 | 0.843 ± 0.015 |
| Raw radial-basis-function one-class support vector machine (SVM) | **0.965 ± 0.009** | 0.999 ± 0.001 | 0.931 ± 0.027 | 0.596 ± 0.036 | 0.873 ± 0.011 |
| Isolation forest | 0.940 ± 0.019 | 0.998 ± 0.002 | 0.920 ± 0.052 | 0.596 ± 0.057 | 0.864 ± 0.021 |
| ZZ quantum-kernel one-class SVM | 0.901 ± 0.011 | 0.991 ± 0.005 | 0.898 ± 0.061 | 0.738 ± 0.039 | 0.882 ± 0.019 |

![AUROC vs number of atoms, one panel per dataset](figures/fig1_small_multiples_auroc_vs_atoms.png)

*Figure 1. The interaction matters only where linear structure is absent. On the curved-manifold task the reservoir sits about 0.12 above both of its ablations at every size, but it never overtakes equal-size random Fourier features.*

| Hypothesis (pre-registered in [`docs/RESEARCH_GAP.md`](docs/RESEARCH_GAP.md)) | Measured (`results/summary.json`) | Verdict |
|---|---|---|
| H1: interaction adds ≥ 0.02 AUROC over the V = 0 ablation (mean of 80 paired cells) | +0.028 ± 0.060; wins in 40 / 80 cells; manifold +0.127, real datasets −0.015 to +0.001 | Met on average, but **only because of one task** |
| H2: reservoir within 0.01 of the best classical baseline | −0.019 ± 0.021 | **Falsified** |
| H3: fewer total shots than the quantum kernel to reach 0.01 of the exact AUROC | 3.04 × 10⁶ vs 4.60 × 10⁶ (6 qubits) | Supported at this size |

## What is new here

- An **interaction-off ablation** of a Rydberg reservoir on a *one-class* (label-free) detection task. It separates what comes from many-body dynamics from what single-atom nonlinear response already gives.
- A **feature-count-matched classical control** (random Fourier features with the same readout), so any "quantum" gain has to beat random nonlinear features, not just raw inputs.
- A **shot-accounted comparison** with the standard gate-based quantum baseline (ZZ fidelity kernel). It counts every circuit of training and testing and shows the linear vs quadratic circuit-count scaling.
- A **noise map** over shots × readout bit-flip error, the two dominant error sources on neutral-atom readout.

## Method

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#ffffff', 'primaryTextColor': '#000000', 'primaryBorderColor': '#000000', 'lineColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff', 'background': '#ffffff', 'noteBkgColor': '#ffffff', 'noteTextColor': '#000000', 'actorBkg': '#ffffff', 'actorBorder': '#000000', 'actorTextColor': '#000000', 'signalColor': '#000000', 'signalTextColor': '#000000', 'labelBoxBkgColor': '#ffffff', 'labelTextColor': '#000000', 'clusterBkg': '#ffffff', 'clusterBorder': '#000000'}}}%%
flowchart TD
    subgraph IN[" "]
        A["<b>Inputs: datasets.py, pipeline.py</b><br/>4 one-class tasks<br/>train on normal samples only"]
        B["Standardise + principal component analysis<br/>to n = 4 to 10 components"]
    end
    subgraph QC[" "]
        C["<b>Quantum feature maps: reservoir.py, quantum_kernel.py</b><br/>Local detunings = 2 x input<br/>1-D chain, V = 2 times Rabi frequency"]
        D["Split-step evolution of the atom array<br/>snapshots at t = 1, 2, 3"]
        E["Bitstring readout<br/>shots + readout bit flips"]
        F["Densities and pair correlators<br/>108 features at 8 atoms"]
        G["Baseline: ZZ feature-map fidelity kernel<br/>Gram matrix from compute-uncompute shots"]
    end
    subgraph EV[" "]
        H["<b>Evaluation: detectors.py, run_all.py</b><br/>Fixed Ledoit-Wolf Gaussian detector<br/>no training of the quantum part"]
        I["One-class support vector machine<br/>precomputed quantum kernel"]
        J["Classical controls: random Fourier features,<br/>raw Mahalanobis, RBF one-class SVM, isolation forest"]
        K["AUROC, paired differences,<br/>total shot budget"]
    end
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> H
    B --> G
    G --> I
    B --> J
    H --> K
    I --> K
    J --> K
    classDef bw fill:#ffffff,stroke:#000000,color:#000000,stroke-width:2px;
    class A,B,C,D,E,F,G,H,I,J,K bw;
```

Legend: AUROC = area under the receiver operating characteristic curve; RBF = radial basis function; SVM = support vector machine; V = nearest-neighbour van der Waals interaction.

The reservoir Hamiltonian, in units of the Rabi frequency Ω, is
`H(x) = (Ω/2) Σ X_i − Σ Δ·x_i n_i + Σ_{i<j} V/|i−j|⁶ n_i n_j`, with Δ = 2 and V = 2.
- The system starts in the all-ground state and is evolved with a second-order split-step scheme. This scheme is checked against the exact matrix exponential in `tests/`.
- The detector on top of the features is a fixed Ledoit-Wolf shrinkage Gaussian (Mahalanobis) score, so only the *features* differ between the reservoir, its ablations and the random-feature control.
- The ZZ fidelity kernel is matched to Qiskit's `zz_feature_map` in a unit test. Its bandwidth is chosen label-free, as the value that brings the mean training-kernel entry closest to 0.5.

Full details are in [`docs/METHOD.md`](docs/METHOD.md).

## Motivation

Anomaly detection in industrial and scientific data usually has **no labelled anomalies**. Recent work therefore treats detector design as a label-free combinatorial problem (Zhang et al., 2027, doi:10.1016/j.asoc.2026.116810). For a quantum learning pipeline to be useful on near-term hardware, it must keep **measurement cost** and **noise sensitivity** low; Li et al. (2027, doi:10.15302/frontphys.2027.033201) make this argument for entanglement classification. Variational circuits also bring the training and architecture-design burden surveyed in Situ et al. (2027, doi:10.15302/frontphys.2027.033301). Analog neutral-atom arrays offer a training-free alternative: a fixed quench whose measured bitstrings act as nonlinear features. The open question is whether the *interaction* in those arrays pays for its shots.

## Research gap

The papers in the brief do not test a Rydberg-interaction quantum reservoir as a one-class feature map, ablate its interaction, compare it with equal-size classical random features, or count its shots against the fidelity-kernel baseline. The related-work table and falsifiable hypotheses are in [`docs/RESEARCH_GAP.md`](docs/RESEARCH_GAP.md). That file also notes that the supplied literature contains five papers from two roles.

## System architecture

![Rydberg reservoir anomaly benchmark](docs/architecture.png)

Editable source: [docs/architecture.drawio](docs/architecture.drawio) (open it in draw.io).

## Results

### Where the interaction helps (E1, Figure 1)

- **Curved manifold.** Anomalies there have the same mean and covariance as normal data. The interacting reservoir beats its V = 0 ablation by **+0.127 ± 0.025** AUROC (all 20 paired cells positive) and the density-only ablation by **+0.105 ± 0.016**. It also beats the quantum kernel by **+0.225 ± 0.114**, the radial-basis-function one-class SVM and isolation forest by about 0.3, and raw Mahalanobis (≈ 0.49, chance level).
- **Breast cancer, digits, wine.** A linear detector on the raw inputs is already near the ceiling here. The interaction is neutral or harmful: paired differences of −0.015 ± 0.009, +0.001 ± 0.006 and −0.000 ± 0.023.
- **Overall.** The reservoir is on average **0.019 ± 0.021** below the best classical baseline in each cell. It is **0.069 ± 0.109** above the quantum-kernel baseline (`results/e1_paired_differences_summary.csv`, `results/summary.json`).

### Physics sensitivity (E2)

![AUROC heatmap over interaction strength and evolution time](figures/fig2_heatmap_interaction_time.png)

*Figure 2. Stronger interaction and short evolution are best. Mean AUROC rises from 0.914 (best V = 0 cell) to 0.950 (V = 8, T = 1.5). At long times all settings degrade, down to 0.425 at V = 0, T = 12.* The default (V = 2, T = 3) gives 0.939. It was fixed before this sweep, and the sweep is a post-hoc sensitivity analysis, not a tuning step (`results/e2_heatmap_mean.csv`).

### Shot and readout noise (E3)

![AUROC heatmap over shots and readout error](figures/fig3_heatmap_shots_readout.png)

*Figure 3. Shot noise, not readout error, limits the reservoir.* At 8 atoms the exact-expectation mean is 0.941. Results at a few settings (`results/e3_heatmap_mean.csv`):
- 30 shots per circuit: 0.781
- 300 shots: 0.904
- 10⁴ shots: 0.936
- 10⁴ shots with a 10 % per-atom readout bit-flip probability: still 0.934

### Shot budget against the quantum-kernel baseline (E4)

![Log-log AUROC deficit vs total shots](figures/fig4_loglog_shot_budget.png)

*Figure 4. The reservoir's shot cost grows linearly in dataset size and the kernel's quadratically.* At 6 qubits the reservoir needs 1,013 circuits on average and the kernel 45,982 (`results/e4_summary.csv`, `results/summary.json`).
- **Total budget to reach 0.01 AUROC of the exact value:** 3.04 × 10⁶ shots for the reservoir (3,000 shots per circuit) and 4.60 × 10⁶ for the kernel (100 shots per circuit).
- **Fitted log-log slopes of the deficit:** −0.59 for the reservoir and −0.69 for the kernel.
- **Caveat:** the kernel converges to a *lower* exact AUROC (0.878 vs 0.939 at 6 qubits).

## Discussion

1. **The interaction is a real but narrow resource.** It adds nonlinear, many-body correlations that a second-moment detector can use. That is decisive on a task where anomalies are invisible to the covariance and irrelevant on datasets where they are not. This is the main positive finding, and it comes with a sharp boundary.
2. **Negative result: random features already provide the useful nonlinearity.** With the same readout and feature count, classical random Fourier features match or beat the simulated reservoir on every task. At 4–10 atoms, then, nothing here requires a quantum device. A reservoir would need to produce correlations that are expensive to reproduce classically, which means larger arrays and two-dimensional geometries.
3. **Shot accounting changes the comparison with gate-based quantum kernels.** The kernel needs far fewer shots per circuit (each entry is one probability), but it needs O(N²) circuits. At the modest 200-sample training sets used here, the reservoir is already cheaper in total shots, and the gap grows with dataset size.
4. **Long evolution times hurt.** Large detunings and long times scramble the phases, so the features lose smooth dependence on the input. Short quenches (T ≈ 1–3 / Ω) are both better and cheaper on hardware, because they reduce exposure to decoherence.

## Limitations

- **Simulation only.** The model is an ideal one-dimensional chain of 4–10 atoms with no decoherence, laser phase noise, position disorder or atom loss. Readout error is symmetric, whereas real Rydberg detection is asymmetric.
- **Input dimension equals atom count.** The data are compressed by principal component analysis to *n* components. Larger arrays therefore also change the input, so the size trend mixes physics with preprocessing.
- **Small, curated tasks.** One of the four tasks is synthetic and constructed to defeat linear detectors. Its gains should not be read as typical of real data.
- **No hyperparameter tuning of any method on anomalies.** The ν = 0.1 one-class SVM setting and the reservoir defaults were fixed in advance. Tuning could change the rankings.
- **Statistics.** E2 and E3 use 3 seeds. The shot-budget crossing points in E4 come from a coarse shot grid (factor ≈ 3), and the kernel curve is not monotone between 100 and 300 shots.
- **Runtime over plan.** The full run took 1,518 s (≈ 25 min), more than the planned 15 min. The first pass was stopped by a process time limit during E4, which was then completed with `--resume` (`results/run_meta.json`).

## Future work

- **Hardware realism.** Add asymmetric detection errors, shot-to-shot atom-position disorder and laser dephasing via Lindblad or trajectory simulation, and compare with a matrix-product-state or tensor-network emulator at 20–50 atoms.
- **Native geometry.** Use two-dimensional and graph-shaped layouts with global drive plus local detuning maps. This is where classical simulation of the readout correlations becomes expensive, which is the regime in which a reservoir could beat random features.
- **Combinatorial readout.** Treat feature or snapshot selection as a size-constrained subset problem, in the spirit of ensemble pruning (Zhang et al., 2027). Such a problem can itself be encoded as an independent-set problem on the array.
- **Actual device runs.** The pipeline needs only bitstrings, so the sampler in `reservoir.py` can be replaced by hardware shots without changing the detector.

## Reproducibility

```bash
pip install -r requirements.txt          # CPU is enough; CUDA is used if available
pip install -e . --no-deps
pytest -q                                # 6 tests, ~40 s on CPU
python experiments/run_all.py --quick    # smoke run, ~20 s
python experiments/run_all.py            # full study; add --resume to skip finished experiments
python experiments/analyze.py            # rebuild tables and figures from results/*.csv
```

- **Hardware used:** Windows 11, Python 3.11.9, NVIDIA RTX 5050 Laptop GPU (complex64 time evolution) and 6 CPU threads.
- **Measured stage times:** E1 609 s, E2 776 s, E3 79 s, E4 54 s.
- **Determinism:** all randomness is seeded (splits, random features, shot sampling). GPU float32 simulation agrees with exact propagation to within 3 × 10⁻⁵ in probability (unit-test tolerance 2 × 10⁻⁴).

## Related work by the author

- [rydberg-mis-shot-cost-tier-routing](https://github.com/pradeepdegalaroyal/rydberg-mis-shot-cost-tier-routing) studies the shot cost of Rydberg analog sweeps for maximum independent set. The present project uses the same platform for learning rather than optimisation.
- [shot-budget-nystrom-quantum-kernel-noise-floor](https://github.com/pradeepdegalaroyal/shot-budget-nystrom-quantum-kernel-noise-floor) gives a shot-charged analysis of fidelity quantum kernels, the baseline family used here.

## Project structure

```
src/rydberg_reservoir_ad/   datasets.py, reservoir.py, quantum_kernel.py, detectors.py, pipeline.py
experiments/                run_all.py (E1-E4), analyze.py (tables + figures)
tests/                      test_core.py (simulator vs expm, Qiskit kernel match, pipeline)
results/                    raw and summary CSV / JSON
figures/                    fig1-fig4 (200 dpi)
docs/                       RESEARCH_GAP.md, METHOD.md, architecture.json
```

## Citation

```bibtex
@software{chenchupradeep2026rydbergreservoir,
  author  = {Chenchupradeep, Degala},
  title   = {Rydberg-Array Quantum Reservoir Features for One-Class Anomaly Detection: An Ablated, Shot-Accounted Simulation Benchmark},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/pradeepdegalaroyal/rydberg-reservoir-one-class-anomaly-shot-budget},
  license = {MIT}
}
```

MIT license (`LICENSE`). Citation metadata is in [`CITATION.cff`](CITATION.cff).
