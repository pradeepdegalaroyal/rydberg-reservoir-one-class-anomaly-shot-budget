# Research gap: interaction-driven quantum reservoir features for label-free anomaly detection on neutral-atom arrays

## State of the art (from the supplied literature)

The literature brief for this study has five papers in two roles (three *recent*, two *adjacent*), and no *landmark* or *review* entries. The related-work table therefore lists all five. The guideline of at least ten papers from three roles cannot be met without inventing references, so it is not met here. Abbreviations: quantum machine learning (QML), variational quantum algorithm (VQA), quantum architecture search (QAS), area under the receiver operating characteristic curve (AUROC), neural network (NN), stochastic local operations and classical communication (SLOCC), parity-time (PT), exceptional point (EP), quantum singular value transformation (QSVT).

| Paper | Year | Role | What it does | What it does NOT cover |
|---|---|---|---|---|
| Zhang, Mao & Wang, doi:10.1016/j.asoc.2026.116810 | 2027 | recent | Prunes one-class classifier ensembles for industrial anomaly cleansing without labelled anomalies. It treats pruning as a size-constrained combinatorial problem and solves it with a modified quantum-inspired genetic algorithm. | Runs no quantum hardware or simulation, uses no quantum feature map, and does not count measurement (shot) cost. "Quantum" here refers only to a classical heuristic. |
| Li, Zheng & Zhang, doi:10.15302/frontphys.2027.033201 | 2027 | recent | Classifies multipartite SLOCC entanglement with an NN guided by uncertainty-relation priors, and stresses lower measurement cost and better noise robustness. | Works on quantum *data* rather than classical data, and treats no anomaly or one-class setting. It does not study analog neutral-atom dynamics as a feature generator. |
| Qin et al., doi:10.15302/frontphys.2027.032202 | 2027 | recent | Engineers a PT-symmetric triple-well potential in a coherent atomic gas, finds third-order EPs with enhanced sensitivity, and controls soliton scattering. | Gives no learning or inference task. The atom-based sensitivity it reports is not used as a computational resource. |
| Situ, He & Li, doi:10.15302/frontphys.2027.033301 | 2027 | adjacent | Reviews QAS, i.e. automatic design of VQA circuits, and lists its open challenges, including training cost on near-term devices. | Covers no training-free (reservoir) alternatives and no analog, non-gate-based architectures such as Rydberg arrays. |
| Gao & Yang, doi:10.1016/j.physleta.2026.132341 | 2027 | adjacent | Extracts local eigenpairs by shifted inverse iteration with block encoding and QSVT, using small simulations. | Is a fault-tolerant linear-algebra primitive, far from near-term analog hardware. Has no learning task and no shot budgeting. |

## Where these meet

The recent applied work (Zhang et al., 2027) shows that anomaly detection with **no labelled anomalies** still matters in practice, yet "quantum" there only names a classical heuristic. Li et al. (2027) emphasise that **measurement cost and noise robustness** decide whether a quantum-learning pipeline is useful. The QAS review (Situ et al., 2027) treats variational circuit design and training as a central bottleneck of near-term QML. Programmable neutral-atom (Rydberg) arrays offer a training-free option: a fixed analog quench whose measured bitstring statistics serve as features (a *quantum reservoir*). No paper in the brief tests whether such a reservoir helps **one-class** detection, whether the **Rydberg interaction** (rather than single-atom physics) is what helps, or what the method costs in **shots** compared with the standard gate-based fidelity-kernel baseline.

## Gap

There is no shot-accounted, ablated benchmark of a Rydberg-interaction quantum reservoir as a label-free (one-class) anomaly-detection feature map. Such a benchmark needs fair classical baselines and a standard quantum-kernel baseline.

**Novelty (one sentence).** This study isolates the contribution of the van der Waals interaction in a simulated Rydberg-array reservoir to one-class anomaly detection. It does so with an interaction-off ablation, equal-feature-count classical random features, and a shot-budget comparison against the ZZ fidelity-kernel one-class support vector machine.

## Hypotheses (falsifiable)

- **H1 (interaction matters).** With fixed defaults chosen before testing (nearest-neighbour interaction V = 2 Ω, snapshots at t = 1, 2, 3 / Ω), the interacting reservoir's test AUROC beats the interaction-free ablation (V = 0) by at least **0.02** on average over 4 datasets × 4 array sizes × 5 seeds. *Falsified if* the mean paired difference is below 0.02.
- **H2 (competitiveness).** The reservoir comes within 0.01 AUROC of the best classical baseline on average. *Falsified if* the mean paired gap is below −0.01.
- **H3 (shot cost).** To get within 0.01 AUROC of its own exact-expectation value, the reservoir needs fewer **total** shots than the fidelity-kernel baseline, because its circuit count grows linearly in dataset size while the kernel's grows quadratically. *Falsified if* the kernel reaches the 0.01 tolerance with fewer total shots.

**Success metric.** Test AUROC (mean ± standard deviation over seeds), paired differences per (dataset, size, seed), and total shots needed to come within 0.01 AUROC of the exact value.

**Scale.** All results are classical simulation: 4–10 atoms, exact statevectors, a one-dimensional chain, and an idealised readout-error model. Nothing here is a hardware claim.
