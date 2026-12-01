"""Rydberg-array quantum reservoir features for one-class anomaly detection.

Modules
-------
datasets        One-class benchmark tasks (normal-only training, labelled test).
reservoir       Neutral-atom (Rydberg) reservoir simulator, readout features, shot and readout noise.
quantum_kernel  Fidelity quantum kernel with the ZZ feature map (standard quantum baseline).
detectors       Classical feature maps and one-class detectors.
pipeline        End-to-end evaluation of one (dataset, size, seed, method) cell.
"""

__version__ = "0.1.0"
