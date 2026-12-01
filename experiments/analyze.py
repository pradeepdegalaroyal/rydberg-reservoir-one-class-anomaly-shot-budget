"""Turn raw result CSVs into summary tables (results/*.csv, results/summary*.json) and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

# Okabe-Ito colour-blind-safe palette
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
STYLE = {
    "rydberg_reservoir": (OI["vermillion"], "-", "o", "Rydberg reservoir (proposed)"),
    "ablation_no_interaction": (OI["orange"], "--", "s", "Ablation: no interaction"),
    "ablation_density_only": (OI["yellow"], ":", "^", "Ablation: densities only"),
    "random_fourier": (OI["sky"], "-", "D", "Random Fourier features"),
    "raw_mahalanobis": (OI["black"], "-.", "v", "Raw Mahalanobis"),
    "raw_ocsvm_rbf": (OI["green"], "-", "P", "Raw RBF one-class SVM"),
    "isolation_forest": (OI["purple"], "-", "X", "Isolation forest"),
    "quantum_kernel_ocsvm": (OI["blue"], "-", "*", "ZZ quantum kernel OC-SVM"),
}
CLASSICAL = ("random_fourier", "raw_mahalanobis", "raw_ocsvm_rbf", "isolation_forest")
DS_TITLE = {"breast_cancer": "Breast cancer", "digits": "Digits (0 vs rest)", "wine": "Wine (class 1)",
            "manifold": "Synthetic curved manifold"}


def _ms(x: pd.Series) -> str:
    return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0.0:.3f}"


def analyze(tag: str = "") -> dict:
    summary: dict = {}
    # ---------------- E1 ----------------
    e1 = pd.read_csv(RES / f"e1_main{tag}.csv")
    g = e1.groupby(["dataset", "n_atoms", "method"])["auroc"].agg(["mean", "std", "count"]).reset_index()
    g.to_csv(RES / f"e1_summary{tag}.csv", index=False)
    # dataset-averaged, per seed, then mean/std over seeds
    avg = e1.groupby(["n_atoms", "method", "seed"])["auroc"].mean().reset_index()
    tab = avg.groupby(["n_atoms", "method"])["auroc"].agg(["mean", "std"]).reset_index()
    tab.to_csv(RES / f"e1_dataset_mean{tag}.csv", index=False)
    piv = e1.pivot_table(index=["dataset", "n_atoms", "seed"], columns="method", values="auroc")
    diffs = pd.DataFrame({
        "reservoir_minus_no_interaction": piv["rydberg_reservoir"] - piv["ablation_no_interaction"],
        "reservoir_minus_density_only": piv["rydberg_reservoir"] - piv["ablation_density_only"],
        "reservoir_minus_best_classical": piv["rydberg_reservoir"] - piv[list(CLASSICAL)].max(axis=1),
        "reservoir_minus_quantum_kernel": piv["rydberg_reservoir"] - piv["quantum_kernel_ocsvm"],
    }).reset_index()
    diffs.to_csv(RES / f"e1_paired_differences{tag}.csv", index=False)
    dsum = diffs.groupby(["dataset", "n_atoms"]).agg(["mean", "std"])
    dsum.columns = ["_".join(c) for c in dsum.columns]
    dsum = dsum.drop(columns=[c for c in dsum.columns if c.startswith("seed")]).reset_index()
    dsum.to_csv(RES / f"e1_paired_differences_summary{tag}.csv", index=False)
    summary["e1_dataset_mean"] = {f"n={int(r.n_atoms)}|{r.method}": [round(r["mean"], 4), round(r["std"], 4)]
                                  for _, r in tab.iterrows()}
    summary["e1_paired_overall"] = {c: [round(diffs[c].mean(), 4), round(diffs[c].std(ddof=1), 4)]
                                    for c in diffs.columns if c.startswith("reservoir")}
    summary["e1_wins_vs_no_interaction"] = int((diffs["reservoir_minus_no_interaction"] > 0).sum())
    summary["e1_cells"] = int(len(diffs))

    sizes = sorted(e1.n_atoms.unique())
    dsets = list(e1.dataset.unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(4.0 * len(dsets), 3.9), sharex=True, sharey=True, squeeze=False)
    for ax, d in zip(axes[0], dsets):
        for m, (c, ls, mk, lab) in STYLE.items():
            sub = g[(g.dataset == d) & (g.method == m)].sort_values("n_atoms")
            ax.errorbar(sub.n_atoms, sub["mean"], yerr=sub["std"].fillna(0), color=c, ls=ls, marker=mk,
                        ms=5, capsize=2, lw=1.8 if m == "rydberg_reservoir" else 1.1, label=lab)
        ax.set_title(DS_TITLE.get(d, d))
        ax.set_xlabel("Atoms / qubits = input dimension")
        ax.set_xticks(sizes)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Test AUROC (mean ± std over seeds)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("One-class detection quality vs array size (exact expectations)", fontsize=12)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(FIG / f"fig1_small_multiples_auroc_vs_atoms{tag}.png", dpi=200)
    plt.close(fig)

    # ---------------- E2 ----------------
    e2 = pd.read_csv(RES / f"e2_physics_heatmap{tag}.csv")
    h2 = e2.groupby(["v_nn", "t_max"])["auroc"].mean().unstack("t_max")
    h2.to_csv(RES / f"e2_heatmap_mean{tag}.csv")
    _heatmap(h2, "Final evolution time T (units of 1/Rabi frequency)",
             "Nearest-neighbour interaction V (units of Rabi frequency)",
             "Reservoir AUROC vs interaction and evolution time\n(mean over datasets and seeds, 6 atoms)",
             FIG / f"fig2_heatmap_interaction_time{tag}.png", fmt="{:.3f}")
    summary["e2_best"] = dict(zip(["v_nn", "t_max"], [float(v) for v in h2.stack().idxmax()]))
    summary["e2_best_auroc"] = round(float(h2.stack().max()), 4)
    summary["e2_v0_row_max"] = round(float(h2.loc[0.0].max()), 4)
    summary["e2_default_like"] = round(float(h2.loc[2.0, 3.0]), 4) if (2.0 in h2.index and 3.0 in h2.columns) else None

    # ---------------- E3 ----------------
    e3 = pd.read_csv(RES / f"e3_noise_heatmap{tag}.csv")
    e3["deficit"] = e3.auroc_exact - e3.auroc
    h3 = e3.groupby(["shots", "readout_eps"])["auroc"].mean().unstack("readout_eps")
    h3.to_csv(RES / f"e3_heatmap_mean{tag}.csv")
    _heatmap(h3, "Readout bit-flip probability per atom", "Shots per circuit",
             "Reservoir AUROC under shot and readout noise\n(mean over datasets and seeds, 8 atoms)",
             FIG / f"fig3_heatmap_shots_readout{tag}.png", fmt="{:.3f}")
    summary["e3_exact_mean"] = round(float(e3.groupby(["dataset", "seed"]).auroc_exact.first().mean()), 4)
    summary["e3_table"] = {f"shots={int(s)}|eps={e}": round(float(v), 4) for (s, e), v in h3.stack().items()}

    # ---------------- E4 ----------------
    e4 = pd.read_csv(RES / f"e4_shot_budget{tag}.csv")
    e4["deficit"] = e4.auroc_exact - e4.auroc
    s4 = e4.groupby(["method", "shots_per_circuit"]).agg(
        total_shots=("total_shots", "mean"), deficit_mean=("deficit", "mean"), deficit_std=("deficit", "std"),
        auroc_mean=("auroc", "mean"), auroc_exact=("auroc_exact", "mean")).reset_index()
    fits = {}
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for m in ("rydberg_reservoir", "quantum_kernel_ocsvm"):
        sub = s4[s4.method == m].sort_values("total_shots")
        c, _, mk, lab = STYLE[m]
        pos = sub.deficit_mean > 0
        if (~pos).any():
            ax.scatter(sub.total_shots[~pos], np.full((~pos).sum(), 1.2e-4), marker="v", color=c,
                       facecolors="none", s=40, label=f"{lab}: deficit <= 0 (drawn at floor)")
        sub = sub[pos]
        y = sub.deficit_mean
        ax.errorbar(sub.total_shots, y, yerr=sub.deficit_std.fillna(0) / np.sqrt(e4.seed.nunique() * e4.dataset.nunique()),
                    color=c, marker=mk, ls="none", ms=7, capsize=2, label=lab)
        ok = sub.deficit_mean > 2e-3
        if ok.sum() >= 2:
            k, b = np.polyfit(np.log10(sub.total_shots[ok]), np.log10(sub.deficit_mean[ok]), 1)
            xs = np.logspace(np.log10(sub.total_shots[ok].min()), np.log10(sub.total_shots[ok].max()), 20)
            ax.plot(xs, 10 ** (b + k * np.log10(xs)), color=c, lw=1.5)
            xm = xs[len(xs) // 2]
            off = 0.45 if m == "rydberg_reservoir" else 2.4
            ax.text(xm, 10 ** (b + k * np.log10(xm)) * off, f"fitted slope {k:.2f}",
                    color=c, fontsize=10, ha="right" if m == "rydberg_reservoir" else "left",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            fits[m] = dict(slope=round(float(k), 3), n_points=int(ok.sum()))
        sub = s4[s4.method == m].sort_values("total_shots")
        within = sub[sub.deficit_mean <= 0.01]
        fits.setdefault(m, {})["min_total_shots_within_0.01"] = (float(within.total_shots.min())
                                                                  if len(within) else None)
        fits[m]["min_shots_per_circuit_within_0.01"] = (int(within.shots_per_circuit.min()) if len(within) else None)
        fits[m]["circuits"] = float(sub.total_shots.iloc[0] / sub.shots_per_circuit.iloc[0])
    ax.set_xscale("log")
    ax.axhline(0.01, color="0.4", ls=":", lw=1)
    ax.text(1.2e4, 0.0112, "0.01 AUROC tolerance", color="0.3", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("Total shots for train + test (count)")
    ax.set_ylabel("AUROC deficit vs exact expectations\n(mean, error bar = standard error)")
    ax.set_title("Shot cost of quantum features\n(6 qubits, mean over 4 datasets x 5 seeds)", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / f"fig4_loglog_shot_budget{tag}.png", dpi=200)
    plt.close(fig)
    s4.to_csv(RES / f"e4_summary{tag}.csv", index=False)
    summary["e4_fits"] = fits
    (RES / f"summary{tag}.json").write_text(json.dumps(summary, indent=2))
    return summary


def _heatmap(h: pd.DataFrame, xlabel: str, ylabel: str, title: str, path: Path, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    im = ax.imshow(h.values, cmap="cividis", aspect="auto", origin="lower")
    ax.set_xticks(range(h.shape[1]), [f"{c:g}" for c in h.columns])
    ax.set_yticks(range(h.shape[0]), [f"{r:g}" for r in h.index])
    lo, hi = np.nanmin(h.values), np.nanmax(h.values)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v < lo + 0.5 * (hi - lo) else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, label="Test AUROC")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    print(json.dumps(analyze(sys.argv[1] if len(sys.argv) > 1 else ""), indent=2))
