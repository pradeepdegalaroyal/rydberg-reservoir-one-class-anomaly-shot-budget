"""Reproduce every result and figure: ``python experiments/run_all.py`` (``--quick`` for a smoke run).

Experiments
-----------
E1 main benchmark     4 datasets x atom counts x seeds x 8 methods (exact expectations)
E2 physics heatmap    interaction strength V_nn x evolution time T (reservoir sensitivity)
E3 noise heatmap      shots per circuit x readout bit-flip rate
E4 shot budget        AUROC deficit vs total shots: Rydberg reservoir vs quantum-kernel baseline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from rydberg_reservoir_ad.datasets import DATASETS  # noqa: E402
from rydberg_reservoir_ad.pipeline import (  # noqa: E402
    evaluate_all, prepare, quantum_kernel_auroc, reservoir_auroc, split_probabilities)
from rydberg_reservoir_ad.reservoir import ReservoirConfig  # noqa: E402

torch.set_num_threads(6)
RES, FIG = ROOT / "results", ROOT / "figures"


def e1_main(datasets, sizes, seeds) -> pd.DataFrame:
    rows = []
    for d in datasets:
        for n in sizes:
            for s in seeds:
                r = evaluate_all(d, n, s)
                rows += [dict(dataset=d, n_atoms=n, seed=s, method=k, auroc=v) for k, v in r.items()]
            print(f"  E1 {d} n={n} done", flush=True)
    return pd.DataFrame(rows)


def e2_physics(datasets, n, seeds, v_grid, t_grid) -> pd.DataFrame:
    rows = []
    for d in datasets:
        for s in seeds:
            p = prepare(d, n, s)
            for v in v_grid:
                for t in t_grid:
                    cfg = ReservoirConfig(n_atoms=n, v_nn=v, times=(t / 3, 2 * t / 3, t))
                    rows.append(dict(dataset=d, seed=s, v_nn=v, t_max=t, auroc=reservoir_auroc(p, cfg)))
        print(f"  E2 {d} done", flush=True)
    return pd.DataFrame(rows)


def e3_noise(datasets, n, seeds, shots_grid, eps_grid) -> pd.DataFrame:
    rows = []
    for d in datasets:
        for s in seeds:
            p = prepare(d, n, s)
            cfg = ReservoirConfig(n_atoms=n)
            probs = split_probabilities(p, cfg)
            exact = reservoir_auroc(p, cfg, probs=probs)
            for sh in shots_grid:
                for e in eps_grid:
                    a = reservoir_auroc(p, cfg, shots=sh, readout_eps=e, seed=s, probs=probs)
                    rows.append(dict(dataset=d, seed=s, shots=sh, readout_eps=e, auroc=a, auroc_exact=exact))
        print(f"  E3 {d} done", flush=True)
    return pd.DataFrame(rows)


def e4_budget(datasets, n, seeds, shots_grid) -> pd.DataFrame:
    rows = []
    for d in datasets:
        for s in seeds:
            p = prepare(d, n, s)
            cfg = ReservoirConfig(n_atoms=n)
            probs = split_probabilities(p, cfg)
            ntr, nte = len(p.z_train), len(p.z_test)
            r_exact = reservoir_auroc(p, cfg, probs=probs)
            q_exact, _ = quantum_kernel_auroc(p)
            circ_r = (ntr + nte) * len(cfg.times)
            circ_q = ntr * (ntr - 1) // 2 + nte * ntr
            for sh in shots_grid:
                rows.append(dict(dataset=d, seed=s, method="rydberg_reservoir", shots_per_circuit=sh,
                                 circuits=circ_r, total_shots=circ_r * sh, auroc_exact=r_exact,
                                 auroc=reservoir_auroc(p, cfg, shots=sh, seed=s, probs=probs)))
                rows.append(dict(dataset=d, seed=s, method="quantum_kernel_ocsvm", shots_per_circuit=sh,
                                 circuits=circ_q, total_shots=circ_q * sh, auroc_exact=q_exact,
                                 auroc=quantum_kernel_auroc(p, shots=sh, seed=s)[0]))
        print(f"  E4 {d} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="< 1 minute smoke run (CPU-friendly)")
    ap.add_argument("--resume", action="store_true", help="skip experiments whose result CSV already exists")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    t0 = time.time()
    if args.quick:
        ds, seeds = ("manifold",), (0,)
        cfg = dict(e1=dict(sizes=(4,)), e2=dict(n=4, v=(0.0, 2.0), t=(1.5, 3.0)),
                   e3=dict(n=4, shots=(100, 1000), eps=(0.0, 0.05)), e4=dict(n=4, shots=(30, 300)))
        tag = "_quick"
    else:
        ds, seeds = DATASETS, (0, 1, 2, 3, 4)
        cfg = dict(e1=dict(sizes=(4, 6, 8, 10)), e2=dict(n=6, v=(0.0, 0.5, 1.0, 2.0, 4.0, 8.0),
                                                        t=(0.75, 1.5, 3.0, 6.0, 12.0)),
                   e3=dict(n=8, shots=(30, 100, 300, 1000, 3000, 10000), eps=(0.0, 0.01, 0.03, 0.05, 0.1)),
                   e4=dict(n=6, shots=(10, 30, 100, 300, 1000, 3000, 10000)))
        tag = ""
    timings: dict[str, float] = {}
    jobs = [
        ("e1", f"e1_main{tag}.csv", lambda: e1_main(ds, cfg["e1"]["sizes"], seeds)),
        ("e2", f"e2_physics_heatmap{tag}.csv",
         lambda: e2_physics(ds, cfg["e2"]["n"], seeds[:3], cfg["e2"]["v"], cfg["e2"]["t"])),
        ("e3", f"e3_noise_heatmap{tag}.csv",
         lambda: e3_noise(ds, cfg["e3"]["n"], seeds[:3], cfg["e3"]["shots"], cfg["e3"]["eps"])),
        ("e4", f"e4_shot_budget{tag}.csv", lambda: e4_budget(ds, cfg["e4"]["n"], seeds, cfg["e4"]["shots"])),
    ]
    for name, fname, job in jobs:
        if args.resume and (RES / fname).exists():
            print(f"  {name}: {fname} exists, skipped (--resume)", flush=True)
            continue
        t = time.time()
        job().to_csv(RES / fname, index=False)
        timings[f"{name}_s"] = time.time() - t
    meta = dict(timings=timings, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                reservoir_defaults=ReservoirConfig().__dict__, quick=args.quick)
    meta_path = RES / f"run_meta{tag}.json"
    if args.resume and meta_path.exists():
        old = json.loads(meta_path.read_text())
        meta["timings"] = {**old.get("timings", {}), **timings}
        meta["note"] = old.get("note", "")
    meta["timings"]["total_s"] = sum(v for k, v in meta["timings"].items() if k != "total_s" and v)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))

    from analyze import analyze  # noqa: E402  (local module in experiments/)
    analyze(tag)
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
