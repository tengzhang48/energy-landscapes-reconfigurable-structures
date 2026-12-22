"""Equilibrium branches of the Fig. 5 shell of Lee et al. 2016 (eta = 100, Gaussian beta0 = 8.83 deg) at
deltā = 0.03, 0.1, 0.3, 1, followed from the rest state through the fold to a pole deflection of
w/t = 10.5, for the comparison with Lee's Fig. 5b descending branches (check T4 in compare.py).
Writes results/branch_fig5_dbar{d}.npz (w̄, p/p_c, V along the branch). Run from the repository root:

    PYTHONPATH=src python examples/shell_imperfections/branches.py [--N 800]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_dome as pd  # noqa: E402
import branch  # noqa: E402
import dome  # noqa: E402  (tools of examples/probing_spherical_shell)

RES = HERE / "results"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=800)
    a = ap.parse_args()
    for d in (0.03, 0.1, 0.3, 1.0):
        t0 = time.time()
        s = pd.make_gaussian_shell(a.N, 100.0, d, np.deg2rad(8.83))
        pc = dome.p_classic(s.EB)
        # follow until w̄ > 10.5 (the stop on p is set out of reach: p < 0.05 p_max)
        path, scale = branch.follow(s, ds=0.002, ds_max=0.01, p_drop=0.95, wbar_max=10.5)
        wb = np.array([branch.wbar(s, q) for q in path.q])
        np.savez(RES / f"branch_fig5_dbar{d:g}.npz", branch_wbar=wb, branch_p=path.p / pc, branch_V=path.V,
                 N=a.N)
        print(f"deltā={d:g}: {len(wb)} points, w̄ up to {wb.max():.2f}, p/p_c at end {path.p[-1] / pc:.4f}, "
              f"{path.curve.message}, {time.time() - t0:.0f} s", flush=True)
