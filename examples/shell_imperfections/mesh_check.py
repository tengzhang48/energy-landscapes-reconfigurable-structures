"""Mesh check in N on one amplitude: p_max/p_c of the Fig. 5 shell of Lee et al. 2016 (eta = 100,
Gaussian beta0 = 8.83 deg) at deltā = 0.3, N = 100 ... 1600, with the Richardson order and estimate;
and the narrowest Gaussian of the sweep (lambda = 1.5) at deltā = 1 as a second case. Writes
results/mesh_check.txt. Run from the repository root:

    PYTHONPATH=src python examples/shell_imperfections/mesh_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_dome as pd  # noqa: E402
import branch  # noqa: E402

CASES = [("Fig. 5 width, beta0 = 8.83 deg, deltā = 0.3", np.deg2rad(8.83), 0.3),
         ("lambda = 1.5 (beta0 = 4.96 deg), deltā = 1", pd.beta0_of(1.5, 100.0), 1.0)]
NS = (100, 200, 400, 800, 1600)

out = ["# p_max/p_c against N (eta = 100); Richardson from the last three N (ratio 2)"]
for name, b0, dbar in CASES:
    vals = []
    out.append(f"## {name}")
    for N in NS:
        r = branch.knockdown(pd.make_gaussian_shell(N, 100.0, dbar, b0))
        vals.append(r["kappa"])
        line = (f"N={N} kappa={r['kappa']:.7f} wbar_fold={r['wbar_fold']:.4f} steps={r['steps']} "
                f"wall={r['wall']:.1f}s strain_fold={r['strain_fold']:.4f}")
        print(line, flush=True)
        out.append(line)
    a, b, c = vals[-3:]
    order = np.log2((b - a) / (c - b))
    rich = c + (c - b) / (2 ** order - 1)
    out.append(f"order={order:.3f} richardson={rich:.7f} "
               + " ".join(f"rel_err_N{N}={(v - rich) / rich:+.2e}" for N, v in zip(NS, vals)))
    print(out[-1], flush=True)
(HERE / "results" / "mesh_check.txt").write_text("\n".join(out) + "\n")
