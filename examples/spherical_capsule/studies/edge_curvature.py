"""The radius of curvature at the rim of the dimple against the bending stiffness (Fig. 11, Eq. 37, Table II).

For each reduced volume v = 0.9, 0.8, 0.75, 0.67, 0.5 the one-dimple state (lower part of branch 2) is followed in
E_B~ = E_B/(E H0 R0^2) at fixed volume (Newton's method on the constraint at each step, steps of 0.02 in log10 E_B~,
halved near the end of the branch). The minimal radius of curvature is 1/kappa_edge = 1/max kappa_s, with kappa_s
the turning angle at a node over the mean length of its two segments, and the maximum taken at the vertex of the
parabola through the largest nodal value and its two neighbours. Fits of 1/kappa_edge = c (1 - v)^(-1/4) R0
E_B~^b by least squares in log-log over E_B~ from the paper's smallest value (1.5e-5, read from the dots of
Fig. 11) to 0.004, and over other ranges to show how the fit moves.

    python studies/edge_curvature.py            # N = 800 and N = 400 (about 5 minutes)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from reconfig.models.axisym_shell import AxisymShell  # noqa: E402
from reconfig.volume_control import constrained_newton  # noqa: E402

VOLUMES = (0.9, 0.8, 0.75, 0.67, 0.5)
EB_MIN = 1.49e-5          # below the smallest E_B~ of the dots of Fig. 11, 1.496e-5 (paper_readings.toml, fig11)
EB_FIT_MAX = 0.004        # Eq. 37 and Table II: fits for E_B~ <= 0.004
RANGES = {"paper range 1.5e-5 to 0.004": (1.496e-5, 0.004), "1e-4 to 0.004": (1e-4, 0.004),
          "1.5e-5 to 0.001": (1.496e-5, 0.001), "1.5e-5 to 0.002": (1.496e-5, 0.002), "3e-5 to 0.003": (3e-5, 0.003)}


def start_state(v, N):
    """One-dimple state at volume v and E_B~ = 0.001, from a smooth random start at N = 200, moved to N."""
    from capsule import random_smooth_start, scaled_rest, sphere_at_volume, stationary_at_volume, transfer
    s0 = AxisymShell(200, 1e-3)
    try:
        qs, _ = sphere_at_volume(s0, v * s0.V0)
    except RuntimeError:
        qs = scaled_rest(s0, v ** (1 / 3))
    res = stationary_at_volume(s0, random_smooth_start(s0, qs, 0.05, 0), v * s0.V0, mode="min", gtol=1e-10)
    s = AxisymShell(N, 1e-3)
    q0 = transfer(s0, res["q"], s)
    q, p, *_ = constrained_newton(s, q0, res["p"], v * s.V0, gtol=1e-10 * (N / 200) ** 2, max_iter=40)
    return s, q, p


def sweep(s, q, p, v, direction, lo=EB_MIN, hi=0.05, step=0.02):
    from capsule import inverted_regions
    rows = []
    x = np.log10(s.EB)
    gtol = 1e-10 * max(1.0, (s.N / 200) ** 2)
    h = step
    while True:
        xn = x + direction * h
        if direction < 0 and xn < np.log10(lo) - 1e-9:
            xn = np.log10(lo)
        s.EB = 10 ** xn
        try:
            # the round-off of the forces grows with N^2 and with the bending stiffness
            qn, pn, *_ = constrained_newton(s, q, p, v * s.V0, gtol=gtol * max(1.0, s.EB / 1e-3), max_iter=25)
            runs = inverted_regions(s, qn)
            # the dimple at the south pole must persist; below E_B~ ~ 3e-5 a small second region of reversed
            # curvature appears just outside the rim, continuously (not a change of branch)
            if not runs or runs[0][0] != 0 or runs[0][1] > s.N // 2:
                raise RuntimeError("left the one-dimple branch")
        except RuntimeError:
            h *= 0.5
            if h < 1e-4:
                s.EB = 10 ** x
                return rows, dict(end_log10_EB=x, reason="no convergence: end of the branch at this volume")
            continue
        q, p, x = qn, pn, xn
        ec = s.edge_curvature(q)
        rows.append(dict(EB=s.EB, inv_kappa=1.0 / ec["kappa_fit"], inv_kappa_node=1.0 / ec["kappa_node"],
                         s0_edge=ec["s0_fit"], F=float(s.energy(q)), p=pn, regions=len(runs)))
        if direction < 0 and xn <= np.log10(lo) + 1e-9:
            return rows, dict(end_log10_EB=x, reason="reached the smallest E_B~ of Fig. 11")
        if direction > 0 and xn >= np.log10(hi):
            return rows, dict(end_log10_EB=x, reason="upper end")


def fit(rows, v, lo, hi):
    E = np.array([r["EB"] for r in rows])
    y = np.array([r["inv_kappa"] for r in rows])
    m = (E >= lo * (1 - 1e-9)) & (E <= hi * (1 + 1e-9))
    b, a = np.polyfit(np.log10(E[m]), np.log10(y[m]), 1)
    return dict(c=float(10 ** a * (1 - v) ** 0.25), b=float(b), prefactor=float(10 ** a), points=int(m.sum()),
                max_log_residual=float(np.max(np.abs(np.log10(y[m]) - (a + b * np.log10(E[m]))))))


def run(N):
    out = dict(N=N, volumes={})
    for v in VOLUMES:
        t0 = time.time()
        s, q, p = start_state(v, N)
        down, end_d = sweep(s, q.copy(), p, v, -1)
        s.EB = 1e-3
        ec = s.edge_curvature(q)
        mid = [dict(EB=1e-3, inv_kappa=1 / ec["kappa_fit"], inv_kappa_node=1 / ec["kappa_node"], s0_edge=ec["s0_fit"],
                    F=float(s.energy(q)), p=p)]
        up, end_u = sweep(s, q.copy(), p, v, +1)
        rows = down[::-1] + mid + up
        fits = {name: fit(rows, v, lo, hi) for name, (lo, hi) in RANGES.items()}
        out["volumes"][f"{v:g}"] = dict(rows=rows, end_small=end_d, end_large=end_u, fits=fits, seconds=time.time() - t0)
        f = fits["paper range 1.5e-5 to 0.004"]
        print(f"N {N} v {v}: {len(rows)} states, E_B~ {rows[0]['EB']:.3g} to {rows[-1]['EB']:.4g} ({end_u['reason']}); "
              f"c = {f['c']:.4f}, b = {f['b']:.4f}; {time.time() - t0:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    Ns = [int(x) for x in sys.argv[1:]] or [800, 400]
    res = {}
    for N in Ns:
        res[str(N)] = run(N)
    (HERE / "results").mkdir(exist_ok=True)
    f = HERE / "results" / "edge_curvature.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(res)
    f.write_text(json.dumps(old))
