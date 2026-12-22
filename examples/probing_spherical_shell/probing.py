"""Part 1: probe force-displacement curves of the imperfect shell at the paper's eleven pressures,
the maximum force curve F_max(p), the paper's cubic extrapolation of the knockdown, and the
zero-crossing indentations. Results in examples/probing_spherical_shell/results/."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from reconfig.models.axisym_shell_clamped import ClampedDomeShell  # noqa: E402
import dome  # noqa: E402

R_OVER_H = 78.0
DELTA_H = 0.4
BETA0 = np.deg2rad(11.7)
P_BAR = [0.0, 0.04, 0.08, 0.12, 0.15, 0.19, 0.23, 0.26, 0.31, 0.34, 0.38]
XI_BAR_END = 8.0


def make_shell(N, EB=None, imperfect=True):
    EB = 1.0 / (R_OVER_H ** 2 * 9) if EB is None else EB
    kw = dict(delta=DELTA_H / R_OVER_H, beta0=BETA0) if imperfect else {}
    return ClampedDomeShell(N, EB, **kw)


def probe_all(N=200, xi_bar_end=XI_BAR_END, out=HERE / "results" / "probe_curves.npz"):
    """Force-displacement curves at the eleven pressures (imperfect shell)."""
    s = make_shell(N)
    pc = dome.p_classic(s.EB)
    h = 3.0 * np.sqrt(s.EB)
    curves = {}
    q = np.zeros(s.n_free)
    for pb in P_BAR:
        t0 = time.time()
        q_pre = q if pb == 0.0 else dome.equilibrate(s, pb * pc, q0=q, steps=40)
        q = q_pre
        cc = dome.probe_curve(s, q_pre, pb * pc, xi_bar_end * h / np.sqrt(1 - dome.NU ** 2),
                              n=250, dxi0=0.3 * h)
        curves[f"xi_{pb}"] = dome.xi_bar(s, cc["xi"])
        curves[f"F_{pb}"] = dome.F_bar(s, cc["F"])
        curves[f"q_{pb}"] = cc["q"][-1] if len(cc["q"]) else np.zeros(0)
        print(f"p_bar={pb}: {len(cc['xi'])} pts, F_bar_max={dome.F_bar(s, cc['F'].max()):.4f}, "
              f"{time.time()-t0:.0f}s", flush=True)
    if out is not None:
        np.savez(out, **curves)
    return curves


def F_max_curve(curves):
    """(p_bar, F_bar_max, xi_bar at max, xi_bar where F returns to 0)."""
    rows = []
    for pb in P_BAR:
        xi, F = curves[f"xi_{pb}"], curves[f"F_{pb}"]
        if len(xi) < 3:
            continue
        j = int(np.argmax(F))
        row = [pb, float(F[j]), float(xi[j]), np.nan]
        tail = np.nonzero((np.arange(len(F)) > j) & (F <= 0.0))[0]
        if len(tail):
            k = int(tail[0])
            row[3] = float(np.interp(0.0, [F[k], F[k - 1]], [xi[k], xi[k - 1]]))
        rows.append(row)
    return np.array(rows)


def cubic_extrapolation(rows, p_lim=0.36, p_lo=0.08):
    """The paper's knockdown estimate: cubic fit of F_bar_max(p) on p_lo <= p < p_lim, extrapolated
    to F_bar_max = 0. The paper's F_max data start at p_bar ~ 0.085 (Fig. 5b); including p_bar = 0,
    where F_max is limited by the range xi_bar <= 8, the cubic has no zero in (0.3, 0.55)."""
    m = (rows[:, 0] < p_lim) & (rows[:, 0] >= p_lo)
    c = np.polyfit(rows[m, 0], rows[m, 1], 3)
    roots = np.roots(c)
    real = roots[np.abs(roots.imag) < 1e-9].real
    pos = real[(real > 0.2) & (real < 0.6)]
    return float(pos[0]) if len(pos) else np.nan


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    t0 = time.time()
    curves = probe_all(N)
    rows = F_max_curve(curves)
    print("\np_bar  F_bar_max  xi_bar@max  xi_bar@F=0")
    for r in rows:
        print("  ".join((f"{v:9.4f}" if np.isfinite(v) else "     nan") for v in r))
    print(f"\ncubic extrapolation (p<0.36): kappa = {cubic_extrapolation(rows):.4f}")
    print(f"total {time.time()-t0:.0f}s")
