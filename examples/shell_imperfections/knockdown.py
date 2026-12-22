"""Knockdown kappa_d = p_max/p_c against the dimple amplitude deltā = delta/t (Lee et al. 2016).

    gauss  : Lee's Gaussian dimple (Eq. 2) on eta = R/t, for the given lambda values (Eq. 3);
    fig5   : the Fig. 5 shell (eta = 100, beta0 = 8.83 deg) at deltā = 0.01, 0.03, 0.1, 0.3, 1;
    molds  : eta = 108 with the three dimple shapes read from Fig. 3b (results/lee_data.npz);
    perfect: the perfect shell's first axisymmetric loss of stability (index bisection).

Each row: deltā, kappa, pole deflection at the fold w̄, largest membrane strain there, steps, wall
time. Run from the repository root, for example

    PYTHONPATH=src python examples/shell_imperfections/knockdown.py gauss 1.5 2.5 --eta 100 --N 800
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
import dome  # noqa: E402  (tools of examples/probing_spherical_shell; branch puts them on the path)

RES = HERE / "results"
DBARS = [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
DBARS_MOLD = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
HEADER = ("# deltā kappa(largest p on the path, w̄ <= 15) w̄_at_kappa kappa_first_max w̄_first n_max "
          "strain_at_kappa steps wall_s w̄_end p_end/p_c")


def _row(dbar, r):
    return (f"{dbar:.4f} {r['kappa']:.7f} {r['wbar_fold']:.5f} {r['kappa_first']:.7f} {r['wbar_first']:.5f} "
            f"{r['n_max']} {r['strain_fold']:.5f} {r['steps']} {r['wall']:.1f} {r['wbar_end']:.3f} {r['p_end']:.5f}")


def run_gauss(lams, eta, N, dbars=DBARS):
    for lam in lams:
        b0 = pd.beta0_of(lam, eta)
        lines = [f"# Gaussian dimple, eta = {eta:g}, lambda = {lam:g} (beta0 = {np.rad2deg(b0):.4f} deg), N = {N}",
                 HEADER]
        for d in dbars:
            r = branch.knockdown(pd.make_gaussian_shell(N, eta, d, b0))
            lines.append(_row(d, r))
            print(f"lambda={lam} " + lines[-1], flush=True)
        (RES / f"knockdown_gauss_eta{eta:g}_lam{lam:g}.txt").write_text("\n".join(lines) + "\n")


def run_fig5(N, dbars=(0.01, 0.03, 0.1, 0.3, 1.0)):
    b0 = np.deg2rad(8.83)
    lines = [f"# Fig. 5 shell: eta = 100, Gaussian beta0 = 8.83 deg (lambda = {pd.lam_of(b0, 100.0):.4f}), N = {N}",
             HEADER]
    for d in dbars:
        r = branch.knockdown(pd.make_gaussian_shell(N, 100.0, d, b0))
        lines.append(_row(d, r))
        print(lines[-1], flush=True)
    (RES / "knockdown_fig5.txt").write_text("\n".join(lines) + "\n")


def run_molds(N, eta=108.0, dbars=DBARS_MOLD):
    data = np.load(RES / "lee_data.npz")
    for t_mold in (585, 975, 1170):
        bt, st = data[f"fig3b_beta_{t_mold}"], data[f"fig3b_shape_{t_mold}"]
        lines = [f"# mold t_mold = {t_mold} um: shape read from Fig. 3b (delta = 207 um), scaled; eta = {eta:g}, N = {N}",
                 HEADER]
        for d in dbars:
            r = branch.knockdown(pd.make_tabulated_shell(N, eta, d, bt, st))
            lines.append(_row(d, r))
            print(f"mold={t_mold} " + lines[-1], flush=True)
        (RES / f"knockdown_mold{t_mold}.txt").write_text("\n".join(lines) + "\n")


def perfect_index_loss(N, eta):
    """First axisymmetric loss of stability of the perfect clamped hemisphere (bisection on the
    Hessian index along the prebuckled branch), in units of p_c."""
    s = pd.make_gaussian_shell(N, eta, 0.0, 0.1)
    pc = dome.p_classic(s.EB)
    lo, hi = 0.5 * pc, 1.2 * pc
    q = dome.equilibrate(s, lo, steps=25)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        qm = dome.newton_at_pressure(s, q, mid, gtol=dome.gtol_of(s, mid))[0]
        if qm is None:
            hi = mid
            continue
        idx, _ = dome.stability(s, qm, mid)
        if idx == 0:
            q, lo = qm, mid
        else:
            hi = mid
    return lo / pc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gauss", "fig5", "molds", "perfect"])
    ap.add_argument("lams", nargs="*", type=float)
    ap.add_argument("--eta", type=float, default=100.0)
    ap.add_argument("--N", type=int, default=800)
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "gauss":
        run_gauss(a.lams, a.eta, a.N)
    elif a.mode == "fig5":
        run_fig5(a.N)
    elif a.mode == "molds":
        run_molds(a.N)
    else:
        lines = []
        for N in (200, 400, 800):
            k = perfect_index_loss(N, a.eta)
            lines.append(f"N={N} eta={a.eta:g} perfect-shell first index loss p/p_c = {k:.6f}")
            print(lines[-1], flush=True)
        (RES / f"perfect_eta{a.eta:g}.txt").write_text("\n".join(lines) + "\n")
    print(f"total {time.time() - t0:.0f} s", flush=True)
