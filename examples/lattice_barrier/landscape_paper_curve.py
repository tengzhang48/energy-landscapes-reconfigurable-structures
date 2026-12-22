"""Barriers of the paper's own FE model from its published F_n-u_n curve.

Along an equilibrium path dE = F ds (pair), so the single-bar area to the first descending zero is
E(S) - E(A) in Table 2's convention and minus the area between the descending and the ascending zero
is E(S) - E(B). Trapezoid in path order on the Fig. 3 (u_a = 4 mm) FE line, as the paper's trapz;
nothing is fitted. Read-only input: verification/holey_lattice/reference_data/Fig3_NudgeTestExpFECompare_Pre4.npz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "verification" / "holey_lattice" / "reference_data" / "Fig3_NudgeTestExpFECompare_Pre4.npz"


def area(u, F, i0, f0, i1, f1):
    """Trapezoid area from fractional index i0 + f0 to i1 + f1 (linear interpolation at the ends)."""
    def at(i, f):
        return u[i] + f * (u[i + 1] - u[i]), F[i] + f * (F[i + 1] - F[i])
    ua, Fa = at(i0, f0)
    ub, Fb = at(i1, f1)
    us = np.concatenate([[ua], u[i0 + 1:i1 + 1], [ub]])
    Fs = np.concatenate([[Fa], F[i0 + 1:i1 + 1], [Fb]])
    return float(np.trapezoid(Fs, us))


def curve_barriers():
    """Barriers, force limit and areas of the paper's FE curve at u_a = 4 mm, as a dict."""
    d = np.load(REF)
    u, F, shear = d["x0"], d["y0"], d["y2"]
    if not (np.allclose(u, d["x2"]) and np.allclose(shear, d["x4"]) and np.allclose(F, d["y4"])):
        raise RuntimeError("Fig. 3 FE lines are not the same points")
    fl = int(np.argmax(F[:200]))
    dl = next(i for i in range(1, len(u) - 1) if u[i] >= u[i - 1] and u[i] >= u[i + 1])
    zeros = [i for i in range(1, len(F) - 1) if F[i] * F[i + 1] <= 0 and F[i] != F[i + 1]]
    down = next(i for i in zeros if F[i] > 0 >= F[i + 1])
    up = next(i for i in zeros if i > down and F[i] < 0 <= F[i + 1])
    fd = F[down] / (F[down] - F[down + 1])
    fu = F[up] / (F[up] - F[up + 1])
    A_fl = float(np.trapezoid(F[:fl + 1], u[:fl + 1]))
    A_dl = float(np.trapezoid(F[:dl + 1], u[:dl + 1]))
    A_zero = area(u, F, 0, 0.0, down, fd)
    A_between = area(u, F, down, fd, up, fu)
    out = dict(
        source=str(REF.relative_to(HERE.parents[1])), points=int(len(u)),
        convention="single-bar area, integral of F_n du_n in path order (Table 2 convention); pair work is twice",
        force_limit=dict(index=fl, u_n_mm=float(u[fl]), F_N=float(F[fl]), shear_mm=float(shear[fl]),
                         area_Nmm=A_fl),
        displacement_limit=dict(index=dl, u_n_mm=float(u[dl]), F_N=float(F[dl]), shear_mm=float(shear[dl]),
                                area_Nmm=A_dl),
        descending_zero=dict(index=down, fraction=float(fd), u_n_mm=float(u[down] + fd * (u[down + 1] - u[down])),
                             shear_mm=float(shear[down] + fd * (shear[down + 1] - shear[down]))),
        ascending_zero=dict(index=up, fraction=float(fu), u_n_mm=float(u[up] + fu * (u[up + 1] - u[up])),
                            shear_mm=float(shear[up] + fu * (shear[up + 1] - shear[up]))),
        barrier_A_to_B_single_bar_Nmm=A_zero, barrier_B_to_A_single_bar_Nmm=-A_between,
        E_B_minus_E_A_single_bar_Nmm=A_zero + A_between,
        barrier_over_force_limit_area=A_zero / A_fl,
        note=("The paper's FE path contains its own descending zero (unloaded saddle) and ascending zero "
              "(stable sheared state, ES1); their areas are the paper-model barriers in its convention."))
    return out


def main():
    out = curve_barriers()
    path = HERE / "results" / "landscape" / "paper_fe_curve_barriers_ua4.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
