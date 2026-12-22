"""Quadrature check of the branch energy identity: trapezoid against cubic splines in
Euclidean arc length of the same stored states. Along a branch dE = F ds exactly, so the spline
integral should close the gap if the trapezoid difference is a quadrature error."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent


def works(q, s, F):
    lam = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    trap = float(np.trapezoid(F, s))
    Fs, ss = CubicSpline(lam, F), CubicSpline(lam, s)
    fine = np.linspace(lam[0], lam[-1], 200001)
    spline = float(np.trapezoid(Fs(fine) * ss(fine, 1), fine))
    return trap, spline


def main():
    import sys
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    tag = {0.8: "t6full0p8a0p3", 0.5: "t6full0p5a0p3"}[local]
    branch = {0.8: "actuated_t6full0p8a0p3_ua4_branched_verified.npz",
              0.5: "actuated_t6full0p5a0p3_s30_ua4_branched_verified.npz"}[local]
    label = "0p8" if local == 0.8 else "0p5"
    out = {}
    # A -> S on the verified branch.
    with np.load(HERE / "results" / branch) as b:
        q = np.concatenate([b["x"], b["control"][:, None]], axis=1)
        trap, spline = works(q, b["control"], b["reaction"])
        dE = float(b["energy"][-1] - b["energy"][0])
    out[f"A_to_S_{label}"] = dict(energy_change=dE, trapezoid=trap, spline=spline,
                            trapezoid_minus_energy_percent=100 * (trap - dE) / dE,
                            spline_minus_energy_percent=100 * (spline - dE) / dE)
    # S -> B on the forward continuation, ending at the relaxed zero (B, on the branch).
    d = HERE / "results" / "landscape"
    c = np.load(d / f"continue_forward_{tag}_ua4.npz")
    cj = json.loads((d / f"continue_forward_{tag}_ua4.json").read_text())
    with np.load(d / f"descent_{tag}_ua4_plus.npz") as p:
        q_B = np.array(p["q_end"])
    k = cj["ascending_zero"]["index"]          # first state with F >= 0
    z = np.concatenate([c["z"][:k], q_B[None]])
    s = np.concatenate([c["separation"][:k], [q_B[-1]]])
    F = np.concatenate([c["force"][:k], [0.0]])
    E_B = cj["relaxed_zero"]["energy_Nmm"]
    dE = float(E_B - c["energy"][0])
    trap, spline = works(z, s, F)
    out[f"S_to_B_{label}"] = dict(energy_change=dE, trapezoid=trap, spline=spline,
                            trapezoid_minus_energy_percent=100 * (trap - dE) / abs(dE),
                            spline_minus_energy_percent=100 * (spline - dE) / abs(dE),
                            separation_monotone=bool(np.all(np.diff(s) > 0)),
                            largest_separation_step_mm=float(np.max(np.diff(s))),
                            note="last node is B itself (F = 0 there); B lies on the branch")
    (d / f"quadrature_check_{label}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
