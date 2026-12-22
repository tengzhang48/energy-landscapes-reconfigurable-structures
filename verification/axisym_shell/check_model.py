"""Checks of the discretised capsule shell (reconfig.models.axisym_shell) against known answers.

    PYTHONPATH=src python verification/axisym_shell/check_model.py          # all checks (about 2 min)
    PYTHONPATH=src python verification/axisym_shell/check_model.py --quick  # coarse grids only

A. Derivatives: gradient against central differences of the energy, the coloured sparse Hessian against the dense
   JAX Hessian, invariance of the energy under an axial translation.
B. Spherical branch against the closed form. Both strains equal lam - 1 and both bending strains vanish on a
   sphere of radius lam R0, so Eq. 7 gives w = Y (lam - 1)^2 / (1 - nu) and F = 4 pi R0^2 Y (lam - 1)^2 / (1 - nu);
   with V = 4 pi lam^3 R0^3 / 3, p = dF/dV = 2 Y (lam - 1) / ((1 - nu) R0 lam^2), which is Eq. 31 (and Eq. 32
   solved for R). The discrete equilibrium at pressure p is solved by Newton's method and compared with this.
C. Convergence of one dimpled state (branch 2, E_B~ = 0.001, V = 0.8 V0) with the number of segments N.
D. Loss of stability of the sphere: the pressure where the Hessian of F - p V on the discrete spherical branch
   first becomes singular, its mode, against the continuum second variation per Legendre degree (modal.py) and
   against Eq. 35.
E. Bending and stretching together at a pole: two opposite point forces F at the poles of the unpressurised shell.
   For a shallow spherical shell under a point force the deflection under the force is w = F R / (8 sqrt(D Y))
   (shallow-shell equations of E. Reissner, J. Math. Phys. 25, 80 and 279, 1946, doi:10.1002/sapm194625180,
   doi:10.1002/sapm1946251279); derived here from the shallow-shell equation (D k^4 + Y / R^2) w_k = F in Fourier space:
   w(0) = (F / 2 pi) int_0^inf k dk / (D k^4 + Y / R^2) = F R / (8 sqrt(D Y)). Two poles in series: the poles
   approach by delta = 2 w, so F / delta = 4 sqrt(D Y) / R. Valid for a thin shell (the bending length
   l_B = (D R^2 / Y)^(1/4) = R E_B~^(1/4) small against R), small deflection, and poles far apart against l_B.
   With D = E_B and Y = E H0 this is 4 sqrt(E_B~) E H0 for R0 = 1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "examples" / "spherical_capsule"))

import numpy as np
from scipy.sparse.linalg import splu

from reconfig.jax.hessian import count_below
from reconfig.models.axisym_shell import AxisymShell, sphere_branch

from modal import critical_stretch, donnell_pressure


def check_derivatives(N=60, EB=1e-3, seed=0):
    from capsule import random_smooth_start, sphere_at_pressure
    s = AxisymShell(N, EB)
    q = random_smooth_start(s, sphere_at_pressure(s, -0.1), 0.05, seed)
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(s.n_free)
    g = np.asarray(s.grad_energy(q))
    eps = 1e-6
    fd = (float(s.energy(q + eps * d)) - float(s.energy(q - eps * d))) / (2 * eps)
    gv = np.asarray(s.grad_volume(q))
    fdv = (float(s.volume(q + eps * d)) - float(s.volume(q - eps * d))) / (2 * eps)
    H = s.hessian(q, -0.1).toarray()
    Hd = s.hessian_dense(q, -0.1)
    r, z = s.shape(q)
    E1, E2 = s.energy_full(r, z), s.energy_full(r, z + 0.4321)
    return dict(N=N, grad_rel=abs(fd - g @ d) / abs(g @ d), vol_grad_rel=abs(fdv - gv @ d) / abs(gv @ d),
                hess_maxdiff=float(np.abs(H - Hd).max()), hess_max=float(np.abs(Hd).max()),
                translation_rel=abs(E2 - E1) / abs(E1), E_rest=float(s.energy(np.zeros(s.n_free))))


def check_sphere(Ns=(50, 100, 200, 400, 800), EB=1e-3, pressures=(-0.04, -0.08, -0.12)):
    from capsule import sphere_at_pressure
    rows = []
    for N in Ns:
        s = AxisymShell(N, EB)
        for p in pressures:
            q = sphere_at_pressure(s, p)
            cf = sphere_branch(p, s.nu)
            V, F = float(s.volume(q)), float(s.energy(q))
            r, z = s.shape(q)
            rows.append(dict(N=N, p=p, v=V / s.V0, v_closed=cf["V"] / (4 * np.pi / 3), F=F, F_closed=cf["F"],
                             F_over_A=F / s.A0, F_over_A_closed=cf["F"] / (4 * np.pi),
                             rel_err_v=(V / s.V0) / (cf["V"] / (4 * np.pi / 3)) - 1.0,
                             rel_err_F=F / cf["F"] - 1.0, height=float(z[-1] - z[0]), height_closed=2 * cf["R"]))
    return rows


def dimpled_state(s, v, seed=0):
    from capsule import random_smooth_start, sphere_at_volume, stationary_at_volume
    qs, _ = sphere_at_volume(s, v * s.V0)
    return stationary_at_volume(s, random_smooth_start(s, qs, 0.05, seed), v * s.V0, mode="min", gtol=1e-10)


def check_dimple_convergence(Ns=(50, 100, 200, 400, 800), EB=1e-3, v=0.8):
    from capsule import describe, stationary_at_volume, transfer
    from reconfig.volume_control import constrained_newton
    s_ref = AxisymShell(200, EB)
    ref = dimpled_state(s_ref, v)
    rows = []
    for N in Ns:
        s = AxisymShell(N, EB)
        q0 = transfer(s_ref, ref["q"], s)
        q, p, _, it, res = constrained_newton(s, q0, ref["p"], v * s.V0, gtol=1e-10 * max(1.0, (N / 200) ** 2),
                                             max_iter=40)
        ec = s.edge_curvature(q)
        st = stationary_at_volume(s, q, v * s.V0, mode="min", gtol=1e-10 * max(1.0, (N / 200) ** 2), max_iter=5)
        rows.append(dict(N=N, F=float(s.energy(q)), p=p, kappa_edge=ec["kappa_fit"], kappa_edge_node=ec["kappa_node"],
                         s0_edge=ec["s0_fit"], index_v=st["index_v"], shape=describe(s, q),
                         stretch_bend=s.energy_parts(q)))
    for key in ("F", "p", "kappa_edge"):
        x = np.array([r_[key] for r_ in rows])
        for i in range(len(rows) - 2):
            a, b, c = x[i], x[i + 1], x[i + 2]
            rows[i + 2][f"order_{key}"] = float(np.log2(abs(a - b) / abs(b - c))) if b != c else None
            rows[i + 2][f"richardson_{key}"] = float(c + (c - b) / 3.0)
    return rows


def _lowest_crossings(s, EB, p_lo, p_hi, count=2):
    """The pressures where the discrete spherical branch loses stability (branches.sphere_instability)."""
    from branches import sphere_instability
    pc = -4 * np.sqrt(EB)
    res = sphere_instability(s, EB, lo=p_lo / pc, hi=p_hi / pc, count=count)
    return [dict({k: v for k, v in c.items() if k != "q"}, folds=res["folds_over_pcb"]) for c in res["crossings"]]


def check_sphere_stability(Ns=(100, 200, 400, 800), EBs=(1e-3, 1e-2)):
    out = {}
    for EB in EBs:
        pcb = -4 * np.sqrt(EB)
        cont = {l: critical_stretch(l, EB) for l in range(2, 9)}
        cont = {l: c for l, c in cont.items() if c is not None}
        order = sorted(cont.values(), key=lambda c: -c["p"])
        rows = []
        for N in Ns:
            s = AxisymShell(N, EB)
            rows.append(dict(N=N, crossings=_lowest_crossings(s, EB, 1.2 * pcb, 0.9 * pcb, count=2)))
        out[str(EB)] = dict(p_cb=pcb, continuum=[dict(l=c["l"], p=c["p"], p_over_pcb=c["p"] / pcb, v=c["v"],
                                                       donnell_p=-donnell_pressure(c["l"], EB))
                                                  for c in order[:4]], discrete=rows)
    return out


def check_point_load(cases=((1e-3, 800), (1e-4, 800), (1e-5, 1600), (1e-6, 1600)), extra_N=((1e-4, 400), (1e-4, 1600))):
    rows = []
    for EB, N in list(cases) + list(extra_N):
        s = AxisymShell(N, EB)
        H = s.hessian(np.zeros(s.n_free), 0.0)
        f = np.zeros(s.n_free)
        f[-1] = -1.0                          # unit force pushing the north pole down; z_0 = 0 holds the south pole
        dq = splu(H).solve(f)
        delta = -dq[-1]
        k = 1.0 / delta
        k_ref = 4.0 * np.sqrt(EB)
        rows.append(dict(EB=EB, N=N, l_B=EB ** 0.25, l_B_over_h=EB ** 0.25 / s.h, stiffness=k, reissner=k_ref,
                         ratio=k / k_ref))
    return rows


def main(quick=False):
    t0 = time.time()
    out = dict(derivatives=check_derivatives())
    print("A", out["derivatives"])
    out["sphere"] = check_sphere(Ns=(50, 100) if quick else (50, 100, 200, 400, 800))
    for r in out["sphere"]:
        print(f"B N {r['N']:4d} p {r['p']:+.3f}: v {r['v']:.8f} closed {r['v_closed']:.8f} (rel {r['rel_err_v']:+.2e}); "
              f"F {r['F']:.8e} closed {r['F_closed']:.8e} (rel {r['rel_err_F']:+.2e})")
    out["dimple"] = check_dimple_convergence(Ns=(50, 100, 200) if quick else (50, 100, 200, 400, 800))
    for r in out["dimple"]:
        print("C", {k: (round(v, 10) if isinstance(v, float) else v) for k, v in r.items()})
    out["stability"] = check_sphere_stability(Ns=(100,) if quick else (100, 200, 400, 800))
    for EB, d in out["stability"].items():
        print("D", EB, "continuum", d["continuum"])
        for r in d["discrete"]:
            print("  N", r["N"], r["crossings"])
    out["point_load"] = check_point_load(cases=((1e-3, 200), (1e-4, 400)) if quick else
                                         ((1e-3, 800), (1e-4, 800), (1e-5, 1600), (1e-6, 1600)),
                                         extra_N=() if quick else ((1e-4, 400), (1e-4, 1600)))
    for r in out["point_load"]:
        print("E", r)
    out["seconds"] = time.time() - t0
    if not quick:
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "checks.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"time {out['seconds']:.1f} s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
