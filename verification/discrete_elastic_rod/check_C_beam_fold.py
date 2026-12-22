"""The fold of the planar clamped beam with one end rotated, against the small-slope theory.

Huang et al. (2024), Eq. (37): for a planar clamped beam (no shear) compressed by
dL and rotated at one end, the small-slope (quasi-linear) theory has its fold at
mu = alpha (dL/L)^(-1/2) = 1.7818, Z(1/2) = z(1/2)/L (dL/L)^(-1/2) = 0.3476 (in
magnitude) and sigma = (P L^2 / B)^(1/2) = 7.5864. The discrete rod should
approach these as dL/L -> 0 and N -> infinity.

Two corrections bring the discrete rod to the theory's assumptions before the
limits are taken: the clamped end edges act like clamps at their middles
(effective length L - l, l = L/(N-1)), and the centreline shortens by the axial
strain P/EA (effective end-shortening dL - P (L_e - dL) / EA, first order).
The fold is found by arc-length continuation in alpha (reconfig.jax.continuation).
The run is repeated with EA 100 times larger, where the second correction is
100 times smaller. Writes results/beam_fold.json.

    PYTHONPATH=src python verification/discrete_elastic_rod/check_C_beam_fold.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import reconfig.jax as rj  # noqa: F401
import jax
import jax.numpy as jnp

from reconfig.jax.continuation import continuation
from reconfig.jax.newton import newton_minimize
from reconfig.models.discrete_elastic_rod import ClampedEnds, RibbonRod, banded_plan, mid_values, pack, rotation_y

HERE = Path(__file__).resolve().parent
EI2 = 100e6 * 0.2 * 0.01 ** 3 / 12.0
THEORY = dict(mu=1.781776, Z=0.347601, sigma=7.586378)   # Eqs. (35)-(37), recomputed


def fold(n, dl, ea_factor=1.0):
    rod = RibbonRod(n_nodes=n, length=1.0, EA=ea_factor * 100e6 * 0.2 * 0.01, EI1=400 * EI2, EI2=EI2,
                    GJ=1.4562 * EI2)
    cl = ClampedEnds(rod)
    plan = banded_plan(cl.n_free, 10)

    def q_of(u, alpha, dL):
        return cl.assemble(u, cl.end_values(jnp.zeros(3), rotation_y(alpha), jnp.array([1.0 - dL, 0.0, 0.0]),
                                            jnp.eye(3)))

    def energy(u, alpha, dL):
        return rod.energy(q_of(u, alpha, dL))

    s = np.linspace(0.0, 1.0, n)
    A = (2 / np.pi) * np.sqrt(dl)
    X = np.stack([s * (1 - dl), 0 * s, 0.5 * A * (1 - np.cos(2 * np.pi * s))], 1)
    u0 = jnp.asarray(np.asarray(pack(X, rod.theta_from_frames(X, np.tile([0.0, 0.0, 1.0], (n - 1, 1)))))[cl.free_index])
    gt = 1e-7 * (n / 200) ** 2 * ea_factor
    r = newton_minimize(energy, u0, plan, args=(0.0, dl), gtol=gt, radius=0.05)
    b = continuation(energy, jnp.asarray(r.x), 0.0, plan, args=(dl,), ds=0.05, ds_max=0.2, lam_min=-0.1,
                     lam_max=2.0, max_points=400, gtol=gt, stop_after_folds=1, store_states=False,
                     index_shift=1e-9)
    f = b.folds[0]
    z = float(mid_values(rod, q_of(jnp.asarray(f["x"]), f["lam"], dl))["z_mid"])
    P = float(jax.grad(energy, argnums=2)(jnp.asarray(f["x"]), f["lam"], dl))
    le = 1.0 - rod.edge_length
    dle = dl - P * (le - dl) / rod.EA
    return dict(n=n, dl=dl, ea_factor=ea_factor, alpha=f["lam"], z=z, P=P,
                mu_raw=f["lam"] / np.sqrt(dl), Z_raw=z / np.sqrt(dl), sigma_raw=np.sqrt(P / EI2),
                mu=f["lam"] / np.sqrt(dle / le), Z=(z / le) / np.sqrt(dle / le), sigma=np.sqrt(P / EI2) * le,
                stable_side_index=sorted(set(b.index[b.t_lam > 0].tolist())))


def main():
    rows = []
    for ea in (1.0, 100.0):
        for dl in (0.0025, 0.01, 0.04):
            for n in (200, 400, 800):
                r = fold(n, dl, ea)
                rows.append(r)
                print(f"EA x{ea:g} dL/L {dl:<6g} N {n:3d}: alpha {r['alpha']:.7f}; corrected mu {r['mu']:.5f}, "
                      f"Z {r['Z']:.5f}, sigma {r['sigma']:.5f} (raw {r['mu_raw']:.5f}, {r['Z_raw']:.5f}, "
                      f"{r['sigma_raw']:.5f}); index before the fold {r['stable_side_index']}", flush=True)
    print("Richardson in N (first order: 2 f(800) - f(400)), then linear in dL/L to 0 from 0.0025 and 0.01:")
    out = dict(rows=rows, theory=THEORY, extrapolated={})
    for ea in (1.0, 100.0):
        ext = {}
        for key in ("mu", "Z", "sigma"):
            v = {}
            for dl in (0.0025, 0.01, 0.04):
                f4 = next(r[key] for r in rows if r["n"] == 400 and r["dl"] == dl and r["ea_factor"] == ea)
                f8 = next(r[key] for r in rows if r["n"] == 800 and r["dl"] == dl and r["ea_factor"] == ea)
                v[dl] = 2 * f8 - f4
            lim = v[0.0025] - (v[0.01] - v[0.0025]) / (0.01 - 0.0025) * 0.0025
            ext[key] = dict(by_dl=v, limit=lim, theory=THEORY[key], rel_diff=(lim - THEORY[key]) / THEORY[key])
            print(f"  EA x{ea:g} {key:5s}: N->inf at dL/L 0.0025, 0.01, 0.04: {v[0.0025]:.5f}, {v[0.01]:.5f}, {v[0.04]:.5f};"
                  f" dL/L->0: {lim:.5f} (theory {THEORY[key]:.5f}, {100 * (lim - THEORY[key]) / THEORY[key]:+.2f} %)")
        out["extrapolated"][str(ea)] = ext
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "beam_fold.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
