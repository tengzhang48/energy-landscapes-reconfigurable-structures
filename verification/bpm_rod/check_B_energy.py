"""Acceptance B: the energy model.

- forces and torques from jax.grad against central finite differences;
- the energy is unchanged by rigid rotation and translation;
- zero energy and zero forces/torques at the reference;
- against the port (1): the difference of the force laws, and how it
  grows with the deformation scale (it vanishes to first order; the
  measured order is reported).

Usage:  PYTHONPATH=src python check_B_energy.py     (writes runs/B/results.json)
"""
import json
import pathlib

import numpy as np

from reconfig.models.bpm_rod import BPMBonds, exp_quat, qmul, qnormalize, quat_from_axis_angle

import jax.numpy as jnp

HERE = pathlib.Path(__file__).parent
rng = np.random.default_rng(2026)


def main():
    out = {}
    rod = BPMBonds.straight_chain(8, l0=1.0, kr=10.0, ks=100.0, kt=1.0, kb=2.0)
    n = len(rod.x0)

    # -- reference state --------------------------------------------------
    E0 = rod.bpm_energy(rod.x0, np.zeros((n, 3)))
    F0, T0 = rod.energy_grad(rod.x0, np.zeros((n, 3)))
    out["reference"] = dict(energy=float(E0), maxF=float(np.abs(F0).max()),
                            maxT=float(np.abs(T0).max()))
    print(f"reference: E = {E0:.3e}  max|F| = {np.abs(F0).max():.3e}  "
          f"max|T| = {np.abs(T0).max():.3e}")

    # -- finite differences -------------------------------------------------
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.05
    phi = rng.standard_normal((n, 3)) * 0.05
    F, T = rod.energy_grad(x, phi)
    E = rod.energy_fun()
    h = 1e-6
    gx = np.zeros_like(x)
    gphi = np.zeros_like(phi)
    for a in range(n):
        for b in range(3):
            dx = np.zeros_like(x); dx[a, b] = h
            gx[a, b] = (rod.bpm_energy(x + dx, phi) - rod.bpm_energy(x - dx, phi)) / (2 * h)
            dp = np.zeros_like(phi); dp[a, b] = h
            gphi[a, b] = (rod.bpm_energy(x, phi + dp) - rod.bpm_energy(x, phi - dp)) / (2 * h)
    scale = max(np.abs(F).max(), np.abs(T).max())
    errF = float(np.abs(gx + F).max() / scale)
    errT = float(np.abs(gphi + T).max() / scale)
    out["finite_difference"] = dict(scale=scale, rel_err_forces=errF, rel_err_torques=errT)
    print(f"finite differences (state scale {scale:.3g}): relative error "
          f"forces {errF:.2e}, torques {errT:.2e}")

    # -- rigid motion invariance -------------------------------------------
    Q = quat_from_axis_angle([0.2, -1.0, 0.7], 53.0)
    from reconfig.models.bpm_rod import qrot
    M = np.asarray(qrot(jnp.asarray(Q), jnp.eye(3))).T          # rotation matrix
    xR = x @ M.T + np.array([3.0, -2.0, 1.0])
    qR = np.asarray(qnormalize(qmul(jnp.asarray(Q)[None, :],
                                    jnp.asarray(exp_quat(jnp.asarray(phi))))))
    ER = rod.bpm_energy(xR, np.zeros((n, 3)), q_ref=qR)
    E = rod.bpm_energy(x, phi)
    out["rigid_motion"] = dict(E=float(E), E_moved=float(ER),
                               abs_diff=float(abs(ER - E)), rel=float(abs(ER - E) / abs(E)))
    print(f"rigid motion: E = {E!r}, E(Rx+t) = {ER!r}, "
          f"|diff| = {abs(ER - E):.3e} (relative {abs(ER - E) / abs(E):.3e})")

    # -- port vs energy: growth with deformation scale ----------------------
    dx = rng.standard_normal((n, 3))
    dx[0] = 0
    dphi = rng.standard_normal((n, 3))
    dphi[0] = 0
    rows = []
    for lam in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
        xl = rod.x0 + lam * dx
        phil = lam * dphi
        ql = np.asarray(exp_quat(jnp.asarray(phil)))
        Fp, Tp = rod.bpm_forces(xl, ql)
        Fe, Te = rod.energy_grad(xl, phil)
        d = max(np.abs(Fp - Fe).max(), np.abs(Tp - Te).max())
        m = max(np.abs(Fp).max(), np.abs(Tp).max())
        rows.append(dict(lam=lam, max_diff=float(d), max_scale=float(m),
                         rel=float(d / m) if m else 0.0))
        print(f"port vs energy: lam = {lam:8.0e}  max|diff| = {d:10.3e}  "
              f"max scale = {m:10.3e}  diff/lam^2 = {d / lam ** 2:10.3e}")
    lams = np.array([r["lam"] for r in rows])
    diffs = np.array([r["max_diff"] for r in rows])
    order = float(np.polyfit(np.log(lams), np.log(diffs), 1)[0])
    out["port_vs_energy"] = dict(rows=rows, fitted_order=order)
    print(f"fitted growth order: {order:.2f} (1 means vanishing to first order)")

    (HERE / "runs" / "B").mkdir(parents=True, exist_ok=True)
    (HERE / "runs" / "B" / "results.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
