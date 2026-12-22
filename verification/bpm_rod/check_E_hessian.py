"""Acceptance E: the sparse Hessian of the rod, and the index at a buckled state.

A clamped-free column (the cantilever of check_C: E = 1, nu = 0.5,
diameter 1, L = 100, N = 16 bonds) under a compressive dead load P along
-x at the tip, potential +P x_tip. The Euler load is P_c = pi^2 EI/(4 L^2)
(mu_c = P L^2/(EI) = 2.467).

1. SparseHessian (6 unknowns per particle: x and phi) against jax.hessian
   at a buckled state.
2. The lowest eigenvalue of the straight state against mu: where it
   crosses zero is the model's buckling load, compared with mu_c.
3. At mu = 3: the index (number of negative eigenvalues) of the straight
   state and of the buckled state, from SparseHessian.count_below and from
   the dense eigenvalues.

Usage:  PYTHONPATH=src python check_E_hessian.py   (writes runs/E/results.json)
"""
import json
import pathlib

import numpy as np

import reconfig.jax as rj
import jax
import jax.numpy as jnp
from reconfig.models.bpm_rod import BPMBonds, stiffness_from_material

HERE = pathlib.Path(__file__).parent
E, NU, D, L, N = 1.0, 0.5, 1.0, 100.0, 16
EI = E * np.pi / 64 * D ** 4
l0 = L / N
rod = BPMBonds.straight_chain(N, l0=l0, **stiffness_from_material(E, NU, l0, D))
n = len(rod.x0)
Efun = rod.energy_fun()
x_fixed = jnp.asarray(rod.x0[0])


def energy(z, P):
    Z = jnp.reshape(z, (n - 1, 6))
    X = jnp.concatenate([x_fixed[None, :], Z[:, :3]])
    PHI = jnp.concatenate([jnp.zeros((1, 3)), Z[:, 3:]])
    return Efun(X, PHI) + P * X[-1, 0]


plan = rj.plan_sparse_hessian([rod.bonds[1:] - 1], n - 1, dof=6)
dense = jax.jit(jax.hessian(energy))
z_straight0 = np.concatenate([rod.x0[1:], np.zeros((n - 1, 3))], axis=1).ravel()


def relax(z, P):
    r = rj.minimize(energy, jnp.asarray(z), args=(P,), gtol=1e-12, max_step=0.5 * l0,
                    max_iter=50000, history=20)
    z, gmax, _ = rj.newton_refine(energy, r.x, plan, args=(P,), gtol=1e-14, max_steps=40)
    return np.asarray(z), gmax


def main():
    out = {}
    # 2. buckling load from the straight state's lowest eigenvalue
    mus = np.array([2.0, 2.2, 2.4, 2.6, 2.8])
    lows = []
    for mu in mus:
        z, _ = relax(z_straight0, mu * EI / L ** 2)        # straight, axially compressed
        w = np.linalg.eigvalsh(np.asarray(dense(jnp.asarray(z), mu * EI / L ** 2)))
        lows.append(w[0])
    lows = np.array(lows)
    k = int(np.argmax(lows < 0))
    mu_c = float(mus[k - 1] - lows[k - 1] * (mus[k] - mus[k - 1]) / (lows[k] - lows[k - 1]))
    out["buckling"] = dict(mu=mus.tolist(), lowest_eigenvalue=lows.tolist(), mu_c_model=mu_c,
                           mu_c_euler=np.pi ** 2 / 4)
    print("straight state, lowest eigenvalue vs mu: "
          + ", ".join(f"{m:.1f}: {v:+.3e}" for m, v in zip(mus, lows)))
    print(f"buckling load: mu_c = {mu_c:.4f} (model, linear interpolation) vs "
          f"pi^2/4 = {np.pi ** 2 / 4:.4f} (Euler), rel {abs(mu_c / (np.pi ** 2 / 4) - 1):.1e}")

    # 3. index at mu = 3
    P = 3.0 * EI / L ** 2
    zs, gs = relax(z_straight0, P)
    kick = z_straight0.copy().reshape(-1, 6)
    kick[:, 1] += 2.0 * (np.arange(1, n) / N) ** 2            # bend in the x-y plane
    zb, gb = relax(kick.ravel(), P)
    H = rj.SparseHessian(lambda z: energy(z, P), plan, backend="scipy")
    rows = {}
    for name, z, g in (("straight", zs, gs), ("buckled", zb, gb)):
        Hd = np.asarray(dense(jnp.asarray(z), P))
        w = np.linalg.eigvalsh(Hd)
        scale = float(np.abs(w).max())
        Hs = H.matrix(z).toarray()
        rows[name] = dict(
            grad_max=g, tip=np.asarray(z).reshape(-1, 6)[-1, :3].tolist(),
            lowest_eigenvalues=w[:4].tolist(), largest_eigenvalue=scale,
            index_dense=int(np.sum(w < -1e-12 * scale)),
            index_sparse=H.count_below(jnp.asarray(z), -1e-12 * scale),
            sparse_vs_dense=float(np.abs(Hs - Hd).max() / np.abs(Hd).max()))
        r = rows[name]
        print(f"{name:8s} mu = 3: tip = ({r['tip'][0]:.4f}, {r['tip'][1]:.4f}, {r['tip'][2]:.2e}) "
              f"|g| {g:.0e}; lowest eigenvalues {', '.join(f'{v:+.3e}' for v in w[:4])} "
              f"(largest {scale:.2e}); index {r['index_sparse']} (sparse inertia) / "
              f"{r['index_dense']} (dense); |H_sparse - H_dense|/|H| = {r['sparse_vs_dense']:.1e}")
    out["mu3"] = rows
    (HERE / "runs" / "E").mkdir(parents=True, exist_ok=True)
    (HERE / "runs" / "E" / "results.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
