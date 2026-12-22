"""Small-deflection bending of the beam against beam theory, with mesh refinement.

    python verification/plane_strain/check_bending.py

A uniform transverse body force b (per unit area; q = b t per unit length) acts
on the straight beam (L = 100 mm, t = 2 mm, mu = 1 MPa, lambda = 3 MPa). The
deflection is the linear response, u = K^-1 f, with K the exact Hessian at the
reference state. Two supports:

- clamped at both ends (all nodes of both end edges fixed, as in the buckling
  problem): deflection of the mid-plane node nearest the centre against
  w(x) = q (x^2 - L^2/4)^2 / (24 E' I) + q (L^2/4 - x^2) / (2 kappa G A);
- clamped at the left end only (cantilever): tip deflection against
  q L^4 / (8 E' I) + q L^2 / (2 kappa G A).

E' = 4 mu (lambda + mu)/(lambda + 2 mu) = 3.2 MPa is the plane-strain modulus:
at small strain the energy is linear elasticity with Lame constants mu and
lambda, and a beam bending in the plane with eps_zz = 0 and sigma_yy = 0 has
sigma_xx = E/(1 - nu^2) eps_xx. I = t^3/12 and A = t per unit depth; G = mu,
kappa = 5/6 (the shear terms are 0.6 % and 0.05 % of the bending terms).

Meshes: the authors' pattern ("up") at 99 x 4 (the paper's mesh) and refined by
2, 4 and 8 in both directions; the checkerboard pattern ("alternate") at the same
sizes for comparison. Linear triangles are too stiff in bending (shear locking);
the ratio FE / beam theory measures it.

Writes results/bending.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax as rj  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

from reconfig.models.plane_strain import ClampedBeam, plane_strain_modulus  # noqa: E402

MU, LAM, L, T = 1.0, 3.0, 100.0, 2.0
EP = plane_strain_modulus(MU, LAM)
I, A, G, KAPPA = T ** 3 / 12, T, MU, 5.0 / 6.0
B = -1e-9          # body force per unit area (N/mm^3, per mm of depth); q = B t; the response is linear


def nodal_body_force(beam, b):
    """Consistent nodal forces of a uniform body force (0, b): b A_e / 3 per node."""
    m = beam.mesh
    f = np.zeros((m.n_nodes, 2))
    np.add.at(f[:, 1], m.triangles.ravel(), np.repeat(b * m.area / 3.0, 3))
    return f


def deflection(nx, ny, diagonal, support):
    beam = ClampedBeam(nx=nx, ny=ny, length=L, thickness=T, mu=MU, lam=LAM, diagonal=diagonal)
    if support == "cantilever":                    # free the right end: rebuild with only the left clamped
        beam = _cantilever(nx, ny, diagonal)
    x0, xc = beam.loading(0.0)
    H = rj.sparse_hessian(beam.energy, jnp.asarray(x0), beam.hessian_plan(), args=(jnp.asarray(xc),))
    f = beam.x_of(nodal_body_force(beam, B))
    u = splu(H.tocsc()).solve(f)
    U = beam.X_of(x0 + u, xc) - beam.mesh.X0
    q = B * T
    if support == "clamped":
        n = beam.node_at(0.0, 0.0)
        x = beam.mesh.X0[n, 0]
        w_b = q * (x ** 2 - L ** 2 / 4) ** 2 / (24 * EP * I)
        w_s = q * (L ** 2 / 4 - x ** 2) / (2 * KAPPA * G * A)
    else:
        n = beam.node_at(L / 2, 0.0)
        x = L / 2
        w_b = q * L ** 4 / (8 * EP * I)
        w_s = q * L ** 2 / (2 * KAPPA * G * A)
    return dict(nx=nx, ny=ny, diagonal=diagonal, support=support, n_unknowns=beam.n_free, node_x=float(x),
                w_fe=float(U[n, 1]), w_euler_bernoulli=float(w_b), w_timoshenko=float(w_b + w_s),
                ratio_fe_over_timoshenko=float(U[n, 1] / (w_b + w_s)))


class _cantilever(ClampedBeam):
    """ClampedBeam with the right end free."""

    def __init__(self, nx, ny, diagonal):
        super().__init__(nx=nx, ny=ny, length=L, thickness=T, mu=MU, lam=LAM, diagonal=diagonal)
        free = np.ones(self.mesh.X0.shape, bool)
        free[self.left] = False
        self.free = free
        self.free_idx = np.where(free.ravel())[0]
        self.fixed_idx = np.where(~free.ravel())[0]
        self.n_free = len(self.free_idx)
        base = self.full_energy
        fi, ci = jnp.asarray(self.free_idx), jnp.asarray(self.fixed_idx)
        X0f = jnp.asarray(self.mesh.X0.ravel())
        self.energy = lambda x, xc: base(X0f.at[fi].set(x).at[ci].set(xc).reshape(-1, 2))


def main():
    rows, out = [], []
    for support in ("clamped", "cantilever"):
        for diagonal in ("up", "alternate"):
            for r in (1, 2, 4, 8):
                t0 = time.time()
                d = deflection(99 * r, 4 * r, diagonal, support)
                d["seconds"] = time.time() - t0
                rows.append(d)
                print(f"{support:10s} {diagonal:9s} {d['nx']:4d} x {d['ny']:2d}: w_FE = {d['w_fe']:.6e} mm, "
                      f"beam theory {d['w_timoshenko']:.6e} (Euler-Bernoulli {d['w_euler_bernoulli']:.6e}), "
                      f"FE/theory = {d['ratio_fe_over_timoshenko']:.4f}", flush=True)
    by = {(d["support"], d["diagonal"], d["nx"]): d["ratio_fe_over_timoshenko"] for d in rows}
    for support in ("clamped", "cantilever"):
        rat = [by[(support, "up", 99 * r)] for r in (1, 2, 4, 8)]
        out.append((f"{support}: the deflection converges to beam theory under refinement (authors' pattern)",
                    abs(rat[-1] - 1) < 0.02 and all(abs(b - 1) < abs(a - 1) for a, b in zip(rat, rat[1:])),
                    "FE/theory = " + ", ".join(f"{v:.4f}" for v in rat) + " for refinement 1, 2, 4, 8"))
        out.append((f"{support}: locking on the authors' mesh is measured (FE stiffer than theory)", rat[0] < 1,
                    f"the 99 x 4 mesh deflects {100 * (1 - rat[0]):.1f} % less than beam theory"))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "bending.json").write_text(json.dumps(dict(E_prime=EP, rows=rows), indent=1))
    for name, ok, detail in out:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in out) else 1)


if __name__ == "__main__":
    main()
