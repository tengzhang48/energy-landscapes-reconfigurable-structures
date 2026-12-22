"""Where does the discrete clamp act? A one-change test of the clamped plate.

    PYTHONPATH=src python verification/gingold_shell/clamped_plate.py

benchmarks.py clamps the square plate [0, a]^2 by fixing the boundary nodes
and the z of the first inner ring (at distance h = a/n). Its centre
deflection converges slowly to c = 0.00126 (c/c_ref = 0.17, 0.55, 0.76,
0.94 for n = 4, 8, 16, 64), close to (1 - 1/n)^4, the ratio for a clamped
plate of span a - h: the two fixed rows act like a clamp half a spacing
inside the edge. The centre deflection is read at the centre node.

The one change tested here: the mesh is shifted outward by h/2 (it covers
[-h/2, a + h/2]^2 with the same spacing), so the two fixed rows straddle
the true edge at -h/2 and +h/2. Everything else (energy, load, solver,
tolerances) is the same as benchmarks.plate_run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax as rj  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import ShellMesh, shell_energy  # noqa: E402

C_CLAMPED = 0.00126


def clamped_c(n, straddle, nu=0.3, L=1.0, E=1.0e6, t=0.01, w_over_t=0.1):
    h = L / n
    if straddle:
        X0, tris = meshes.square_plate(n + 1, L + h)
        X0 = X0 - np.array([h / 2, h / 2, 0.0])
    else:
        X0, tris = meshes.square_plate(n, L)
    mesh = ShellMesh(X0, tris)
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    q = w_over_t * t * D / (C_CLAMPED * L ** 4)
    x, y = X0[:, 0], X0[:, 1]
    lo, hi = x.min(), x.max()
    boundary = (x < lo + 1e-9) | (x > hi - 1e-9) | (y < lo + 1e-9) | (y > hi - 1e-9)
    ring1 = (~boundary) & ((x < lo + h + 1e-9) | (x > hi - h - 1e-9) |
                           (y < lo + h + 1e-9) | (y > hi - h - 1e-9))
    free = np.ones(X0.shape, bool)
    free[boundary, :] = False
    free[ring1, 2] = False
    base = shell_energy(mesh, E, nu, t)
    load = jnp.asarray(q * mesh.area)
    e_idx = jnp.asarray(mesh.triangles)
    free_idx = jnp.asarray(np.where(free.ravel())[0])
    X0_flat = jnp.asarray(X0).ravel()

    def energy(xv):
        X = X0_flat.at[free_idx].set(xv).reshape(-1, 3)
        return base(X) + jnp.sum(load * jnp.sum(X[e_idx][:, :, 2], axis=1)) / 3.0

    xc, yc = (x - L / 2) / (L / 2), (y - L / 2) / (L / 2)
    z0 = -w_over_t * t * np.clip(1 - xc ** 2, 0, None) * np.clip(1 - yc ** 2, 0, None)
    x_init = jnp.asarray((X0 + np.array([0, 0, 1.0]) * z0[:, None])[free])
    r = rj.minimize(energy, x_init, gtol=1e-8 * q * L, max_step=0.2 * t)
    if not r.converged:
        raise RuntimeError(f"n={n} straddle={straddle}: {r.message} (|g| {r.grad_max:.2e}, "
                           f"gtol {1e-8 * q * L:.2e})")
    centre = np.argmin(np.hypot(x - L / 2, y - L / 2))
    assert np.hypot(x[centre] - L / 2, y[centre] - L / 2) < 1e-9, "no node at the centre"
    X = X0.copy()
    X.ravel()[free.ravel()] = r.x
    return -X[centre, 2] * D / (q * L ** 4)


def main():
    # the straddling mesh has a node at the centre only for odd n
    print("c / c_ref; as in benchmarks.py (even n):")
    for n in (4, 8, 16, 32):
        print(f"  n = {n:2d}: {clamped_c(n, False) / C_CLAMPED:.4f}   (1 - 1/n)^4 = {(1 - 1 / n) ** 4:.4f}")
    print("c / c_ref; fixed rows straddle the edge (odd n):")
    for n in (5, 9, 17, 33):
        print(f"  n = {n:2d}: {clamped_c(n, True) / C_CLAMPED:.4f}")


if __name__ == "__main__":
    main()
