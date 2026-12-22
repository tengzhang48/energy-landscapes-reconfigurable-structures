"""Acceptance D: plate and sphere benchmarks of the Gingold discrete shell.

    PYTHONPATH=src python verification/gingold_shell/benchmarks.py [--quick]

Simply supported and clamped square plates under uniform pressure (mesh
refinement against w = c q a^4 / D with c = 0.00406 and 0.00126, nu = 0.3),
and a pressurised closed sphere (radial displacement p R^2 (1 - nu) / (2 E t)
at nu = 0.3 and 0.45). All minimisations use reconfig.jax.minimize (L-BFGS);
the pressure is a separate work term (uniform load: q times the volume under
the surface; sphere: p times the enclosed volume).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax as rj  # noqa: E402

import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import ShellMesh, shell_energy  # noqa: E402

C_SS, C_CLAMPED = 0.00406, 0.00126


def plate_run(n, kind, nu=0.3, L=1.0, E=1.0e6, t=0.01, w_over_t=0.1, log=print):
    """Centre deflection coefficient of a square plate under uniform pressure."""
    X0, tris = meshes.square_plate(n, L)
    mesh = ShellMesh(X0, tris)
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    c = C_SS if kind == "ss" else C_CLAMPED
    q = w_over_t * t * D / (c * L ** 4)                # so that w ~ w_over_t * t

    x, y = X0[:, 0], X0[:, 1]
    h = L / n
    boundary = (x < 1e-9) | (x > L - 1e-9) | (y < 1e-9) | (y > L - 1e-9)
    ring1 = (~boundary) & ((x < h + 1e-9) | (x > L - h - 1e-9) |
                           (y < h + 1e-9) | (y > L - h - 1e-9))
    free = np.ones(X0.shape, bool)
    free[boundary, :] = False                          # ss: boundary z fixed; pin rigid in-plane
    if kind == "ss":
        free[boundary, 0] = True
        free[boundary, 1] = True
        a, b = 0, n + 1
        free[a, 0], free[a, 1], free[b, 1] = False, False, False
    else:                                              # clamped: boundary fully fixed,
        free[ring1, 2] = False                         # first inner ring z = 0

    base = shell_energy(mesh, E, nu, t)
    load = jnp.asarray(q * mesh.area)
    e_idx = jnp.asarray(mesh.triangles)

    def total(X):
        # uniform pressure: work = q x (volume under the surface), the exact
        # load potential of the piecewise-linear mid-surface
        return base(X) + jnp.sum(load * jnp.sum(X[e_idx][:, :, 2], axis=1)) / 3.0

    free_idx = jnp.asarray(np.where(free.ravel())[0])
    X0_flat = jnp.asarray(X0).ravel()

    def energy(xv):
        X = X0_flat.at[free_idx].set(xv).reshape(-1, 3)
        return total(X)

    z0 = -w_over_t * t * (1 - ((2 * x - L) / L) ** 2) * (1 - ((2 * y - L) / L) ** 2)
    x_init = jnp.asarray((X0 + np.array([0, 0, 1.0]) * z0[:, None])[free])
    t0 = time.time()
    r = rj.minimize(energy, x_init, gtol=1e-8 * q * L, max_step=0.2 * t)
    if not r.converged:
        raise RuntimeError(f"{kind} n={n} did not converge: {r.message}")
    X = X0.copy()
    X.ravel()[free.ravel()] = r.x
    w_max = -X[:, 2].min()
    log(f"  {kind} n={n:3d}: c = {w_max * D / (q * L ** 4):.6f} "
        f"({r.iterations} it, {time.time() - t0:.1f} s, {int(free.sum())} dofs)")
    return w_max * D / (q * L ** 4)


def sphere_run(subdiv, nu, E=1.0e6, R=1.0, t=0.02, delta=0.005, log=print):
    """Radial displacement of a closed sphere under internal pressure."""
    X0, tris = meshes.icosphere(subdiv, R)
    mesh = ShellMesh(X0, tris)
    p = 2.0 * E * t * delta / (R * (1.0 - nu))
    base = shell_energy(mesh, E, nu, t)
    tri = jnp.asarray(tris)

    def total(X):
        V = jnp.sum(jnp.sum(jnp.cross(X[tri[:, 0]], X[tri[:, 1]]) * X[tri[:, 2]], axis=1)) / 6.0
        return base(X) - p * V

    def energy(xv):
        return total(xv.reshape(-1, 3))

    x_init = jnp.asarray(X0 * (1.0 + 0.5 * delta / R)).ravel()
    t0 = time.time()
    r = rj.minimize(energy, x_init, gtol=1e-13 * p * R * R, max_step=0.2 * t)
    if not r.converged:
        raise RuntimeError(f"sphere subdiv={subdiv} nu={nu} did not converge: {r.message}")
    X = r.x.reshape(-1, 3)
    ur = float(np.mean(np.linalg.norm(X, axis=1)) - R)
    th = p * R * R * (1.0 - nu) / (2.0 * E * t)
    log(f"  sphere subdiv={subdiv} nu={nu:.2f}: u_r = {ur:.6e} vs {th:.6e} "
        f"({r.iterations} it, {time.time() - t0:.1f} s)")
    return ur / th


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer refinements")
    a = ap.parse_args()
    ns = (4, 8, 16) if a.quick else (4, 8, 16, 32, 48, 64)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    lines = []
    print("simply supported plate, c(q a^4/D) -> 0.00406:")
    lines.append("simply supported plate (nu = 0.3, w/t = 0.1), c -> 0.00406")
    for n in ns:
        c = plate_run(n, "ss")
        lines.append(f"n = {n:3d}: c = {c:.6f}  (c/c_ref = {c / C_SS:.4f})")
    print("clamped plate, c -> 0.00126:")
    lines.append("")
    lines.append("clamped plate (nu = 0.3, w/t = 0.1), c -> 0.00126")
    for n in ns:
        c = plate_run(n, "clamped")
        lines.append(f"n = {n:3d}: c = {c:.6f}  (c/c_ref = {c / C_CLAMPED:.4f})")
    print("geometric nonlinearity check at n = 64 (w/t = 0.02 vs 0.1):")
    lines.append("")
    lines.append("nonlinearity check, n = 64")
    for kind, ref in (("ss", C_SS), ("clamped", C_CLAMPED)):
        c1, c2 = plate_run(64, kind, w_over_t=0.1, log=lambda s: None), \
            plate_run(64, kind, w_over_t=0.02, log=lambda s: None)
        lines.append(f"{kind}: c(w/t=0.1) = {c1:.6f}, c(w/t=0.02) = {c2:.6f} "
                     f"(difference {abs(c1 - c2) / ref:.3f} of c_ref)")
    print("pressurised closed sphere, u_r / (p R^2 (1-nu)/(2 E t)) -> 1:")
    lines.append("")
    lines.append("pressurised closed sphere, u_r/(pR^2(1-nu)/(2Et)) -> 1")
    subdivs = (1, 2) if a.quick else (1, 2, 3)
    for nu in (0.3, 0.45):
        for sd in subdivs:
            s = sphere_run(sd, nu)
            lines.append(f"subdiv = {sd}, nu = {nu}: ratio = {s:.6f}")
    (results / "benchmarks.txt").write_text("\n".join(lines) + "\n")
    print(f"(written to {results / 'benchmarks.txt'})")


if __name__ == "__main__":
    main()
