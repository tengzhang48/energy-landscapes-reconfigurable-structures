"""Acceptance B: invariance of the Gingold discrete shell (numbers).

    PYTHONPATH=src python verification/gingold_shell/invariance.py

Energy and forces vanish at the reference configuration; the energy of a
deformed state is unchanged (to 1e-12 relative) by a rigid rotation and
translation, and the forces rotate with it. Uses the same three meshes and
the same perturbations as compare_lammps.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import ShellMesh, shell_energy  # noqa: E402

E, NU, T = 1000.0, 0.3, 0.05


def perturbed(mesh, seed):
    edge = float(np.median(mesh.L))
    rng = np.random.default_rng(seed)
    return mesh.X0 + 0.1 * edge * rng.standard_normal(mesh.X0.shape)


def rotation(rng):
    v = rng.standard_normal(3)
    v /= np.linalg.norm(v)
    th = 0.7 * rng.uniform()
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def main():
    jobs = [("regular_plate", *meshes.regular_plate(8, 8), 101),
            ("spherical_cap", *meshes.spherical_cap(R=2.0, alpha=0.45, n_rings=6, seed=11), 202),
            ("cylinder_patch", *meshes.cylinder_patch(R=2.0, span=0.9, nx=8, ny=8), 303)]
    out = []
    print(f"{'mesh':16s} {'E(X0)/Es':>10s} {'max|F(X0)|/Fs':>14s} "
          f"{'|E(RX+b)-E(X)|/E':>17s} {'force err':>11s}")
    for name, X0, tris, seed in jobs:
        mesh = ShellMesh(X0, tris)
        energy = jax.jit(shell_energy(mesh, E, NU, T))
        grad = jax.jit(jax.grad(shell_energy(mesh, E, NU, T)))
        Es = E * T * float(np.max(mesh.L)) ** 2 * mesh.n_elements     # energy scale
        Fs = Es / float(np.median(mesh.L))                            # force scale
        e0 = float(energy(jnp.asarray(mesh.X0)))
        f0 = float(jnp.max(jnp.abs(grad(jnp.asarray(mesh.X0)))))
        X = perturbed(mesh, seed)
        e = float(energy(jnp.asarray(X)))
        f = np.asarray(grad(jnp.asarray(X)))
        rng = np.random.default_rng(seed + 1)
        R, b = rotation(rng), rng.standard_normal(3)
        e_r = float(energy(jnp.asarray(X @ R.T + b)))
        f_r = np.asarray(grad(jnp.asarray(X @ R.T + b)))
        rel_e = abs(e_r - e) / abs(e)
        rel_f = np.max(np.abs(f_r - f @ R.T)) / np.max(np.abs(f))
        row = (name, e0 / Es, f0 / Fs, rel_e, rel_f)
        out.append(row)
        print(f"{name:16s} {row[1]:10.2e} {row[2]:14.2e} {row[3]:17.2e} {row[4]:11.2e}")
    ok = all(r[1] <= 1e-12 and r[2] <= 1e-9 and r[3] <= 1e-12 and r[4] <= 1e-9 for r in out)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    with open(results / "invariance.txt", "w") as fh:
        fh.write(f"# E = {E}, nu = {NU}, t = {T}; perturbations 0.1 x edge (as compare_lammps)\n")
        fh.write(f"{'mesh':16s} {'E(X0)/Es':>12s} {'max|F(X0)|/Fs':>16s} "
                 f"{'|E(RX+b)-E(X)|/E':>18s} {'force err':>12s}\n")
        for r in out:
            fh.write(f"{r[0]:16s} {r[1]:12.2e} {r[2]:16.2e} {r[3]:18.2e} {r[4]:12.2e}\n")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
