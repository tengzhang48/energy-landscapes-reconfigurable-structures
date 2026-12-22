"""Acceptance E: the exact sparse Hessian of the shell vs jax.hessian.

    PYTHONPATH=src python verification/gingold_shell/hessian_check.py

SparseHessian (assembled from Hessian-vector products by graph colouring,
factorised by SuperLU here for determinism) against the dense jax.hessian on
a perturbed spherical cap, and the inertia (count_below) against the dense
eigenvalue count, at two configurations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax as rj  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import (ShellMesh, element_node_lists,  # noqa: E402
                                       shell_energy)

E, NU, T = 1000.0, 0.3, 0.05


def main():
    mesh = ShellMesh(*meshes.spherical_cap(R=2.0, alpha=0.6, n_rings=8, seed=7))
    energy3d = shell_energy(mesh, E, NU, T)

    def energy(x):
        return energy3d(x.reshape(-1, 3))

    plan = rj.plan_sparse_hessian([element_node_lists(mesh)], mesh.n_nodes)
    H = rj.SparseHessian(energy, plan, backend="scipy")
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    lines = [f"# cap: {mesh.n_nodes} nodes, {mesh.n_elements} elements, "
             f"{3 * mesh.n_nodes} unknowns; E = {E}, nu = {NU}, t = {T}",
             "# the shell energy is rigid-motion invariant, so H has 6 zero modes at"
             " rounding level; the inertia is compared at a shift below the noise,"
             " where it is exact and unambiguous"]
    print(lines[0])
    for name, amp, seed in (("mild perturbation", 0.05, 1), ("strong perturbation", 0.4, 2)):
        edge = float(np.median(mesh.L))
        X = mesh.X0 + amp * edge * np.random.default_rng(seed).standard_normal(mesh.X0.shape)
        x = jnp.asarray(X.ravel())
        Hd = np.asarray(jax.hessian(energy)(x))
        Hs = H.matrix(x).toarray()
        scale = np.max(np.abs(Hd))
        diff = np.max(np.abs(Hd - Hs)) / scale
        shift = -1e-8 * scale
        index = H.count_below(x, shift)
        dense_index = int(np.sum(np.linalg.eigvalsh(Hd) < shift))
        n_null = int(np.sum(np.abs(np.linalg.eigvalsh(Hd)) <= 1e-8 * scale))
        ok = diff <= 1e-10 and index == dense_index
        line = (f"{name:22s} max|H_sparse - H_dense|/max|H| = {diff:.2e}, "
                f"inertia(< shift) {index} vs dense {dense_index}, "
                f"null modes {n_null}  {'PASS' if ok else 'FAIL'}")
        print(line)
        lines.append(line)
    (results / "hessian.txt").write_text("\n".join(lines) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
