"""Acceptance C: the continuum limit of the Gingold discrete shell.

    PYTHONPATH=src python verification/gingold_shell/plate_limit.py

Membrane patch test: uniform in-plane strain (uniaxial, biaxial, shear) on a
regular lattice and on irregular (jittered Delaunay) meshes; the energy
density gives the 2D Young's modulus Y2D = E t and Poisson's ratio nu (nu
free: 0.3 and 0.45). Bending patch test: z = (1/2) x^T kappa x for cylinder,
cylinder rotated 17 deg, sphere, saddle, twist and a random curvature, on a
regular lattice and, as a convergence study, on irregular meshes; the energy
density is compared with the Kirchhoff plate

    w = (D/2) (tr kappa)^2 - D (1 - nu) det kappa,   D = E t^3 / (12 (1 - nu^2)),

and D and nu are also fitted back out of the data (cylinder gives D, sphere
then gives nu).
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
from reconfig.models.gingold_shell import ShellMesh, shell_element_terms  # noqa: E402

E, T = 1.0, 0.05
Y2D, D_OF = E * T, lambda nu: E * T ** 3 / (12.0 * (1.0 - nu ** 2))


def w_membrane(mesh, F2, nu, eps):
    """Symmetrised energy density for X -> F X on the flat plate."""
    def w(e):
        X = mesh.X0 @ np.block([[F2(e), np.zeros((2, 1))], [np.zeros((1, 2)), 1.0]]).T
        em, _ = shell_element_terms(mesh, E, nu, T, bending=False)(jnp.asarray(X))
        return float(em.sum()) / mesh.area.sum()
    return 0.5 * (w(eps) + w(-eps))


def nu_young_from_patch(mesh, nu):
    """(nu, Y) fitted from biaxial and shear energy densities."""
    eps = 1e-4
    w_b = w_membrane(mesh, lambda e: np.diag([1 + e, 1 + e]), nu, eps)   # Y e^2/(1-nu)
    w_s = w_membrane(mesh, lambda e: np.array([[1.0, e], [0.0, 1.0]]), nu, eps)
    # shear: F = I + e on the xy off-diagonal, so eps_xy = e/2 (tensor) and
    # w = mu gamma^2/2 = Y e^2/(4 (1+nu))
    r = w_b / (4.0 * w_s)                                                # (1+nu)/(1-nu)
    nu_fit = (r - 1.0) / (r + 1.0)
    return nu_fit, w_b * (1.0 - nu_fit) / eps ** 2


def w_bending(mesh, K, nu, radius=None):
    """Bending energy density of z = x^T K x / 2, interior elements only."""
    X = mesh.X0.copy()
    X[:, 0] -= mesh.X0[:, 0].mean()
    X[:, 1] -= mesh.X0[:, 1].mean()
    X[:, 2] = 0.5 * np.einsum("ni,ij,nj->n", X[:, :2], K, X[:, :2])
    _, eb = shell_element_terms(mesh, E, nu, T, membrane=False)(jnp.asarray(X))
    keep = mesh.has_outer.all(axis=1)
    if radius is not None:
        keep &= np.linalg.norm(mesh.X0[mesh.triangles].mean(axis=1)[:, :2]
                               - mesh.X0[:, :2].mean(axis=0), axis=1) < radius
    return float(eb[keep].sum()) / mesh.area[keep].sum()


def plate(K, D, nu):
    return 0.5 * D * np.trace(K) ** 2 - D * (1.0 - nu) * np.linalg.det(K)


def curvature_cases(scale):
    rot = lambda th: np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return {"cylinder": np.diag([1.0, 0.0]),
            "cylinder 17 deg": rot(0.3) @ np.diag([1.0, 0.0]) @ rot(0.3).T,
            "sphere": np.eye(2),
            "saddle": np.diag([1.0, -1.0]),
            "twist": np.array([[0.0, 1.0], [1.0, 0.0]]),
            "random": np.array([[0.7, 0.4], [0.4, -0.2]])}


def main():
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    # ---- membrane -------------------------------------------------------
    emit("# membrane patch test (uniform strain, exact within O(e^3) by symmetrisation)")
    emit(f"{'mesh':34s} {'nu in':>7s} {'nu fitted':>10s} {'Y fitted/Y2D':>13s}")
    reg = ShellMesh(*meshes.regular_plate(12, 12))
    mem_rows = [("regular 12x12", reg, 0.3), ("regular 12x12", reg, 0.45)]
    for n in (16, 32):
        mem_rows.append((f"delaunay n={n}", ShellMesh(*meshes.delaunay_plate(n, seed=5)), 0.3))
    for name, mesh, nu in mem_rows:
        nu_f, y_f = nu_young_from_patch(mesh, nu)
        emit(f"{name + ', nu=' + str(nu):34s} {nu:7.2f} {nu_f:10.6f} {y_f / Y2D:13.8f}")
    (results / "plate_limit_membrane.txt").write_text("\n".join(lines[1:]) + "\n")

    # ---- bending, regular lattice --------------------------------------
    eps = 1e-3
    mesh = ShellMesh(*meshes.regular_plate(24, 24))
    radius = 0.35 * float(np.max(mesh.X0[:, :2], axis=0)[1])
    lines = []
    emit()
    emit("# bending patch test, regular 24x24 lattice, |kappa| = %.0e" % eps)
    emit(f"{'case':18s} {'nu':>5s} {'w lattice':>13s} {'w plate':>13s} {'rel err':>10s}")
    for nu in (0.3, 0.45):
        for name, K in curvature_cases(eps).items():
            K = eps * K
            w = w_bending(mesh, K, nu, radius)
            wp = plate(K, D_OF(nu), nu)
            emit(f"{name:18s} {nu:5.2f} {w:13.6e} {wp:13.6e} {abs(w - wp) / wp:10.2e}")
    # fitted D (cylinder, det K = 0) and nu (sphere, after D) for each nu
    emit()
    emit("# bending constants fitted back out of the lattice (nu in -> D/D_of, nu fitted)")
    for nu in (0.3, 0.45):
        w_cyl = w_bending(mesh, eps * np.diag([1.0, 0.0]), nu, radius)
        D_fit = 2.0 * w_cyl / eps ** 2                       # w = (D/2) kappa^2
        w_sph = w_bending(mesh, eps * np.eye(2), nu, radius)
        nu_fit = 1.0 - (2.0 * D_fit * eps ** 2 - w_sph) / (D_fit * eps ** 2)
        emit(f"nu in {nu}: D_fit/D = {D_fit / D_OF(nu):.6f}, nu fitted = {nu_fit:+.6f}")
    (results / "plate_limit_bending.txt").write_text("\n".join(lines[1:]) + "\n")

    # ---- bending on irregular meshes: distortion and refinement ----------
    lines = []
    emit()
    emit("# bending on irregular (jittered Delaunay) meshes, nu = 0.3, cylinder curvature")
    emit("# (a) distortion at fixed n = 32; (b) refinement at jitter = 0.1, mean of 3 seeds")
    wp = 0.5 * D_OF(0.3) * eps ** 2
    K = eps * np.diag([1.0, 0.0])

    def rel_err(m):
        w = w_bending(m, K, 0.3, 0.30)
        return abs(w - wp) / wp

    emit(f"{'jitter':>8s} {'n':>4s} {'rel err':>10s}")
    for jitter in (0.0, 0.03, 0.1, 0.3):
        m = ShellMesh(*meshes.delaunay_plate(32, jitter=jitter, seed=5))
        emit(f"{jitter:8.2f} {32:4d} {rel_err(m):10.2e}")
    emit("# the jitter = 0 error is a finite-slope floor (shrinks with kappa), not a mesh error:")
    for kap in (1e-3, 2.5e-4):
        wp_k = 0.5 * D_OF(0.3) * kap ** 2
        m = ShellMesh(*meshes.delaunay_plate(32, jitter=0.0, seed=5))
        w = w_bending(m, kap * np.diag([1.0, 0.0]), 0.3, 0.30)
        emit(f"  kappa = {kap:.1e}: rel err {abs(w - wp_k) / wp_k:10.2e}")
    emit(f"{'n':>4s} {'jitter':>7s} {'rel err (mean +- spread)':>26s}")
    for n in (8, 16, 32, 64):
        errs = [rel_err(ShellMesh(*meshes.delaunay_plate(n, jitter=0.1, seed=s)))
                for s in (5, 6, 7)]
        emit(f"{n:4d} {0.1:7.2f} {np.mean(errs):13.2e} +- {np.ptp(errs) / 2:.1e}")
    (results / "plate_limit_convergence.txt").write_text("\n".join(lines[1:]) + "\n")
    (results / "plate_limit.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
