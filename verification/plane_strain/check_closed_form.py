"""Closed-form checks of the plane-strain energy on the beam mesh.

    python verification/plane_strain/check_closed_form.py

1. Uniform stretch F = diag(l1, l2): E = W(F) L t with
   W = mu/2 (l1^2 + l2^2 - 2) - mu ln(l1 l2) + lambda/2 ln(l1 l2)^2.
2. Simple shear F = [[1, g], [0, 1]]: J = 1, so E = mu g^2 / 2 L t.
3. Rigid motion (rotation and translation of the reference beam): E = 0 and
   grad E = 0.
4. Gradient: automatic gradient against central finite differences along
   random directions, at random configurations of the clamped beam (stable
   state neighbourhood and large random deformations).
5. Small strain: the second derivative of W at F = I is the linear-elastic
   tensor with Lame constants mu and lambda.
6. Inverted triangle: infinite energy, finite gradient.

Writes results/closed_form.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax  # noqa: E402,F401
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models.plane_strain import ClampedBeam, beam_mesh, energy_density, strain_energy  # noqa: E402

MU, LAM = 1.0, 3.0
L, T = 100.0, 2.0


def W_closed(F):
    J = np.linalg.det(F)
    return 0.5 * MU * (np.sum(F ** 2) - 2) - MU * np.log(J) + 0.5 * LAM * np.log(J) ** 2


def main():
    out, res = [], {}
    rng = np.random.default_rng(1)
    for diag in ("up", "down", "alternate"):
        m = beam_mesh(L, T, 99, 4, diag)
        E = jax.jit(strain_energy(m, MU, LAM))
        worst = 0.0
        cases = [np.diag([1.1, 0.95]), np.diag([0.9, 1.2]), np.array([[1.0, 0.3], [0.0, 1.0]]),
                 np.array([[1.0, 0.0], [-0.4, 1.0]]), np.eye(2) + 0.2 * rng.standard_normal((2, 2))]
        for F in cases:
            X = m.X0 @ F.T + np.array([3.0, -1.0])
            e = float(E(jnp.asarray(X)))
            want = W_closed(F) * L * T
            worst = max(worst, abs(e - want) / abs(want))
        res[f"affine_{diag}"] = worst
        out.append((f"affine deformations ({diag} mesh): E = W(F) L t", worst < 1e-13,
                    f"largest relative difference {worst:.1e} over stretch, shear and a random F"))
        g = 0.37
        e = float(E(jnp.asarray(m.X0 @ np.array([[1.0, g], [0.0, 1.0]]).T)))
        res[f"simple_shear_{diag}"] = [e, 0.5 * MU * g ** 2 * L * T]
        out.append((f"simple shear ({diag} mesh): E = mu g^2/2 L t",
                    abs(e - 0.5 * MU * g ** 2 * L * T) < 1e-12 * L * T,
                    f"{e:.15g} vs {0.5 * MU * g ** 2 * L * T:.15g}"))
        th = 0.7
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        X = m.X0 @ R.T + np.array([10.0, 5.0])
        e = float(E(jnp.asarray(X)))
        gmax = float(jnp.max(jnp.abs(jax.grad(strain_energy(m, MU, LAM))(jnp.asarray(X)))))
        res[f"rigid_{diag}"] = [e, gmax]
        out.append((f"rigid motion ({diag} mesh): zero energy and zero force", abs(e) < 1e-12 and gmax < 1e-12,
                    f"E = {e:.1e}, max |grad E| = {gmax:.1e}"))

    # Gradient against central differences on the clamped beam (free coordinates)
    b = ClampedBeam()
    x0, xc = b.loading(strain=0.01)
    f = jax.jit(b.energy)
    gf = jax.jit(jax.grad(b.energy))
    errs = []
    for k in range(6):
        amp = [1e-3, 0.05, 0.3][k % 3]
        x = x0 + amp * rng.standard_normal(x0.size)
        # a smooth bending shape too, so the state resembles the buckled beam
        Xb = b.X_of(x, xc)
        Xb[:, 1] += 3.0 * np.cos(np.pi * b.mesh.X0[:, 0] / L) ** 2 * (k % 2)
        x = b.x_of(Xb)
        v = rng.standard_normal(x.size)
        v /= np.linalg.norm(v)
        h = 1e-5
        fd = (float(f(jnp.asarray(x + h * v), jnp.asarray(xc))) - float(f(jnp.asarray(x - h * v), jnp.asarray(xc)))) / (2 * h)
        ad = float(jnp.dot(gf(jnp.asarray(x), jnp.asarray(xc)), jnp.asarray(v)))
        errs.append(abs(fd - ad) / max(abs(ad), 1e-300))
    res["gradient_fd_rel_err"] = errs
    out.append(("gradient matches central differences (h = 1e-5) along random directions", max(errs) < 1e-6,
                f"largest relative error {max(errs):.1e} over {len(errs)} configurations"))

    # Small strain: d2W/dF2 at F = I equals C_ijkl = lambda d_ij d_kl + mu (d_ik d_jl + d_il d_jk)
    H = np.asarray(jax.hessian(lambda F: energy_density(F, MU, LAM))(jnp.eye(2))).reshape(4, 4)
    d = np.eye(2)
    C = (LAM * np.einsum("ij,kl->ijkl", d, d) + MU * (np.einsum("ik,jl->ijkl", d, d)
                                                      + np.einsum("il,jk->ijkl", d, d))).reshape(4, 4)
    res["small_strain_max_diff"] = float(np.abs(H - C).max())
    out.append(("small strain: d2W/dF2 at F = I is the linear-elastic tensor (Lame mu, lambda)",
                np.abs(H - C).max() < 1e-12, f"largest difference {np.abs(H - C).max():.1e} MPa"))

    # Inverted triangle
    m = beam_mesh(L, T, 99, 4, "up")
    X = m.X0.copy()
    X[m.triangles[0, 2]] = X[m.triangles[0, 0]] + 0.5 * (X[m.triangles[0, 1]] - X[m.triangles[0, 0]]) - [0, 0.3]
    e = float(strain_energy(m, MU, LAM)(jnp.asarray(X)))
    g = np.asarray(jax.grad(strain_energy(m, MU, LAM))(jnp.asarray(X)))
    res["inverted"] = [e, bool(np.all(np.isfinite(g)))]
    out.append(("inverted triangle: infinite energy, finite gradient", np.isinf(e) and np.all(np.isfinite(g)),
                f"E = {e}, gradient finite: {bool(np.all(np.isfinite(g)))}"))

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "closed_form.json").write_text(json.dumps(res, indent=1))
    for name, ok, detail in out:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in out) else 1)


if __name__ == "__main__":
    main()
