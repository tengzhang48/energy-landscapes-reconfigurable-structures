"""Checks of the strip model against closed forms (README, "The model and its checks").

    python studies/model_checks.py

1. The cylindrical band (8 kinks at psi = 0, a straight strip closed into a ring): relaxed energy against the rod's
   2 pi^2 b = pi^2 (1 + nu), for widths w = l/100, l/200, l/400 (two rows across), four rows at l/100, and ghost-row
   moduli 1e-4 and 1e-8 at l/100.
2. A straight strip twisted by its clamped ends, 23 w long, with no seam and with three seams: energy against the
   torsion of a rod with GJ = G w t^3/3.
3. A planar ring over- or under-curved by 5 % (held in its plane): in-plane bending energy against
   (1/2) a (2 pi)^2 (Oc - 1)^2 with a = (1 + nu)/2 (w/t)^2, for two and four rows across.
4. A flat equilateral grid sheared by gamma (x -> x + gamma y; the layout shears the cells next to a mitred corner
   by up to tan(psi/2)) under a uniform twist and a cylindrical bending: the shell's bending energy density on the
   interior triangles against Koiter's, for gamma from 0 to 1.732 (= tan 60 deg).

    python studies/model_checks.py --only sheared        # part 4 alone, added to the stored file

Writes results/model_checks.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax.numpy as jnp  # noqa: E402

import reconfig.jax as rj  # noqa: E402
from reconfig.jax.hessian import count_below, sparse_hessian  # noqa: E402
from reconfig.jax.newton import newton_minimize  # noqa: E402
from reconfig.models import closed_strip as cs  # noqa: E402
from reconfig.models.gingold_shell import ShellMesh, element_node_lists, shell_element_terms  # noqa: E402

from ring import Ring  # noqa: E402

NU = 0.373


def band(out, log):
    rod = np.pi ** 2 * (1 + NU)
    for n_w, W, ghost in ((2, 100, 1e-6), (2, 200, 1e-6), (2, 400, 1e-6), (4, 100, 1e-6), (2, 100, 1e-4),
                          (2, 100, 1e-8)):
        t0 = time.time()
        R = Ring("kinks", 8, W=W, n_w=n_w, start="band", ghost_ratio=ghost)
        args = (jnp.float64(0.0), jnp.float64(0.0))
        r = newton_minimize(R.energy, R.x_of(R.X_band), R.plan, args=args, gtol=1e-6 * (W / 100) ** 3, radius=1e-3,
                            max_steps=200)
        E = R.shell_E(r.x, 0.0, 0.0)
        idx = int(count_below(sparse_hessian(R.energy, jnp.asarray(r.x), R.plan, args), 0.0))
        out["band"].append(dict(n_w=n_w, W=W, ghost_ratio=ghost, E=E, rod=rod, ratio=E / rod,
                                E_ghost=R.ghost_energy(r.x, 0.0, 0.0), index=idx, converged=bool(r.converged),
                                grad_max=float(r.grad_max), seconds=time.time() - t0))
        log(f"band n_w {n_w} W {W} ghost {ghost:.0e}: E {E:.5f} (rod {rod:.5f}, +{100 * (E / rod - 1):.2f} %), ghost E "
            f"{out['band'][-1]['E_ghost']:.1e}, index {idx}, converged {r.converged} (|g| {r.grad_max:.1e})")


def _plan(mesh, free):
    dof_id = -np.ones(free.size, int)
    dof_id[free.ravel()] = np.arange(free.sum())
    e6 = element_node_lists(mesh)
    lists = np.stack([np.where(e6 >= 0, dof_id[3 * np.maximum(e6, 0) + c], -1) for c in range(3)],
                     axis=2).reshape(len(e6), -1)
    return rj.plan_sparse_hessian([lists], int(free.sum()), dof=1)


def _energies(mesh, g, Ey, t, ratio=1e-6):
    f = shell_element_terms(mesh, Ey * np.where(g.ghost, ratio, 1.0), NU, t)
    real = jnp.asarray(~g.ghost, float)

    def total(X):
        em, eb = f(X)
        return jnp.sum(em + eb)

    def strip(X):
        em, eb = f(X)
        return float(jnp.sum(real * (em + eb)))
    return total, strip


def twist_and_inplane(out, log, W=100):
    w = 1.0 / W
    t = w / 20
    Ey = 6 * (1 + NU) / (w * t ** 3)                     # GJ = E w t^3 / (6 (1 + nu)) = 1
    for n_w, n_seg, M in ((2, 1, 40), (2, 4, 10)):
        g = cs.ring_grid(n_seg, M, n_w, closed=False, ghost=True)
        s = 2 * w / (np.sqrt(3) * n_w)
        X = np.stack([g.u * s, -w / 2 + w * g.row / n_w, 0 * g.u], axis=1)
        Ls = X[:, 0].max()
        mesh = ShellMesh(X, g.tris)
        total, strip = _energies(mesh, g, Ey, t)
        Phi = 0.02
        Xt = X.copy()
        ends = (g.u == 0) | (g.u == g.u.max())
        for sel, ang in (((g.u == 0), -Phi / 2), ((g.u == g.u.max()), Phi / 2)):
            y = X[sel, 1]
            Xt[sel, 1] = y * np.cos(ang)
            Xt[sel, 2] = y * np.sin(ang)
        free = np.ones(X.shape, bool)
        free[ends, 1:] = False
        free[np.where(ends)[0][0], 0] = False
        idx = np.where(free.ravel())[0]
        Xt0 = jnp.asarray(Xt.ravel())

        def ef(x):
            return total(Xt0.at[idx].set(x).reshape(-1, 3))
        r = newton_minimize(ef, jnp.asarray(Xt.ravel()[idx]), _plan(mesh, free), gtol=1e-8, radius=1e-3, max_steps=300)
        ratio = strip(Xt0.at[idx].set(jnp.asarray(r.x)).reshape(-1, 3)) / (Phi ** 2 / (2 * Ls))
        out["twist"].append(dict(n_w=n_w, seams=n_seg - 1, length_in_w=Ls / w, ratio=ratio, grad_max=float(r.grad_max)))
        log(f"twisted strip, {n_seg - 1} seams, {Ls / w:.1f} w long: E / (GJ Phi^2 / 2L) = {ratio:.4f} (|g| {r.grad_max:.1e})")
    for n_w in (2, 4):
        N = 8
        M = int(round(np.sqrt(3) * n_w * W / 2 / N))
        g = cs.ring_grid(N, M, n_w, ghost=True)
        for Oc in (1.05, 0.95):
            Th = 2 * np.pi * Oc
            U = N * M
            th = Th * g.u / U
            r_ = 1.0 / Th + w / 2 - w * g.row / n_w
            lay = np.stack([r_ * np.cos(th), r_ * np.sin(th), 0 * th], axis=1)
            Xc = np.zeros((g.n_nodes, 3))
            Xc[g.glue] = cs.annulus_layout(g, 1 / (2 * np.pi), w)
            mesh = cs.closed_strip_mesh(lay, g, Xc)
            total, strip = _energies(mesh, g, Ey, t)
            free = np.ones(Xc.shape, bool)
            free[:, 2] = False
            free[0, :2] = False
            k2 = np.where((g.row == 0) & (g.u == U // 2))[0][0]
            free[g.glue[k2], 1] = False
            idx = np.where(free.ravel())[0]
            X0 = jnp.asarray(Xc.ravel())

            def ef(x):
                return total(X0.at[idx].set(x).reshape(-1, 3))
            r = newton_minimize(ef, jnp.asarray(Xc.ravel()[idx]), _plan(mesh, free), gtol=1e-8, radius=1e-3,
                                max_steps=100)
            Es = strip(X0.at[idx].set(jnp.asarray(r.x)).reshape(-1, 3))
            a_beam = (1 + NU) / 2 * 400
            ref = 0.5 * a_beam * (2 * np.pi) ** 2 * (Oc - 1) ** 2
            out["inplane"].append(dict(n_w=n_w, curvature_ratio=Oc, E=Es, a_beam=a_beam, a_shell=a_beam * Es / ref))
            log(f"planar ring, {n_w} rows, curvature ratio {Oc}: a = {a_beam * Es / ref:.1f} (beam theory {a_beam:.1f})")


def sheared(out, log, tau=1e-3):
    Ey, t = 3.0, 0.05
    D = Ey * t ** 3 / (12 * (1 - NU ** 2))
    g = cs.ring_grid(2, 20, 12, closed=False)
    ucen = g.u[g.tris].mean(axis=1)
    for gamma in (0.0, 0.2, 0.4, 0.577, 0.839, 1.19, 1.732):
        X0 = np.stack([g.u + gamma * g.row * np.sqrt(3) / 2, g.row * np.sqrt(3) / 2, 0 * g.u], axis=1)
        mesh = ShellMesh(X0, g.tris)
        # interior triangles, at least 3 cells away from the ends and the seams
        sel = mesh.has_outer.all(axis=1) & (np.min(np.abs(ucen[:, None] - np.array([[0.0, 20.0, 40.0]])), axis=1) > 3)
        c = X0[:, :2] - X0[:, :2].mean(axis=0)
        row = dict(gamma=gamma)
        for mode, z, exact in (("twist", tau * c[:, 0] * c[:, 1], (1 - NU) * tau ** 2),
                               ("bend along", 0.5 * tau * c[:, 0] ** 2, 0.5 * tau ** 2),
                               ("bend across", 0.5 * tau * c[:, 1] ** 2, 0.5 * tau ** 2)):
            X = X0.copy()
            X[:, 2] = z
            _, eb = shell_element_terms(mesh, Ey, NU, t, membrane=False)(jnp.asarray(X))
            row[mode] = float(np.asarray(eb)[sel].sum() / mesh.area[sel].sum()) / (D * exact)
        out["sheared"].append(row)
        log(f"sheared grid, gamma {gamma:.3f}: shell / Koiter energy density, twist {row['twist']:.4f}, bending along "
            f"{row['bend along']:.4f}, across {row['bend across']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("sheared",), help="run this part alone and add it to the stored file")
    a = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    path = HERE / "results" / "model_checks.json"
    if a.only == "sheared":
        out = json.loads(path.read_text())
        out["sheared"] = []
        sheared(out, log)
        out["sheared_seconds"] = time.time() - t0
        path.write_text(json.dumps(out, indent=1))
        return
    out = dict(band=[], twist=[], inplane=[], sheared=[])
    twist_and_inplane(out, log)
    band(out, log)
    sheared(out, log)
    out["seconds"] = time.time() - t0
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
