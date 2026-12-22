"""Euler buckling strains of the clamped beam against the classical values, with mesh refinement.

    python verification/plane_strain/check_buckling.py

The beam (L = 100 mm, t = 2 mm, both end edges clamped) is compressed by moving
one end by eps L. At each eps the compressed equilibrium is found by Newton
steps from the uniformly compressed beam. The eigenvalues of its Hessian cross
zero at the buckling strains; each crossing is located by the secant method on
the exact eigenvalue.

Classical values for a clamped-clamped Euler-Bernoulli beam (independent of the
modulus): eps_1 = 4 pi^2 I/(A L^2) = pi^2 t^2/(3 L^2) (symmetric mode),
eps_2 = 2.0457 eps_1 (antisymmetric mode, k L = 8.9868 from tan(kL/2) = kL/2),
eps_3 = 4 eps_1 (second symmetric mode). With Timoshenko's shear correction
(kappa = 5/6, G = mu, E' = 3.2 MPa): eps_T = eps / (1 + E' eps / (kappa G)).

1. eps_1 on the authors' mesh (99 x 4, every quad cut the same way, "up") and
   its refinements by 2, 4 and 8, and on checkerboard meshes ("alternate",
   100 x 4 and 200 x 8, symmetric under both mirrors). Linear triangles are too
   stiff in bending, so on a coarse mesh they buckle at a higher strain.
2. eps_2 and eps_3 on the checkerboard meshes.
3. The compressed state on the uniform-diagonal meshes is not straight: it
   bends antisymmetrically (the diagonals couple compression to shear). The
   antisymmetric mode is unchanged by the mesh's half-turn symmetry, so on these
   meshes its bifurcation (eps_2) is imperfect and has no clean crossing; the
   symmetric modes change sign under the half turn, so eps_1 and eps_3 stay
   clean. Part 3 measures this deflection.

Writes results/buckling.json.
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

from reconfig.models.plane_strain import ClampedBeam, plane_strain_modulus  # noqa: E402

MU, LAM, L, T = 1.0, 3.0, 100.0, 2.0
EP = plane_strain_modulus(MU, LAM)
EPS1 = np.pi ** 2 * T ** 2 / (3 * L ** 2)
RATIO2 = 8.9868189 ** 2 / (4 * np.pi ** 2)          # (kL)^2 / (2 pi)^2 = 2.0457
CLASSICAL = [EPS1, RATIO2 * EPS1, 4 * EPS1]


def timoshenko(eps):
    return eps / (1 + EP * eps / (5.0 / 6.0 * MU))


class Straight:
    """The straight equilibrium of a mesh and its lowest Hessian eigenvalues, against eps."""

    def __init__(self, nx, ny, diagonal):
        self.b = ClampedBeam(nx=nx, ny=ny, length=L, thickness=T, mu=MU, lam=LAM, diagonal=diagonal)
        self.plan = self.b.hessian_plan()
        self.calls = 0

    def state(self, eps):
        b = self.b
        X = b.mesh.X0.copy()
        X[:, 0] = -L / 2 + (X[:, 0] + L / 2) * (1 - eps)
        x0, xc = b.x_of(X), b.prescribed(X)
        x, gmax, _ = rj.newton_refine(b.energy, x0, self.plan, args=(jnp.asarray(xc),), gtol=2e-12,
                                      max_steps=30)
        return x, xc

    def eigs(self, eps, k=3):
        self.calls += 1
        x, xc = self.state(eps)
        H = rj.sparse_hessian(self.b.energy, jnp.asarray(x), self.plan, args=(jnp.asarray(xc),))
        w, V, index = rj.sparse_lowest_eigenvalues(H, k=k)
        return w, V, index, x, xc

    def crossing(self, mode, e0, e1, tol=1e-8):
        """Strain at which eigenvalue number ``mode`` (0-based) crosses zero (secant, safeguarded).

        Stops when the bracket is below ``tol`` x eps_1 or the eigenvalue has fallen to 1e-5 of
        its starting size (then the strain is known to about 1e-5 of the bracket); much closer
        to the crossing the straight state's Hessian is singular to rounding and Newton fails.
        The last secant step gives the returned strain.
        """
        f0 = self.eigs(e0)[0][mode]
        f1 = self.eigs(e1)[0][mode]
        if f0 * f1 > 0:
            raise RuntimeError(f"no sign change of eigenvalue {mode} between {e0} and {e1}: {f0}, {f1}")
        f_scale = max(abs(f0), abs(f1))
        for _ in range(60):
            e2 = e1 - f1 * (e1 - e0) / (f1 - f0)
            f2 = self.eigs(e2)[0][mode]
            if f2 * f1 < 0:
                e0, f0 = e1, f1
            else:                                    # Illinois modification keeps the bracket shrinking
                f0 *= 0.5
            e1, f1 = e2, f2
            if abs(e1 - e0) < tol * EPS1 or abs(f1) < 1e-5 * f_scale:
                return e1 - f1 * (e1 - e0) / (f1 - f0)
        raise RuntimeError("secant did not converge")

    def mode_parity(self, eps, mode):
        """Even/odd character of the transverse displacement of the mid-plane in a mode."""
        w, V, _, x, xc = self.eigs(eps)
        b = self.b
        U = np.zeros(2 * b.mesh.n_nodes)
        U[b.free_idx] = V[:, mode]
        U = U.reshape(-1, 2)
        mid = np.where(np.abs(b.mesh.X0[:, 1]) < 1e-9)[0]
        xs = b.mesh.X0[mid, 0]
        order = np.argsort(xs)
        v = U[mid[order], 1]
        even, odd = 0.5 * (v + v[::-1]), 0.5 * (v - v[::-1])
        return "symmetric" if np.linalg.norm(even) > np.linalg.norm(odd) else "antisymmetric", \
            float(min(np.linalg.norm(even), np.linalg.norm(odd)) / np.linalg.norm(v))


def main():
    rows, out = [], []
    # 1-2. buckling strains
    cases = [(99, 4, "up", 1), (198, 8, "up", 1), (396, 16, "up", 1), (792, 32, "up", 1),
             (100, 4, "alternate", 3), (200, 8, "alternate", 3)]
    for nx, ny, diagonal, n_modes in cases:
        t0 = time.time()
        s = Straight(nx, ny, diagonal)
        row = dict(nx=nx, ny=ny, diagonal=diagonal, n_unknowns=s.b.n_free, eps=[], parity=[], ratio=[])
        lo = 0.9 * EPS1
        for mode in range(n_modes):
            hi = 2.0 * CLASSICAL[mode]
            e = s.crossing(mode, max(lo, 0.9 * CLASSICAL[mode]), hi)
            par, mix = s.mode_parity(e, mode)
            row["eps"].append(e)
            row["parity"].append([par, mix])
            row["ratio"].append(e / CLASSICAL[mode])
            lo = e * 1.01
        row["seconds"] = time.time() - t0
        row["eigen_solves"] = s.calls
        rows.append(row)
        print(f"{diagonal:9s} {nx:4d} x {ny:2d}: " + "; ".join(
            f"eps_{k + 1} = {e:.6e} ({p[0]}, {e / CLASSICAL[k]:.4f} x classical)"
            for k, (e, p) in enumerate(zip(row["eps"], row["parity"]))) + f"  [{row['seconds']:.0f} s]", flush=True)
    # 3. antisymmetric deflection of the compressed state on uniform-diagonal meshes
    imperfection = []
    for nx, ny, diagonal in [(99, 4, "up"), (99, 4, "down"), (198, 8, "up"), (100, 4, "alternate")]:
        s = Straight(nx, ny, diagonal)
        b = s.b
        mid = np.where(np.abs(b.mesh.X0[:, 1]) < 1e-9)[0]
        mid = mid[np.argsort(b.mesh.X0[mid, 0])]
        for f in (0.5, 1.0, 2.0):
            x, xc = s.state(f * EPS1)
            w = b.X_of(x, xc)[mid, 1]
            even, odd = 0.5 * (w + w[::-1]), 0.5 * (w - w[::-1])
            k = int(np.argmax(np.abs(odd)))
            imperfection.append(dict(nx=nx, ny=ny, diagonal=diagonal, eps_over_classical=f,
                                     odd_max_mm=float(odd[k]), at_x=float(b.mesh.X0[mid[k], 0]),
                                     even_max_mm=float(np.abs(even).max())))
            print(f"{diagonal:9s} {nx:4d} x {ny:2d}, eps = {f} eps_1: mid-plane deflection odd part "
                  f"{odd[k]:+.3e} mm (largest, at x = {b.mesh.X0[mid[k], 0]:+.1f}), even part "
                  f"{np.abs(even).max():.1e} mm", flush=True)
    up = [r for r in rows if r["diagonal"] == "up"]
    rat = [r["ratio"][0] for r in up]
    eps_T = timoshenko(EPS1)
    out.append(("eps_1 converges towards the classical value under refinement (authors' pattern)",
                all(b < a for a, b in zip(rat, rat[1:])) and abs(up[-1]["eps"][0] / eps_T - 1) < 0.02,
                "eps_1 / classical = " + ", ".join(f"{v:.4f}" for v in rat) + f" for refinement 1, 2, 4, 8; "
                f"finest / Timoshenko-corrected ({eps_T:.5e}) = {up[-1]['eps'][0] / eps_T:.4f}"))
    a = up[0]
    out.append(("authors' mesh: locking raises eps_1 (measured, reported)", a["ratio"][0] > 1,
                f"eps_1 = {a['eps'][0]:.5e} = {a['ratio'][0]:.4f} x classical {EPS1:.5e}"))
    for r in rows:
        if r["diagonal"] == "alternate":
            out.append((f"checkerboard {r['nx']} x {r['ny']}: modes 1-3 are symmetric, antisymmetric, symmetric",
                        [p[0] for p in r["parity"]] == ["symmetric", "antisymmetric", "symmetric"],
                        ", ".join(f"{p[0]} (mixing {p[1]:.1e})" for p in r["parity"])
                        + f"; eps_2/eps_1 = {r['eps'][1] / r['eps'][0]:.4f} (classical {RATIO2:.4f}), "
                        f"eps_3/eps_1 = {r['eps'][2] / r['eps'][0]:.4f} (classical 4)"))
    au = [d for d in imperfection if d["diagonal"] == "up" and d["nx"] == 99]
    al = [d for d in imperfection if d["diagonal"] == "alternate"]
    out.append(("authors' mesh: the compressed state bends antisymmetrically; the checkerboard mesh does not",
                min(abs(d["odd_max_mm"]) for d in au) > 1e-4 and max(abs(d["odd_max_mm"]) for d in al) < 1e-10
                and max(d["even_max_mm"] for d in au) < 1e-10,
                "odd part " + ", ".join(f"{d['odd_max_mm']:+.2e}" for d in au) + " mm at 0.5, 1, 2 eps_1 "
                f"(checkerboard: below {max(abs(d['odd_max_mm']) for d in al):.0e} mm)"))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "buckling.json").write_text(json.dumps(dict(classical=CLASSICAL, timoshenko_eps1=eps_T,
                                                                    rows=rows, imperfection=imperfection),
                                                               indent=1))
    for name, ok, detail in out:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in out) else 1)


if __name__ == "__main__":
    main()
