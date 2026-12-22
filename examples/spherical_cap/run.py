"""Snap-through of a spherical cap: probe path, the three states and the path between them.

    python examples/spherical_cap/run.py                 # the paper's case (nu = -0.3), with checks
    python examples/spherical_cap/run.py --nu 0.3        # the same cap at nu = +0.3 (no inverted state)
    python examples/spherical_cap/run.py --nr 18 --jitter 0.3 --save states.npz

The cap of Panter et al., Commun. Phys. 2, 151 (2019), Suppl. Note 9 and
Suppl. Fig. 13: E = 71000 MPa, t = 0.7984 mm, R = 151 mm, alpha = 0.2 rad;
the rim is free to rotate with u_z = 0 and the apex is fixed in x-y. The
paper's FE model used nu = -0.3, chosen so that the cap has an inverted
local minimum. The shell is the Gingold discrete shell
(:mod:`reconfig.models.gingold_shell`). One more constraint is added: the y
displacement of one rim node on the +x axis is zero, which removes the
rigid rotation about the z axis (a zero mode) and changes nothing else.

1. Probe: the apex is lowered in steps (displacement control at a point;
   the paper used a hemispherical indenter); the force F = -dE/dz_apex and
   the energy are recorded against the apex position z_a, measured from the
   rim plane (as in Suppl. Fig. 13b-c).
2. Where F falls back through zero the probed state is a stationary state
   of the free cap; Newton steps on the exact sparse Hessian refine it to
   the transition state B, and its index is counted.
3. The inverted state C: the deepest probed state is released and relaxed.
4. The path: steepest descent from B, kicked both ways along its negative
   mode, ends in the rest state A and in C.

Energies are in N mm, forces in N, lengths in mm. Writes
results/panter_cap_<tag>.json and states_<tag>.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax as rj  # noqa: E402  (turns on 64-bit JAX first)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import ShellMesh, element_node_lists, shell_energy  # noqa: E402

E, T, R, ALPHA = 71000.0, 0.7984, 151.0, 0.2
Z_RIM = R * np.cos(ALPHA)
H0 = R - Z_RIM                                  # rest apex height above the rim, 3.0100 mm
DEFAULT = dict(nu=-0.3, nr=26, jitter=0.0, step=0.1)


def free_dof_plan(mesh, free):
    """A sparse-Hessian plan for a per-component free-dof mask (one unknown per
    pseudo-node, so mixed constraints such as a rim with only z fixed work)."""
    dof_id = -np.ones(free.size, int)
    dof_id[free.ravel()] = np.arange(free.sum())
    e6 = element_node_lists(mesh)
    lists = np.stack([dof_id[3 * e6 + c] for c in range(3)], axis=2).reshape(len(e6), -1)
    return rj.plan_sparse_hessian([lists], int(free.sum()), dof=1)


class Cap:
    def __init__(self, nu, n_rings, seed=1, jitter=0.0):
        X0, tris = meshes.spherical_cap(R=R, alpha=ALPHA, n_rings=n_rings, seed=seed, jitter=jitter)
        self.X0, self.mesh = X0, ShellMesh(X0, tris)
        rho = np.hypot(X0[:, 0], X0[:, 1])
        rim = np.abs(rho - R * np.sin(ALPHA)) < 1e-6 * R
        free = np.ones(X0.shape, bool)
        free[rim, 2] = False                      # rim: u_z = 0
        free[0, :2] = False                       # apex (node 0): fixed in x-y
        ang = np.where(rim, np.abs(np.arctan2(X0[:, 1], X0[:, 0])), np.inf)
        free[int(np.argmin(ang)), 1] = False      # no rigid rotation about z
        self.free = free
        keep = free.copy()
        keep[0, 2] = False                        # the probe sets the apex z
        X0f = jnp.asarray(X0).ravel()
        free_idx = jnp.asarray(np.where(free.ravel())[0])
        keep_idx = jnp.asarray(np.where(keep.ravel())[0])
        self.free_idx, self.keep_idx = np.asarray(free_idx), np.asarray(keep_idx)
        base = shell_energy(self.mesh, E, nu, T)
        self.G3 = jax.jit(jax.grad(base))

        def energy(x):
            return base(X0f.at[free_idx].set(x).reshape(-1, 3))

        def energy_probe(xk, za):                 # za is an argument: one compile for every step
            return base(X0f.at[keep_idx].set(xk).at[2].set(za).reshape(-1, 3))

        self.energy, self.energy_probe = energy, energy_probe
        self.H = rj.SparseHessian(energy, free_dof_plan(self.mesh, free))

    def full(self, x=None, xk=None, za=None):
        X = self.X0.ravel().copy()
        if x is not None:
            X[self.free_idx] = np.asarray(x)
        else:
            X[self.keep_idx] = np.asarray(xk)
            X[2] = za
        return X.reshape(-1, 3)

    def free_of(self, X):
        return jnp.asarray(np.asarray(X).ravel()[self.free_idx])

    def lowest(self, x, k=3):
        w, _, _ = self.H.lowest(jnp.asarray(x), k=k)
        return [float(v) for v in w]

    def index(self, x, w):
        """Negative eigenvalues below a small shift (round-off at a zero mode)."""
        return self.H.count_below(jnp.asarray(x), -1e-6 * max(abs(v) for v in w))


def profile(cap, X):
    """z - z_rim along the diameter y = 0 (nodes within half an edge of it)."""
    sel = np.abs(cap.X0[:, 1]) < 0.5 * np.median(cap.mesh.L)
    order = np.argsort(cap.X0[sel, 0])
    return X[sel][order, 0].tolist(), (X[sel][order, 2] - Z_RIM).tolist()


def run(nu=-0.3, nr=26, jitter=0.0, step=0.1, save=None, log=print):
    cap = Cap(nu, nr, jitter=jitter)
    log(f"cap: {len(cap.X0)} nodes, median edge {np.median(cap.mesh.L):.2f} mm, {int(cap.free.sum())} unknowns, "
        f"nu = {nu}")
    out = dict(nu=nu, n_rings=nr, jitter=jitter, n_nodes=len(cap.X0), median_edge_mm=float(np.median(cap.mesh.L)))

    # 1. probe
    zas = H0 - np.arange(0.0, H0 + 4.0 + 1e-9, step)
    xk = jnp.asarray(cap.X0.ravel()[cap.keep_idx])
    F, En, states = [], [], []
    t0 = time.time()
    for k, za in enumerate(zas):
        r = rj.minimize(cap.energy_probe, xk, args=(Z_RIM + za,), gtol=1e-6, max_step=0.5, max_iter=200_000)
        if not r.converged:
            raise RuntimeError(f"probe at z_a = {za:.2f}: {r.message}")
        xk = jnp.asarray(r.x)
        X = cap.full(xk=r.x, za=Z_RIM + za)
        F.append(-float(np.asarray(cap.G3(jnp.asarray(X)))[0, 2]))
        En.append(r.energy)
        states.append(X)
        if k % 10 == 0:
            log(f"  probe z_a = {za:+.2f} mm: F = {F[-1]:8.2f} N, E = {r.energy:8.2f} N mm "
                f"({time.time() - t0:.0f} s)")
    F, En = np.array(F), np.array(En)
    i_pk = next(i for i in range(1, len(F) - 1) if F[i] >= F[i + 1])     # first maximum: the snap limit
    log(f"probe: force maximum {F[i_pk]:.1f} N at z_a = {zas[i_pk]:.2f} mm")
    out["probe"] = dict(z_a=zas.tolist(), force_N=F.tolist(), energy=En.tolist(),
                        F_max=float(F[i_pk]), z_a_at_F_max=float(zas[i_pk]))

    # 2. B: the force falls back through zero after the maximum
    cross = [i for i in range(i_pk, len(F) - 1) if F[i] > 0 >= F[i + 1]]
    xb = Xb = None
    if not cross:
        log("probe: the force does not return to zero; no stationary state on the probe path")
    else:
        xb, g, n = cap.H.newton(cap.free_of(states[cross[0] + 1]), gtol=1e-7, max_steps=40)
        Xb = cap.full(x=xb)
        wb = cap.lowest(xb)
        out["B"] = dict(energy=float(cap.energy(jnp.asarray(xb))), z_a=float(Xb[0, 2] - Z_RIM), grad_max=g,
                        newton_steps=n, lowest_eigs=wb, index=cap.index(xb, wb), profile=profile(cap, Xb))
        log(f"B: E = {out['B']['energy']:.2f} N mm, z_a = {out['B']['z_a']:.3f} mm, index {out['B']['index']}, "
            f"|g| {g:.1e} after {n} Newton steps")

    # 3. C: release the deepest probed state
    r = rj.minimize(cap.energy, cap.free_of(states[-1]), gtol=1e-6, max_step=0.05, max_iter=200_000)
    Xc = cap.full(x=r.x)
    out["C"] = None
    if Xc[0, 2] - Z_RIM < 0:
        xc, g, _ = cap.H.newton(jnp.asarray(r.x), gtol=1e-7, max_steps=40)
        Xc = cap.full(x=xc)
        wc = cap.lowest(xc)
        out["C"] = dict(energy=float(cap.energy(jnp.asarray(xc))), z_a=float(Xc[0, 2] - Z_RIM), grad_max=g,
                        lowest_eigs=wc, index=cap.index(xc, wc), profile=profile(cap, Xc))
        log(f"C: E = {out['C']['energy']:.2f} N mm, z_a = {out['C']['z_a']:.3f} mm, index {out['C']['index']}")
    else:
        log(f"C: released from z_a = {zas[-1]:.2f} mm, the cap returns to z_a = {Xc[0, 2] - Z_RIM:.3f} mm; "
            "no inverted state")
    xa = cap.free_of(cap.X0)
    wa = cap.lowest(xa)
    out["A"] = dict(energy=0.0, z_a=H0, lowest_eigs=wa, index=cap.index(xa, wa), profile=profile(cap, cap.X0))

    # 4. the path from B
    mep_states, mep_energies = {}, {}
    if xb is not None and out["C"] is not None:
        _, v, _ = cap.H.lowest_mode(jnp.asarray(xb))
        out["MEP"] = {}
        for sgn in (+1, -1):
            d = rj.descent(cap.energy, np.asarray(xb) + sgn * 1e-2 * v, max_step=0.05, gtol=1e-6)
            za_path = [float(cap.full(x=p)[0, 2] - Z_RIM) for p in d.points]
            side = "to_C" if za_path[-1] < 0 else "to_A"
            keep = np.unique(np.linspace(0, len(d.points) - 1, 80).astype(int))
            mep_states[side] = np.array([cap.full(x=d.points[j]) for j in keep])
            mep_energies[side] = np.asarray(d.energies)[keep]
            out["MEP"][side] = dict(z_a=za_path, energy=[float(e) for e in d.energies],
                                    end_energy=float(d.energies[-1]), end_z_a=za_path[-1],
                                    converged=bool(d.end_converged))
            log(f"path {side}: ends at z_a = {za_path[-1]:.3f} mm, E = {float(d.energies[-1]):.3f} N mm")
    if save:
        extra = {"X_A": cap.X0}
        if Xb is not None:
            extra["X_B"] = Xb
        if out["C"] is not None:
            extra["X_C"] = Xc
        for side in mep_states:
            extra[f"mep_{side}_states"] = mep_states[side]
            extra[f"mep_{side}_energy"] = mep_energies[side]
        np.savez_compressed(save, X0=cap.X0, triangles=cap.mesh.triangles, probe_z_a=zas,
                            probe_states=np.array(states), probe_energy=En, probe_force=F, z_rim=Z_RIM, nu=nu, **extra)
        log(f"saved states to {save}")
    return out


def check(r):
    """(name, passed, detail) for every check, against expected.toml."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []

    def near(name, value):
        e = exp[name]
        tol = e["tol"] if "tol" in e else e["rtol"] * abs(e["value"])
        out.append((name, abs(value - e["value"]) <= tol, f"{value:.4g} vs {e['value']} +- {tol:.3g}"))

    out.append(("rest state A is a minimum", r["A"]["index"] == 0, f"index {r['A']['index']}"))
    b, c = r.get("B"), r.get("C")
    out.append(("the probe force returns to zero (state B exists)", b is not None, ""))
    out.append(("the released cap stays inverted (state C exists)", c is not None, ""))
    if b is None or c is None:
        return out
    out.append(("B has exactly one negative eigenvalue", b["index"] == 1, f"index {b['index']}"))
    out.append(("C has no negative eigenvalue", c["index"] == 0, f"index {c['index']}"))
    out.append(("B and C are stationary", max(b["grad_max"], c["grad_max"]) < 1e-6,
                f"|g| {b['grad_max']:.1e}, {c['grad_max']:.1e} N"))
    m = r["MEP"]
    ok = m["to_A"]["converged"] and m["to_C"]["converged"] and abs(m["to_A"]["end_energy"]) < 1e-3 \
        and abs(m["to_C"]["end_energy"] - c["energy"]) < 1e-3
    out.append(("descent from B ends in A and in C", ok,
                f"ends at E = {m['to_A']['end_energy']:.3g} and {m['to_C']['end_energy']:.2f} N mm"))
    near("F_max", r["probe"]["F_max"])
    near("z_F_max", r["probe"]["z_a_at_F_max"])
    near("E_B", b["energy"])
    near("z_B", b["z_a"])
    near("E_C", c["energy"])
    near("z_C", c["z_a"])
    return out


def plot(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, probe_c, mep_c = "#52514e", "#2a78d6", "#eb6834"
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    p = r["probe"]
    ax[0].plot(p["z_a"], p["force_N"], "-", color=probe_c, lw=2)
    ax[0].axhline(0, color=ink, lw=0.5)
    ax[0].set(xlabel="apex position z (mm)", ylabel="probe force (N)", xlim=(-4.2, 4.2),
              title=f"b  probe, nu = {r['nu']:g}")
    ax[1].plot(p["z_a"], p["energy"], "-", color=probe_c, lw=2, label="probe")
    for m in (r.get("MEP") or {}).values():
        ax[1].plot(m["z_a"], m["energy"], "-", color=mep_c, lw=2)
    if r.get("MEP"):
        ax[1].plot([], [], "-", color=mep_c, lw=2, label="path (descent from B)")
    for name in ("A", "B", "C"):
        s = r.get(name)
        if s:
            ax[1].plot(s["z_a"], s["energy"], "*", color="black", ms=11)
            ax[1].annotate(name, (s["z_a"], s["energy"]), xytext=(4, 6), textcoords="offset points", color=ink)
            ax[2].plot(*s["profile"], "-", lw=2, color=ink if name == "A" else (mep_c if name == "B" else probe_c),
                       label=name)
    ax[1].set(xlabel="apex position z (mm)", ylabel="energy (N mm)", xlim=(-4.2, 4.2), title="c  energy")
    ax[1].legend(frameon=False, fontsize=9)
    ax[2].set(xlabel="x (mm)", ylabel="z (mm)", title="d  profiles along y = 0")
    ax[2].legend(frameon=False, fontsize=9)
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nu", type=float, default=DEFAULT["nu"])
    ap.add_argument("--nr", type=int, default=DEFAULT["nr"], help="rings of nodes from the apex to the rim")
    ap.add_argument("--jitter", type=float, default=DEFAULT["jitter"], help="mesh irregularity (0 = regular rings)")
    ap.add_argument("--step", type=float, default=DEFAULT["step"], help="probe step (mm)")
    ap.add_argument("--save", default=None, help="also save the states (npz), e.g. for 3D playback")
    a = ap.parse_args()
    r = run(a.nu, a.nr, a.jitter, a.step, a.save)
    tag = f"nu{a.nu:+.2f}_nr{a.nr}" + (f"_j{a.jitter:g}" if a.jitter else "_j0")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"panter_cap_{tag}.json").write_text(json.dumps(r, indent=1))
    plot(r, HERE / f"states_{tag}.png")
    default = dict(nu=a.nu, nr=a.nr, jitter=a.jitter, step=a.step) == DEFAULT
    if default:
        res = check(r)
        width = max(len(n) for n, _, _ in res)
        print("\nchecks:")
        for n, ok, d in res:
            print(f"  {'PASS' if ok else 'FAIL'}  {n:<{width}}  {d}")
        if not all(ok for _, ok, _ in res):
            sys.exit(1)


if __name__ == "__main__":
    main()
