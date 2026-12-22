"""Acceptance C: cantilever benchmarks with the energy model.

E = 1, nu = 0.5, diameter 1, L = 100, as in the authors' cantilever
(stiffness per bond: kr = EA/l0, ks = 12EI/l0^3, kt = GJ/l0, kb = EI/l0).
Particle 0 is clamped (x and phi fixed); a tip load P along +y enters the
potential as -P y_tip; the equilibrium is found with reconfig.jax.minimize
over the free (x, phi), finished by Newton steps on the exact sparse
Hessian. The load is an argument of the energy (``args``), so one compiled
function serves every load of a given N.

References:
- small deflection (mu = P L^2/(EI) = 0.3, linear tip deflection 0.1 L):
  linear Euler-Bernoulli (tip P L^3/(3EI), energy P^2 L^3/(6EI)) and the
  elastica (the same load without the small-slope approximation);
- large deflection (mu = 1, 2, 5, 10): the elastica, solved here by
  shooting on theta'' = -mu cos(theta), theta(0) = 0, theta'(1) = 0, with
  x, y and the bending energy integrated in the same ODE, and checked
  against scipy's solve_bvp.

The ported force law and LAMMPS at an equilibrium: check_C_port.py.

Usage:  PYTHONPATH=src python check_C_cantilever.py [lmp-binary]
The LAMMPS binary is the first argument, else the environment variable LMP, else `lmp`
on the search path.
Writes runs/C/results.json and cantilever.png.
"""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

import reconfig.jax as rj
import jax.numpy as jnp
from reconfig.models.bpm_rod import (BPMBonds, axis_angle_lines, move_lines, read_lammps_dump,
                                     stiffness_from_material, write_lammps_data, write_lammps_input)

HERE = pathlib.Path(__file__).parent
LMP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                   else os.environ.get("LMP", "lmp"))
E, NU, D, L = 1.0, 0.5, 1.0, 100.0
I = np.pi / 64 * D ** 4
EI = E * I
NS = (4, 8, 16, 32, 64, 128)
MUS = (1.0, 2.0, 5.0, 10.0)


# -- the elastica -----------------------------------------------------------

def elastica(mu):
    """Cantilever elastica under a tip load, mu = P L^2/(EI), in units of L.

    Returns a dense solution s -> (theta, theta', x, y, e) on s in [0, 1],
    where e(1) is the bending energy in units of EI/L.
    """
    def rhs(s, u):
        th, k = u[0], u[1]
        return [k, -mu * np.cos(th), np.cos(th), np.sin(th), 0.5 * k * k]

    def shoot(k0):
        return solve_ivp(rhs, (0.0, 1.0), [0.0, k0, 0.0, 0.0, 0.0], dense_output=True,
                         rtol=1e-12, atol=1e-14)

    k0 = brentq(lambda k: shoot(k).y[1, -1], 1e-12, 2.0 * np.sqrt(2.0 * mu) + 4.0,
                xtol=1e-14, rtol=1e-15)
    sol = shoot(k0)
    # independent check: the same boundary-value problem by collocation
    s = np.linspace(0.0, 1.0, 401)
    u0 = np.zeros((5, s.size))
    u0[2] = s
    bvp = solve_bvp(lambda s, u: np.vstack(rhs(s, u)),
                    lambda a, b: np.array([a[0], b[1], a[2], a[3], a[4]]),
                    s, u0, tol=1e-10, max_nodes=200000)
    assert bvp.success and np.allclose(bvp.sol(1.0), sol.sol(1.0), rtol=1e-7, atol=1e-9), \
        (mu, bvp.sol(1.0), sol.sol(1.0))
    return sol.sol


# -- the BPM rod ------------------------------------------------------------

def cantilever(n_bonds):
    l0 = L / n_bonds
    return BPMBonds.straight_chain(n_bonds, l0=l0, **stiffness_from_material(E, NU, l0, D))


class Cantilever:
    """The rod with particle 0 clamped; unknowns z = (x, phi) of particles 1..N."""

    def __init__(self, n_bonds):
        self.N = n_bonds
        self.rod = rod = cantilever(n_bonds)
        n = len(rod.x0)
        Efun = rod.energy_fun()
        x_fixed = jnp.asarray(rod.x0[0])

        def energy(z, P):
            Z = jnp.reshape(z, (n - 1, 6))
            X = jnp.concatenate([x_fixed[None, :], Z[:, :3]])
            PHI = jnp.concatenate([jnp.zeros((1, 3)), Z[:, 3:]])
            return Efun(X, PHI) - P * X[-1, 1]

        self.energy = energy
        self.plan = rj.plan_sparse_hessian([rod.bonds[1:] - 1], n - 1, dof=6)
        self.z = jnp.asarray(np.concatenate([rod.x0[1:], np.zeros((n - 1, 3))], axis=1).ravel())

    def relax(self, P):
        """Equilibrium under P, warm-started from the last one."""
        r = rj.minimize(self.energy, self.z, args=(P,), gtol=1e-11, max_step=0.5 * L / self.N,
                        max_iter=20000, history=20)
        try:
            z, gmax, _ = rj.newton_refine(self.energy, r.x, self.plan, args=(P,), gtol=1e-14,
                                          max_steps=30)
        except RuntimeError:          # at round-off: keep the best Newton result
            z, gmax, _ = rj.newton_refine(self.energy, r.x, self.plan, args=(P,), gtol=1e-12,
                                          max_steps=30)
        self.z = jnp.asarray(z)
        Z = np.asarray(z).reshape(-1, 6)
        x = np.concatenate([self.rod.x0[:1], Z[:, :3]])
        phi = np.concatenate([np.zeros((1, 3)), Z[:, 3:]])
        return x, phi, gmax


def compare(x, phi, rod, sol, mu):
    """Tip and curve errors against the elastica (equal reference arc length)."""
    s = np.linspace(0.0, 1.0, len(x))
    ref = sol(s)                                         # rows: th, k, x, y, e
    tip = x[-1]
    ex, ey = ref[2, -1] * L, ref[3, -1] * L
    curve = float(np.max(np.hypot(x[:, 0] - ref[2] * L, x[:, 1] - ref[3] * L)))
    Ub = float(rod.bpm_energy(x, phi))
    Ue = float(ref[4, -1] * EI / L)
    return dict(mu=mu, tip_y=float(tip[1]), tip_x=float(tip[0]), elastica_y=float(ey),
                elastica_x=float(ex), rel_err_y=float(abs(tip[1] - ey) / ey),
                rel_err_x=float(abs(tip[0] - ex) / ex), curve_max_err_over_L=curve / L,
                energy=Ub, elastica_energy=Ue, rel_err_energy=abs(Ub - Ue) / Ue)


def lammps_residual(rod, x, q, P, work):
    """LAMMPS run 0 at (x, q): largest free force and torque residual, relative
    to P and P L."""
    work.mkdir(parents=True, exist_ok=True)
    write_lammps_data(work / "rod.lam", rod.x0, rod.bonds)
    write_lammps_input(work / "in.lmp", "rod.lam",
                       dict(kr=rod.kr, ks=rod.ks, kt=rod.kt, kb=rod.kb),
                       run_lines=move_lines(x) + axis_angle_lines(q))
    proc = subprocess.run([str(LMP), "-in", "in.lmp"], cwd=work, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr[-2000:])
    d = read_lammps_dump(work / "deformed.dump")[-1]
    F = np.stack([d["fx"], d["fy"], d["fz"]], 1)
    T = np.stack([d["tqx"], d["tqy"], d["tqz"]], 1)
    F[-1, 1] += P
    return float(np.abs(F[1:]).max() / P), float(np.abs(T[1:]).max() / (P * L))


def main():
    out = {"elastica": {}, "small": [], "large": [], "order": {}}
    sols = {mu: elastica(mu) for mu in (0.3,) + MUS}
    for mu, sol in sols.items():
        th, k, ex, ey, e = sol(1.0)
        out["elastica"][str(mu)] = dict(tip_y_over_L=ey, tip_drop_over_L=1 - ex,
                                        tip_angle=th, energy_EI_over_L=e)
        print(f"elastica mu = {mu:4.1f}: y/L = {ey:.6f}  1 - x/L = {1 - ex:.6f}  "
              f"tip angle = {th:.5f}  (linear EB y/L = {mu / 3:.6f})")

    print("\n== small deflection: mu = 0.3 (linear EB tip 0.1 L) ==")
    P = 0.3 * EI / L ** 2
    U_lin = P ** 2 * L ** 3 / (6 * EI)
    for N in NS:
        c = Cantilever(N)
        x, phi, gmax = c.relax(P)
        row = compare(x, phi, c.rod, sols[0.3], 0.3)
        row.update(N=N, grad_max=gmax, eb_tip=P * L ** 3 / (3 * EI), eb_energy=U_lin,
                   rel_err_y_vs_eb=abs(row["tip_y"] - 0.1 * L) / (0.1 * L),
                   rel_err_energy_vs_eb=abs(row["energy"] - U_lin) / U_lin)
        out["small"].append(row)
        print(f"N = {N:3d}: tip y = {row['tip_y']:.8f} (elastica {row['elastica_y']:.8f}, "
              f"rel {row['rel_err_y']:.1e}; vs linear EB {row['rel_err_y_vs_eb']:.2e})  "
              f"energy rel err vs elastica {row['rel_err_energy']:.1e}, "
              f"vs linear EB {row['rel_err_energy_vs_eb']:.2e}  |g| {gmax:.0e}")

    print("\n== large deflection: continuation in mu (steps of 0.25) ==")
    ramp = np.round(np.arange(0.25, max(MUS) + 1e-9, 0.25), 10)
    shapes = {}
    for N in NS:
        c = Cantilever(N)
        for mu in ramp:
            x, phi, gmax = c.relax(mu * EI / L ** 2)
            if mu in MUS:
                row = compare(x, phi, c.rod, sols[mu], float(mu))
                row.update(N=N, grad_max=gmax)
                out["large"].append(row)
                shapes[(N, float(mu))] = x[:, :2].tolist()
                print(f"N = {N:3d} mu = {mu:4.1f}: tip y = {row['tip_y']:.6f} "
                      f"(elastica {row['elastica_y']:.6f}, rel {row['rel_err_y']:.1e}), "
                      f"tip x rel {row['rel_err_x']:.1e}, curve {row['curve_max_err_over_L']:.1e} L, "
                      f"energy rel {row['rel_err_energy']:.1e}  |g| {gmax:.0e}")
    for mu in MUS:
        rows = [r for r in out["large"] if r["mu"] == mu]
        Ns = np.array([r["N"] for r in rows], float)
        err = np.array([r["rel_err_y"] for r in rows])
        sel = Ns >= 8
        order = float(-np.polyfit(np.log(Ns[sel]), np.log(err[sel]), 1)[0])
        out["order"][str(mu)] = order
        print(f"mu = {mu:4.1f}: tip-deflection error order in 1/N (fit N >= 8) = {order:.2f}")

    (HERE / "runs" / "C").mkdir(parents=True, exist_ok=True)
    (HERE / "runs" / "C" / "results.json").write_text(json.dumps(out, indent=1))
    plot(out, sols, shapes)
    return 0


def plot(out, sols, shapes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # fixed categorical order
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    s = np.linspace(0, 1, 400)
    for col, mu in zip(colors, MUS):
        ref = sols[mu](s)
        a.plot(ref[2], ref[3], color=col, lw=2)
        xy = np.array(shapes[(8, mu)]) / L
        a.plot(xy[:, 0], xy[:, 1], "o", color=col, ms=6, mfc="white", mew=1.5)
        a.annotate(f"μ = {mu:g}", (ref[2, -1], ref[3, -1]), xytext=(6, -4),
                   textcoords="offset points", color="#52514e", fontsize=9)
        rows = [r for r in out["large"] if r["mu"] == mu]
        b.loglog([r["N"] for r in rows], [r["rel_err_y"] for r in rows], "o-", color=col,
                 lw=2, ms=6, label=f"μ = {mu:g} (order {out['order'][str(mu)]:.2f})")
    a.plot([], [], "-", color="#52514e", lw=2, label="elastica")
    a.plot([], [], "o", color="#52514e", mfc="white", label="BPM, N = 8")
    a.set(xlabel="x / L", ylabel="y / L", title="Cantilever under a tip load", aspect="equal")
    a.legend(frameon=False, fontsize=9, loc="upper left")
    b.set(xlabel="number of bonds N", ylabel="relative error of tip deflection",
          title="Convergence to the elastica")
    b.legend(frameon=False, fontsize=9)
    for ax in (a, b):
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "cantilever.png", dpi=150)


if __name__ == "__main__":
    raise SystemExit(main())
