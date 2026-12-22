"""Checks of the corotational beam (beam.py) against closed-form solutions.

    python examples/signal_chain/verify_beam.py          # about 30 s on one core

1. Buckling of a straight column clamped at both ends: the end shortening at which the lowest (and the second)
   Hessian eigenvalue of the straight state crosses zero gives the axial force P1 = 4 pi^2 EI/L^2 (symmetric mode)
   and P2 = 8.183 pi^2 EI/L^2 (antisymmetric mode; (2 x 4.4934)^2 = 80.763). A slender column (L/t = 200) keeps the
   axial strain at buckling below 1e-4, so the inextensible formulas apply.
2. Cantilever under a tip force perpendicular to its axis (dead load), P L^2/EI = 1, 2, 5: tip displacements against
   the elastica theta'' = -mu cos(theta), theta(0) = 0, theta'(1) = 0, solved by shooting and checked against a
   collocation solution (scipy solve_bvp).
3. The unit's force against dV/dx: the reaction from automatic differentiation against central differences of the
   minimised energy along the displacement-controlled path (d = 17.5 mm).

Returns a list of (name, passed, detail) from check(); prints PASS or FAIL for each.
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq, minimize as sp_minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from beam import TiltedBeam  # noqa: E402
from reconfig.checks import compare  # noqa: E402

jax.config.update("jax_enable_x64", True)


# -- 1. buckling of a straight clamped-clamped column -----------------------------------------------------
def buckling_loads(n_el=40, slender=200.0):
    """Axial forces at which the first two Hessian eigenvalues of the straight compressed column vanish."""
    bm = TiltedBeam(t=7.0 / slender, theta0_deg=0.0, n_el=n_el, axial="linear")
    EI, EA, L = bm.E * bm.I, bm.E * bm.A, bm.L

    def straight(v0):
        # uniform shortening: interior nodes moved proportionally, no rotation (an equilibrium for any v0)
        s = np.linspace(0, 1, n_el + 1)[1:-1]
        z = np.zeros((n_el - 1, 3))
        z[:, 1] = -v0 * (1 - s)
        return z.ravel()

    def eig(v0, j):
        return np.linalg.eigvalsh(bm.hessian(straight(v0), 0.0, v0))[j]

    out = []
    for j in (0, 1):
        # P = EA v0/L; bracket around the closed form
        p_ref = (4 * np.pi ** 2 if j == 0 else (2 * 4.493409457909064) ** 2) * EI / L ** 2
        v_ref = p_ref * L / EA
        v_c = brentq(lambda v: eig(v, j), 0.5 * v_ref, 1.5 * v_ref, xtol=1e-14, rtol=1e-13)
        g = np.max(np.abs(bm.gradient(straight(v_c), 0.0, v_c)))
        out.append((EA * v_c / L, p_ref, g))
    return out


# -- 2. cantilever elastica -----------------------------------------------------------------------------------
def elastica(mu):
    """Tip (x, y)/L of a cantilever along x with a tip force mu EI/L^2 along y: shooting, checked by solve_bvp."""
    rhs = lambda s, u: [u[1], -mu * np.cos(u[0]), np.cos(u[0]), np.sin(u[0])]
    shoot = lambda k0: solve_ivp(rhs, (0, 1), [0.0, k0, 0.0, 0.0], rtol=1e-12, atol=1e-14)
    k0 = brentq(lambda k: shoot(k).y[1, -1], 1e-9, mu + 5.0, xtol=1e-14)
    tip = shoot(k0).y[2:, -1]
    s = np.linspace(0, 1, 201)
    u0 = np.zeros((4, s.size))
    u0[2] = s
    bvp = solve_bvp(lambda s, u: np.vstack(rhs(s, u)), lambda a, b: np.array([a[0], b[1], a[2], a[3]]), s, u0,
                    tol=1e-10, max_nodes=100000)
    if not bvp.success or not np.allclose(bvp.sol(1.0)[2:], tip, atol=1e-8):
        raise RuntimeError("the two elastica solutions disagree")
    return tip


def cantilever_tip(mu, n_el=40, slender=200.0):
    """Tip (x, y)/L of the corotational cantilever (same element energy as beam.py) under P = mu EI/L^2."""
    bm = TiltedBeam(t=7.0 / slender, theta0_deg=90.0, n_el=n_el, axial="linear")   # along +x from A
    EI, L = bm.E * bm.I, bm.L
    P = mu * EI / L ** 2
    X = jnp.asarray(bm.X)

    def energy(z):                      # nodes 1..n free (x, y, phi); node 0 clamped
        q = z.reshape(n_el, 3)
        pos = jnp.concatenate([X[:1], X[1:] + q[:, :2]], axis=0)
        phi = jnp.concatenate([jnp.zeros(1), q[:, 2]])
        e = jax.vmap(bm._element_energy)(pos[:-1], pos[1:], phi[:-1], phi[1:])
        return jnp.sum(e) - P * q[-1, 1]

    E, g, H = jax.jit(energy), jax.jit(jax.grad(energy)), jax.jit(jax.hessian(energy))
    z = np.zeros(3 * n_el)
    for frac in np.linspace(0.1, 1.0, 10):          # load in steps, each a trust-region Newton solve
        Pf = frac
        res = sp_minimize(lambda w: float(E(jnp.asarray(w)) + (1 - Pf) * P * w[-2]),
                          z, jac=lambda w: np.asarray(g(jnp.asarray(w))) + (1 - Pf) * P * np.eye(3 * n_el)[-2],
                          hess=lambda w: np.asarray(H(jnp.asarray(w))), method="trust-exact",
                          options={"gtol": 1e-13, "maxiter": 500})
        z = res.x
    q = z.reshape(n_el, 3)
    tip = (X[-1] + q[-1, :2]) / L
    return np.asarray(tip), float(np.max(np.abs(np.asarray(g(jnp.asarray(z))))))


# -- 3. force against dV/dx ---------------------------------------------------------------------------------
def force_consistency(d=17.5, dx=0.05, h=1e-3, samples=(0.1, 0.5, 1.5, 3.0, 4.5, 5.2, 5.8)):
    """Reaction from automatic differentiation against (V(x + h) - V(x - h)) / 2h at sample points of the path."""
    bm = TiltedBeam()
    v0 = (19.0 - d) / 2
    z, uB0 = bm.precompressed(v0)
    rng = np.random.default_rng(0)
    errs, fmax, x = [], 0.0, 0.0
    for xs in samples:
        while x < xs - 1e-12:                      # follow the path in steps of dx
            x = min(x + dx, xs)
            z, _ = bm.relax(z + 1e-7 * rng.standard_normal(z.size), uB0 - x, v0)
        F = -bm.reaction(z, uB0 - x, v0)
        Ep = bm.energy(bm.relax(z, uB0 - x - h, v0)[0], uB0 - x - h, v0)
        Em = bm.energy(bm.relax(z, uB0 - x + h, v0)[0], uB0 - x + h, v0)
        errs.append(abs((Ep - Em) / (2 * h) - F))
        fmax = max(fmax, abs(F))
    return float(max(errs)), fmax


def run():
    r = {"buckling": {n: buckling_loads(n_el=n) for n in (20, 40, 80)}, "cantilever": {}}
    for mu in (1.0, 2.0, 5.0):
        r["cantilever"][mu] = (cantilever_tip(mu), elastica(mu))
    r["force_err"], r["force_max"] = force_consistency()
    return r


def check(r):
    out = []
    b = r["buckling"]
    for j, (name, ref_text) in enumerate((("first", "4 pi^2 EI/L^2"), ("second", "80.763 EI/L^2"))):
        p40, ref, g40 = b[40][j]
        p80 = b[80][j][0]
        p20 = b[20][j][0]
        rich = (4 * p80 - p40) / 3                  # Richardson extrapolation for an O(h^2) error
        out.append(compare(f"clamped column, {name} buckling load, 40 and 80 elements extrapolated, against {ref_text}",
                           rich, ref, 5e-4, "axial strain at buckling (2 x 8e-5 for L/t = 200) and the remainder of "
                           "the extrapolation, below 5e-4", "closed form", relative=True, unit="N"))
        order = np.log2((p20 - ref) / (p40 - ref))
        out.append((f"clamped column, {name} buckling load: order of convergence from 20 to 40 elements",
                    order > 1.8, f"{order:.2f} (second order expected; limit 1.8); error with 40 elements "
                    f"{100 * (p40 / ref - 1):+.3f} %, with 80 elements {100 * (p80 / ref - 1):+.3f} %"))
    g = max(b[n][j][2] for n in b for j in (0, 1))
    out.append(("straight column is an equilibrium at the buckling loads", g < 1e-10,
                f"largest |grad| {g:.1e} N (limit 1e-10)"))
    for mu, ((tip, gmax), ref) in r["cantilever"].items():
        out.append(compare(f"cantilever P L^2/EI = {mu:g}: tip deflection y/L against the elastica", tip[1], ref[1],
                           2e-3, "discretisation (40 elements); reference to 1e-8", "elastica, shooting and solve_bvp",
                           relative=True))
        out.append(compare(f"cantilever P L^2/EI = {mu:g}: tip position x/L against the elastica", tip[0], ref[0],
                           2e-3, "discretisation (40 elements); reference to 1e-8", "elastica, shooting and solve_bvp",
                           relative=True))
    out.append(("beam force from automatic differentiation against dV/dx (d = 17.5 mm, 7 points of the path)",
                r["force_err"] < 1e-5 * r["force_max"] + 1e-9,
                f"largest difference {r['force_err']:.2e} N against central differences with step 1e-3 mm; limit "
                f"1e-5 of the largest force {r['force_max']:.4f} N (step error of the differences)"))
    return out


if __name__ == "__main__":
    res = check(run())
    for name, ok, detail in res:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
