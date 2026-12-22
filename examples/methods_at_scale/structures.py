"""The structures of the comparison, each with its verified states and the tools that judge an end point.

Each builder returns a :class:`Structure`: the energy as a JAX function of the unknowns (loads closed over), the
two verified minima A and B, the verified saddles, and

- ``newton(x)``: the common finish, Newton steps on the exact sparse Hessian of that example (its own solver and
  tolerance), to the nearest stationary point of any kind;
- ``index(x)``: the exact index (inertia of the sparse Hessian) and the lowest eigenpair;
- ``descend(x, v)``: the two minima reached by sliding downhill from x +- kick v (that example's own descent);
- ``identify(x)``: the name of the reference point within ``tol_pos`` of x, or None.

Builders: ``truss`` (2 unknowns, the known-answer case), ``beam`` (980), ``ribbon`` (3160), ``cylinder`` (32,400).
References are cached in runs/refs_<name>.npz (git-ignored) after their verification by ``references.py``.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reconfig.jax.hessian import LowestModeConvergenceError  # noqa: E402
import reconfig.jax as rj  # noqa: E402  (64-bit JAX)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

RUNS = HERE / "runs"


class CountingSparseHessian(rj.SparseHessian):
    """Count sparse Hessian work, including block solves after an unconfirmed mode."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.assemblies = self.factorisations = self.fallbacks = 0
        self.per_assembly = self.plan.n_colors * self.plan.dof

    def values(self, x):
        self.assemblies += 1
        return super().values(x)

    def _factor(self, vals, sigma):
        self.factorisations += 1
        return super()._factor(vals, sigma)

    def lowest_mode(self, x, v0=None, sigma=None, **kw):
        # A climb can use an approximate mode in the library. This benchmark
        # instead requires a confirmed mode and counts the cost of recovery.
        kw["require_converged"] = True
        try:
            return super().lowest_mode(x, v0=v0, sigma=sigma, **kw)
        except LowestModeConvergenceError:
            self.fallbacks += 1
            values, vectors, _ = self.lowest(x, k=1)
            lam = float(values[0])
            shift = lam - 0.5 * abs(lam) if lam < 0 else -1e-12
            return lam, np.asarray(vectors[:, 0]), shift

    def hvp_equivalent(self):
        return self.assemblies * self.per_assembly


class DenseCountingHessian:
    """The same interface for a tiny model (the truss): dense Hessian, exact eigenpairs."""

    def __init__(self, energy):
        self.H = jax.jit(jax.hessian(energy))
        self.assemblies = self.factorisations = 0
        self.per_assembly = 2

    def lowest_mode(self, x, v0=None, sigma=None, **kw):
        self.assemblies += 1
        w, V = np.linalg.eigh(np.asarray(self.H(jnp.asarray(x))))
        return float(w[0]), V[:, 0], (-1e-12 if w[0] >= 0 else float(w[0]))

    def hvp_equivalent(self):
        return self.assemblies * self.per_assembly


@dataclass
class Structure:
    name: str
    energy: Callable                      # x -> E (JAX, traceable)
    A: str
    B: str
    points: dict                          # name -> x (verified stationary points: minima and saddles)
    indices: dict                         # name -> exact index
    newton: Callable                      # x -> dict(x, converged, gmax, steps, hessians, message)
    index: Callable                       # x -> (index, lowest eigenvalue, its unit eigenvector)
    descend: Callable                     # (x, v) -> (end_plus, end_minus): relaxed minima (arrays) or None
    gtol_newton: float                    # the example's tolerance on max |dE/dx_i| for a stationary point
    modes: Callable = None                # (x, k) -> (eigenvalues, eigenvectors as columns): the k softest, exact
    notes: dict = field(default_factory=dict)

    def __post_init__(self):
        self.E = jax.jit(self.energy)
        self.G = jax.jit(jax.grad(self.energy))
        self.n = int(np.asarray(self.points[self.A]).size)
        self.D = float(np.linalg.norm(self.points[self.B] - self.points[self.A]))
        self.tol_pos = 1e-3 * self.D

    def identify(self, x):
        best, dist = None, np.inf
        for k, y in self.points.items():
            d = float(np.linalg.norm(np.asarray(x) - y))
            if d < dist:
                best, dist = k, d
        return (best if dist <= self.tol_pos else None), dist


# ---------------------------------------------------------------------------------------------------------------
# the von Mises truss (2 unknowns): the known-answer case, JAX version of examples/von_mises_truss/model.py
# ---------------------------------------------------------------------------------------------------------------

def truss_energy(h=3.5, l1=5.0, l2=7.0, k1=0.1, k2=0.08, kt1=0.1, kt2=0.08):
    t1r, t2r = np.arcsin(h / l1), np.arcsin(h / l2)
    y_max = min(l1, l2)

    def energy(X):
        x, y = X[0], X[1]
        ok = jnp.abs(y) < y_max
        ys = jnp.where(ok, y, 0.0)
        t1, t2 = jnp.arcsin(ys / l1), jnp.arcsin(ys / l2)
        s1 = x - l1 * jnp.cos(t1) + l1 * np.cos(t1r)
        s2 = -x - l2 * jnp.cos(t2) + l2 * np.cos(t2r)
        e = 0.5 * k1 * s1 ** 2 + 0.5 * k2 * s2 ** 2 + 0.5 * kt1 * (t1 - t1r) ** 2 + 0.5 * kt2 * (t2 - t2r) ** 2
        return jnp.where(ok, e, jnp.inf)
    return energy


def _dense_tools(energy, gtol):
    G = jax.jit(jax.grad(energy))
    Hf = jax.jit(jax.hessian(energy))

    def newton(x, max_steps=50):
        x = np.asarray(x, float)
        for k in range(max_steps + 1):
            g = np.asarray(G(jnp.asarray(x)))
            gm = float(np.max(np.abs(g)))
            if gm <= gtol:
                return dict(x=x, converged=True, gmax=gm, steps=k, hessians=k, message="")
            if not np.all(np.isfinite(g)):
                break
            x = x - np.linalg.solve(np.asarray(Hf(jnp.asarray(x))), g)
        return dict(x=x, converged=False, gmax=float("nan"), steps=max_steps, hessians=max_steps,
                    message="Newton did not converge")

    def index(x):
        w, V = np.linalg.eigh(np.asarray(Hf(jnp.asarray(x))))
        return int(np.sum(w < 0)), float(w[0]), V[:, 0]

    def descend(x, v, kick):
        ends = []
        for s in (1.0, -1.0):
            r = rj.minimize(energy, jnp.asarray(np.asarray(x) + s * kick * v), gtol=gtol, max_step=0.01 * kick * 100,
                            max_iter=100_000)
            ends.append(newton(r.x)["x"] if r.converged else None)
        return tuple(ends)
    return newton, index, descend


def truss(h=3.5):
    energy = truss_energy(h)
    gtol = 1e-12
    newton, index, descend = _dense_tools(energy, gtol)
    S1 = newton(np.array([0.0, h]))["x"]
    S2 = newton(np.array([0.0, -h]))["x"]
    # T: Newton from the point of highest energy on the segment S2-S1 (verified below: index 1, joins S1 and S2)
    ts = np.linspace(0, 1, 401)
    E = jax.jit(energy)
    seg = [float(E(jnp.asarray(S2 + t * (S1 - S2)))) for t in ts]
    T = newton(S2 + ts[int(np.argmax(seg))] * (S1 - S2))["x"]
    D = float(np.linalg.norm(S1 - S2))
    pts = dict(S1=S1, S2=S2, T=T)
    Hf = jax.jit(jax.hessian(energy))

    def modes(x, k):
        w, V = np.linalg.eigh(np.asarray(Hf(jnp.asarray(x))))
        return w[:k], V[:, :k]
    st = Structure(f"truss h={h}", energy, "S2", "S1", pts, {k: index(v)[0] for k, v in pts.items()}, newton, index,
                   lambda x, v: descend(x, v, 1e-3 * D), gtol, modes)
    st.counting_hessian = lambda: DenseCountingHessian(energy)
    return st


# ---------------------------------------------------------------------------------------------------------------
# the clamped buckled beam (980 unknowns): examples/buckled_beam, 1 % compression, the authors' mesh
# ---------------------------------------------------------------------------------------------------------------

def beam():
    sys.path.insert(0, str(ROOT / "examples" / "buckled_beam"))
    import beam as bm
    c = bm.Case(strain=0.01)
    d = np.load(ROOT / "examples" / "buckled_beam" / "runs" / "states_authors.npz")
    pts = {k: d["flat__" + k] for k in ("S1", "S2", "T", "T_mirror", "Sigma")}
    xcj = c.xcj
    energy = (lambda x: c.beam.energy(x, xcj))

    def newton(x):
        try:
            xs, g, n = c.newton_damped(np.asarray(x), max_steps=80)
            return dict(x=xs, converged=True, gmax=g, steps=n, hessians=n, message="")
        except RuntimeError as ex:
            return dict(x=np.asarray(x), converged=False, gmax=float("nan"), steps=80, hessians=80, message=str(ex))

    def index(x):
        idx, w, V = c.index(np.asarray(x), k=2)
        return int(idx), float(w[0]), np.asarray(V[:, 0])

    def descend(x, v):
        out = c.descend(np.asarray(x), np.asarray(v) / np.linalg.norm(v), kick=1.0)
        return out[1]["end"], out[-1]["end"]

    def modes(x, k):
        idx, w, V = c.index(np.asarray(x), k=k)
        return np.asarray(w), np.asarray(V)

    st = Structure("beam", energy, "S1", "S2", pts, {}, newton, index, descend, bm.GTOL, modes,
                   notes=dict(case=c.label))
    st.case = c
    st.counting_hessian = lambda: CountingSparseHessian(c.E, c.plan)
    return st


# ---------------------------------------------------------------------------------------------------------------
# the magnetic strip (3160 unknowns): examples/magnetic_ribbon, no field, states C and L
# ---------------------------------------------------------------------------------------------------------------

def ribbon(compute_saddle=False, log=print):
    sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))
    import ribbon as rb
    import solvers
    import saddles
    import landscape_tools as lt
    S = np.load(ROOT / "examples" / "magnetic_ribbon" / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    h0, c0 = r.field(0.0, 0.0), r.coeff["flat"]
    args = (h0, c0)
    energy = (lambda u: r.energy(u, h0, c0))
    cache = RUNS / "refs_ribbon.npz"
    if cache.exists() and not compute_saddle:
        d = np.load(cache)
        pts = {k: d[k] for k in d.files}
    else:
        pts = {}
        for name in ("C", "L"):
            res = N.newton_minimize(np.asarray(r.u_of(S[f"X_{name}"])), args, gtol=1e-8, max_step=0.05)
            pts[name] = res.x
            log(f"ribbon {name}: E = {res.energy:.6f}, |g| {res.grad_max:.2e}, {res.message}")
        # the C-L saddle by the example's route (c) (methods_run.py, case "zero"): C followed in the strength of the
        # left pattern's field at 180 deg to its fold, the saddle found next to it, followed back to b = 0
        cc = r.coeff["left"]
        targets = list(np.round(np.arange(0.00025, 0.0100001, 0.00025), 6))
        f = lt.continuation(r, N, pts["C"], cc, "b", 180.0, [0.0] + targets, eig=False)
        fo = f["fold"]
        p_a = fo["phi_exists"] - 1e-4
        fa0 = lt.continuation(r, N, fo["u_last"], cc, "b", 180.0, [fo["phi_exists"], p_a], eig=False)
        res_s, rec = saddles.saddle_near_minimum(N, fa0["u_end"], (r.field(p_a, 180.0), cc))
        rows, u_ts, p_end, reason, nG, nH = saddles.follow_saddle(r, N, res_s.x, cc, "b", 180.0, [p_a, 0.0])
        res_t, idx_t, w_t, _ = saddles.refine(N, u_ts, args)
        log(f"ribbon C-L saddle (route c): fold at b = {fo['phi_exists']}, followed to b = {p_end} ({reason}); "
            f"E = {res_t.energy:.6f}, index {idx_t}, |g| {res_t.grad_max:.2e}")
        pts["TS"] = res_t.x

    def newton(x):
        res, idx, w, V = saddles.refine(N, np.asarray(x), args)
        return dict(x=res.x, converged=bool(res.converged), gmax=res.grad_max, steps=res.steps, hessians=res.n_hess,
                    message=res.message)

    def index(x):
        idx, w, V = N.index(np.asarray(x), args, k=1)
        return int(idx), float(w[0]), np.asarray(V[:, 0])

    def descend(x, v):
        ends = []
        v = np.asarray(v) / np.max(np.abs(v))
        for s in (1.0, -1.0):
            P, Es, info = lt.slide(N, np.asarray(x) + s * 0.05 * v, args)
            res = N.newton_minimize(P[-1], args, gtol=1e-6, max_step=0.05)
            ends.append(res.x if res.converged else None)
        return tuple(ends)

    def modes(x, k):
        idx, w, V = N.index(np.asarray(x), args, k=k)
        return np.asarray(w), np.asarray(V)

    st = Structure("ribbon", energy, "C", "L", pts, {}, newton, index, descend, 1e-6, modes)
    st.r, st.N = r, N
    st.counting_hessian = lambda: CountingSparseHessian(energy, r.plan())
    return st


# ---------------------------------------------------------------------------------------------------------------
# the cylinder (32,400 unknowns): examples/cylinder_buckling, the authors' case (GPU)
# ---------------------------------------------------------------------------------------------------------------

def cylinder(compute=False, log=print):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cylinder_run", ROOT / "examples" / "cylinder_buckling" / "run.py")
    cyl_run = importlib.util.module_from_spec(spec)          # loaded by path: this folder has its own run.py
    spec.loader.exec_module(cyl_run)
    # keep the compiled-code cache in runs/ (the cylinder example's run.py sets one in the user's cache folder)
    jax.config.update("jax_compilation_cache_dir", str(RUNS / "jax-cache"))
    m = cyl_run.Model(3.0, 100, cyl_run.LAM_AUTHORS_RUN)
    cache = RUNS / "refs_cylinder.npz"
    if cache.exists() and not compute:
        d = np.load(cache)
        pts = {k: d[k] for k in d.files}
    else:
        start = os.environ.get("CYLINDER_CLIMBING_IMAGE")
        if not start:
            raise SystemExit("Set CYLINDER_CLIMBING_IMAGE to a text file with node positions close to the transition "
                             "state (11000 x 3 values). The stored runs used the authors' file, which is not public.")
        # steps 1 and 2 of run.py (the two minima); the transition state by Newton from the authors' stored
        # climbing image (11000 nodes x 3, one value per line; their data, not included here), with which
        # the example's README compares its own (4.7e-5 apart). (run.py's own route, string + climb + Newton,
        # stopped on 22 Nov 2026 with Newton diverging from the first climb; see the record.)
        from reconfig.models.lattice_shell import add_dimple, compress
        t = time.time()
        a = rj.find_minimum(m.energy, jnp.asarray(m.x_of(m.X_start)), gtol=cyl_run.GTOL, max_step=0.25)
        X = compress(add_dimple(m.cyl, m.cyl.X0, **cyl_run.DIMPLE), m.lam)
        b = rj.find_minimum(m.energy, jnp.asarray(m.x_of(X)), gtol=cyl_run.GTOL, max_step=0.25)
        ci = np.loadtxt(start).reshape(-1, 3)
        xs, g, n_ = m.hess.newton(jnp.asarray(m.x_of(ci)), gtol=cyl_run.GTOL, max_steps=30)
        log(f"cylinder: unbuckled E = {a.energy:.10f}, dimple E = {b.energy:.10f}; TS by Newton from the authors' "
            f"climbing image ({n_} steps, |g| {g:.2e}; start {np.linalg.norm(np.asarray(xs) - m.x_of(ci)):.2e} away)"
            f" in {time.time() - t:.0f} s")
        pts = dict(unbuckled=np.asarray(a.x), dimple=np.asarray(b.x), TS=np.asarray(xs))
    gtol = cyl_run.GTOL

    def newton(x, max_steps=30):
        try:
            xs, g, n = m.hess.newton(jnp.asarray(x), gtol=gtol, max_steps=max_steps)
            return dict(x=np.asarray(xs), converged=True, gmax=g, steps=n, hessians=n, message="")
        except RuntimeError as ex:
            return dict(x=np.asarray(x), converged=False, gmax=float("nan"), steps=max_steps, hessians=max_steps,
                        message=str(ex))

    def index(x):
        w, V, idx = m.hess.lowest(jnp.asarray(x), k=1)
        return int(idx), float(w[0]), np.asarray(V[:, 0])

    def descend(x, v):
        ends = []
        for s in (1.0, -1.0):
            d = rj.descent(m.energy, jnp.asarray(np.asarray(x) + s * 1e-3 * np.asarray(v)), max_step=0.025, gtol=gtol)
            if d.end_converged:
                ends.append(np.asarray(d.points[-1]))
                continue
            # the recorded path stopped at its step limit (100,000 steps of memory-1 L-BFGS): finish the slide with
            # L-BFGS (memory 10, the same step cap) from where it stopped (added 22 Nov 2026, see the record)
            r = rj.minimize(m.energy, jnp.asarray(d.points[-1]), gtol=gtol, max_step=0.025, max_iter=200_000)
            ends.append(np.asarray(r.x) if r.converged else None)
        return tuple(ends)

    def modes(x, k):
        w, V, idx = m.hess.lowest(jnp.asarray(x), k=k)
        return np.asarray(w), np.asarray(V)

    st = Structure("cylinder", m.energy, "unbuckled", "dimple", pts, {}, newton, index, descend, gtol, modes)
    st.model = m
    st.counting_hessian = lambda: CountingSparseHessian(m.energy, m.plan)
    return st


BUILDERS = dict(truss=truss, beam=beam, ribbon=ribbon, cylinder=cylinder)
