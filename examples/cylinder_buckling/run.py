"""Buckling of a compressed cylindrical shell: states, transition state, path.

    python examples/cylinder_buckling/run.py            # A0 = 3, lambda = 0.999, checks
    python examples/cylinder_buckling/run.py --plot     # also save figures
    python examples/cylinder_buckling/run.py --lam 0.9986 --aspect 0.8 --nx 250

Reproduces the unbuckled-to-single-dimple transition of Panter et al.,
Commun. Phys. 2, 151 (2019), with the authors' mesh and energy, and checks
the result against the outputs of the authors' code. Needs JAX; a GPU makes
it take minutes instead of hours.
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
sys.path.insert(0, str(HERE))

import reconfig.jax as rj  # noqa: E402  (turns on 64-bit JAX first)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

# Keep compiled functions on disk: later runs skip most of the compilation.
jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "reconfig-jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)

from reconfig.models.lattice_shell import add_dimple, compress, energy_terms, make_cylinder  # noqa: E402

# The authors' run (their data.f90) sets squash_factor = 0.999 as a
# single-precision literal, 0.999000013, and stores states with ten
# significant digits, which puts the end rings at y = +-149.8500019. Their
# string run, the reference here, used exactly these end positions.
LAM_AUTHORS_RUN = 149.8500019 / 150.0

# Settings of the authors' run: dimple at theta = 0, y = 0 (depth 5 to 15
# all give the same minimum here); string of 10 images, 20 iterations, 100
# L-BFGS steps per image per iteration, step cap 0.25 -> 0.00025.
DIMPLE = dict(theta_deg=0.0, y=0.0, depth=10.0)
STRING = dict(n_images=10, n_steps=20, relax_iter=100)
GTOL = 1e-8          # largest gradient component, E_r per mesh unit (the code's
                     # RMS criterion 1e-6 on 100 E_r is 1e-8 here)


class Model:
    """The cylinder's energy as a function of the free nodal coordinates."""

    def __init__(self, aspect: float, nx: int, lam: float):
        self.cyl = cyl = make_cylinder(aspect_ratio=aspect, nx=nx)
        self.lam = lam
        free = np.ones(cyl.n_nodes, bool)
        free[cyl.fixed] = False
        self.free = free
        self.X_start = compress(cyl.X0, lam)
        Xfix = jnp.asarray(self.X_start)
        fidx = jnp.asarray(np.where(free)[0])
        terms = energy_terms(cyl)

        def energy(x):
            X = Xfix.at[fidx].set(x.reshape(-1, 3))
            e_s, e_b = terms(X)
            return e_s + e_b

        self.energy = energy
        self.E = jax.jit(energy)
        newid = -np.ones(cyl.n_nodes, int)
        newid[free] = np.arange(free.sum())
        self.plan = rj.plan_sparse_hessian([newid[cyl.bonds], newid[cyl.dihedrals]],
                                           int(free.sum()))
        # Exact sparse Hessian, assembled and factorised on the GPU (cuDSS) when
        # there is one, else on the CPU (SuperLU).
        self.hess = rj.SparseHessian(energy, self.plan)

    def x_of(self, X):
        return np.asarray(X)[self.free].ravel()

    def X_of(self, x):
        X = self.X_start.copy()
        X[self.free] = np.asarray(x).reshape(-1, 3)
        return X

    def index(self, x, k=3):
        w, _, idx = self.hess.lowest(x, k=k)
        return idx, w


def path_coordinate(model: Model, xs, x_ref) -> np.ndarray:
    """The paper's s/R0 (Eq. 1): sum over nodes of |a_i - a_i^0|, over R0."""
    d = np.linalg.norm((np.asarray(xs) - x_ref).reshape(len(xs), -1, 3), axis=2)
    return d.sum(axis=1) / model.cyl.radius


def run(aspect: float = 3.0, nx: int = 100, lam: float = LAM_AUTHORS_RUN, log=print):
    t0 = time.time()
    m = Model(aspect, nx, lam)
    cyl = m.cyl
    r = dict(aspect=aspect, nx=nx, lam=lam, n_nodes=cyl.n_nodes, n_unknowns=int(3 * m.free.sum()),
             control_ratio=cyl.control_ratio, notes=[])
    log(f"cylinder A0 = {aspect}, lambda = {lam:.10f}, {cyl.n_nodes} nodes "
        f"({r['n_unknowns']} unknowns), control ratio {cyl.control_ratio:.3g}")

    # Step 0. The mesh is the authors' (counts and rest geometry), and the
    # energy is smooth: a finite difference along a random direction matches
    # the automatic gradient.
    r["mesh"] = dict(n_bonds=len(cyl.bonds), n_dihedrals=len(cyl.dihedrals),
                     r0=sorted(set(np.round(cyl.r0, 13))),
                     phi0_deg=sorted(set(np.round(np.degrees(np.abs(cyl.phi0)), 12))))
    x_rest = m.x_of(cyl.X0)
    r["E_rest"] = float(jax.jit(lambda X: sum(energy_terms(cyl)(X)))(jnp.asarray(cyl.X0)))
    rng = np.random.default_rng(0)
    xp = m.x_of(m.X_start) + 0.05 * rng.standard_normal(r["n_unknowns"])
    v = rng.standard_normal(xp.size)
    v /= np.linalg.norm(v)
    h = 1e-5
    fd = (float(m.E(jnp.asarray(xp + h * v))) - float(m.E(jnp.asarray(xp - h * v)))) / (2 * h)
    ad = float(jnp.dot(jax.grad(m.energy)(jnp.asarray(xp)), jnp.asarray(v)))
    r["grad_check"] = abs(fd - ad) / max(abs(ad), 1e-300)
    del x_rest

    # Step 1. The unbuckled state: compress uniformly and relax.
    t = time.time()
    a = rj.find_minimum(m.energy, jnp.asarray(m.x_of(m.X_start)), gtol=GTOL, max_step=0.25)
    r["E_unbuckled"] = a.energy
    r["index_unbuckled"], r["eig_unbuckled"] = m.index(a.x)
    log(f"1. unbuckled: E_r = {a.energy:.10f} (index {r['index_unbuckled']}, "
        f"{a.iterations} steps, {time.time() - t:.1f} s)")

    # Step 2. A single dimple: push one in, relax.
    t = time.time()
    X = compress(add_dimple(cyl, cyl.X0, **DIMPLE), lam)
    b = rj.find_minimum(m.energy, jnp.asarray(m.x_of(X)), gtol=GTOL, max_step=0.25)
    r["E_dimple"] = b.energy
    r["index_dimple"], r["eig_dimple"] = m.index(b.x)
    log(f"2. single dimple: E_r = {b.energy:.10f} (index {r['index_dimple']}, "
        f"{b.iterations} steps, {time.time() - t:.1f} s)")
    if np.linalg.norm(b.x - a.x) < 1e-3 * cyl.radius:
        r["notes"].append("the dimple relaxed back to the unbuckled state")
        return r

    # Step 3. The string between them.
    t = time.time()
    st = rj.string_method(m.energy, a.x, b.x, **STRING)
    r["string_energies"] = st.energies.tolist()
    r["string_max_history"] = st.max_energy_history
    log(f"3. string: highest image {st.highest}, E_r = {st.energies.max():.7f} "
        f"({time.time() - t:.1f} s)")

    # Step 4. Climb from the highest image along the softest mode, then finish
    # with Newton steps and verify: exactly one negative eigenvalue. Newton
    # goes to the nearest stationary point of any kind, and here a
    # higher-order saddle lies 7e-5 above the transition state, so if Newton
    # lands on the wrong kind, climb closer and try again.
    t = time.time()
    x, tau, steps = st.images[st.highest], st.tangent(), 0
    r["climb_attempts"] = []
    for gtol_climb in (1e-4, 1e-5, 1e-6, 1e-7, GTOL):
        c, _, tau = rj.climb(m.energy, x, tau, gtol=gtol_climb, hessian=m.hess)
        steps += c.iterations
        x = c.x
        if not c.converged:
            raise RuntimeError(f"climb failed: {c.message}")
        x_ts, gmax, n_newton = rj.newton_refine(m.energy, x, m.hess, gtol=GTOL)
        idx, w = m.index(x_ts)
        E_try = float(m.E(jnp.asarray(x_ts)))
        r["climb_attempts"].append(dict(climb_gtol=gtol_climb, newton_steps=n_newton,
                                        E=E_try, index=idx))
        log(f"   climb to |g| < {gtol_climb:g} ({steps} steps), {n_newton} Newton steps: "
            f"E_r = {E_try:.10f}, index {idx}")
        if idx == 1:
            break
    r["E_ts"] = E_try
    r["index_ts"], r["eig_ts"] = idx, w
    r["barrier"] = r["E_ts"] - r["E_unbuckled"]
    log(f"4. transition state: E_r = {r['E_ts']:.10f} (index {r['index_ts']}, lowest eigenvalue "
        f"{r['eig_ts'][0]:.6g}; {time.time() - t:.1f} s)")
    log(f"   barrier E_TS - E_unbuckled = {r['barrier']:.7f}")

    # Step 5. Slide down both sides of the saddle: the path and the states it joins.
    t = time.time()
    _, V, _ = m.hess.lowest(x_ts, k=1)
    v = V[:, 0]
    sides = {}
    for sign in (+1, -1):
        d = rj.descent(m.energy, x_ts + sign * 1e-3 * v, max_step=0.025, gtol=GTOL)
        sides[sign] = d
    # Orient: the side that ends nearer the unbuckled state comes first.
    near_a = {s: np.linalg.norm(sides[s].points[-1] - a.x) for s in sides}
    first = min(near_a, key=near_a.get)
    down_a, down_b = sides[first], sides[-first]
    pts = np.concatenate([down_a.points[::-1], x_ts[None], down_b.points])
    Es = np.concatenate([down_a.energies[::-1], [r["E_ts"]], down_b.energies])
    r["path_s"] = path_coordinate(m, pts, a.x).tolist()
    r["path_E"] = Es.tolist()
    r["end_a_E"], r["end_b_E"] = float(down_a.energies[-1]), float(down_b.energies[-1])
    # Same state if closer than 1e-2: converged copies of one minimum differ
    # by about 1e-4 here, neighbouring minima by more than 10.
    r["end_a_is_unbuckled"] = bool(np.linalg.norm(down_a.points[-1] - a.x) < 1e-2)
    r["ends_converged"] = bool(down_a.end_converged and down_b.end_converged)
    r["end_b_dist_to_dimple"] = float(np.linalg.norm(down_b.points[-1] - b.x))
    r["index_end_b"], _ = m.index(down_b.points[-1], k=1)
    log(f"5. downhill: one side ends at E_r = {r['end_a_E']:.10f} (unbuckled: "
        f"{r['end_a_is_unbuckled']}), the other at E_r = {r['end_b_E']:.10f} "
        f"({time.time() - t:.1f} s)")
    r["seconds"] = time.time() - t0
    r["_states"] = dict(unbuckled=a.x, dimple=b.x, ts=x_ts, end_b=down_b.points[-1], model=m)
    return r


def check(r):
    """(name, passed, detail) for every check, against expected.toml."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []

    def near(name, value):
        e = exp[name]
        d = abs(value - e["value"])
        ok = d <= e["tol"]
        detail = f"{value:.10g} vs {e['value']} +- {e['tol']}"
        if not ok and d <= e.get("neighbour_tol", 0.0):
            # Another transition state between the same two states, close by
            # (see expected.toml): correct, and reported as such.
            ok, detail = True, detail + f"; a neighbouring transition state (within {e['neighbour_tol']})"
        out.append((name, ok, detail))

    out.append(("energy is zero at rest", abs(r["E_rest"]) < 1e-9, f"{r['E_rest']:.2e}"))
    out.append(("gradient matches a finite difference", r["grad_check"] < 1e-6,
                f"relative error {r['grad_check']:.1e}"))
    near("E_unbuckled", r["E_unbuckled"])
    near("E_dimple", r["E_dimple"])
    near("E_ts", r["E_ts"])
    near("barrier", r["barrier"])
    near("eig_ts", float(r["eig_ts"][0]))
    out.append(("unbuckled state is a minimum", r["index_unbuckled"] == 0, f"index {r['index_unbuckled']}"))
    out.append(("dimpled state is a minimum", r["index_dimple"] == 0, f"index {r['index_dimple']}"))
    out.append(("transition state has one negative eigenvalue", r["index_ts"] == 1,
                f"index {r['index_ts']}"))
    out.append(("one side of the saddle slides to the unbuckled state", r["end_a_is_unbuckled"], ""))
    # The dimple side ends in one of several neighbouring single-dimple minima (the
    # paper's cluster): require a minimum within cluster_width of the step-2 energy
    # and say which known one it is.
    e = exp["E_end_b"]
    step2 = r["end_b_dist_to_dimple"] < 1e-2 and abs(r["end_b_E"] - e["value"]) <= e["tol"]
    known = {v: k for k, v in e["others"].items()}
    other = next((k for v, k in known.items() if abs(r["end_b_E"] - v) <= e["tol"]), None)
    in_cluster = abs(r["end_b_E"] - e["value"]) <= e["cluster_width"]
    which = ("the state of step 2" if step2 else other if other else
             "another single-dimple minimum" if in_cluster else "outside the cluster")
    out.append(("the other side ends in a single-dimple minimum",
                in_cluster and r["index_end_b"] == 0,
                f"{which}: E_r {r['end_b_E']:.10f}, index {r['index_end_b']}, "
                f"distance to step 2 state {r['end_b_dist_to_dimple']:.1e}"))
    out.append(("both downhill slides converged", r["ends_converged"], ""))
    return out


def plot(r, path: Path):
    import matplotlib.pyplot as plt
    st = r["_states"]
    m = st["model"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1]))
    s, E = np.array(r["path_s"]), np.array(r["path_E"])
    ax[0].plot(s, E, "k.-", ms=3)
    its = int(np.argmax(E))
    ax[0].plot(s[its], E[its], "r*", ms=12)
    ax[0].set_xlabel(r"$s/R_0$")
    ax[0].set_ylabel(r"$E_r$")
    ax[0].set_title("minimum-energy path")
    R0 = m.cyl.radius
    for k, (name, key) in enumerate([("unbuckled", "unbuckled"), ("transition state", "ts"),
                                     ("single dimple (path end)", "end_b")]):
        X = m.X_of(st[key])
        th = np.degrees(np.arctan2(X[:, 2], X[:, 0])) % 360
        dr = (np.hypot(X[:, 0], X[:, 2]) - R0) / R0 * 100
        sc = ax[k + 1].scatter(th, X[:, 1], c=dr, s=2, cmap="RdBu_r",
                               vmin=-max(abs(dr).max(), 1e-3), vmax=max(abs(dr).max(), 1e-3))
        ax[k + 1].set_title(name)
        ax[k + 1].set_xlabel(r"$\theta$ (deg)")
        fig.colorbar(sc, ax=ax[k + 1], label=r"$d/R_0$ (%)")
    ax[1].set_ylabel("y, along the axis")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aspect", type=float, default=3.0)
    p.add_argument("--nx", type=int, default=100)
    p.add_argument("--lam", type=float, default=LAM_AUTHORS_RUN)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    r = run(a.aspect, a.nx, a.lam)
    default = (a.aspect, a.nx, a.lam) == (3.0, 100, LAM_AUTHORS_RUN)
    if default:
        res = check(r)
        width = max(len(n) for n, _, _ in res)
        print("\nchecks:")
        for n, ok, d in res:
            print(f"  {'PASS' if ok else 'FAIL'}  {n:<{width}}  {d}")
    keep = {k: v for k, v in r.items() if not k.startswith("_")}
    for k, v in keep.items():
        if isinstance(v, np.ndarray):
            keep[k] = v.tolist()
    tag = "" if default else f"_A{a.aspect:g}_nx{a.nx}_lam{a.lam:.7f}"
    (HERE / f"results{tag}.json").write_text(json.dumps(keep, indent=1, default=float))
    if a.plot and "_states" in r:
        plot(r, HERE / f"path{tag}.png")
    if default and not all(ok for _, ok, _ in res):
        sys.exit(1)


if __name__ == "__main__":
    main()
