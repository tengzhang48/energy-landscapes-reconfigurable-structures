"""Survey methods side by side on the buckled beam (980 unknowns, the authors' mesh).

    python examples/buckled_beam/methods.py                 # 1 % unrotated and 1 % with 5 degrees
    python examples/buckled_beam/methods.py --alpha-test    # also the paper's alpha test (5 %, 17 degrees)
    python examples/buckled_beam/methods.py --cases flat --configs 4 --seeds 1   # one configuration, fewer repeats

Each method starts from the stable shapes (or one of them) and ends with a
saddle estimate, which Newton steps on the exact Hessian refine; the end point
is classified by its index and compared with the reference states of run.py
(T, the mirror saddle T', the symmetric point Sigma). Methods:

- BITSS: binary-image search (reconfig.jax.binary_images), then Newton on the midpoint;
  each inner L-BFGS minimisation is capped at 300 steps (the authors' fsolve was capped
  at 200 iterations per distance step);
- string + climb: simplified string method from the straight line, climb along
  the softest mode from the highest image, Newton (reconfig.jax);
- NEB, straight start: climbing-image elastic band (reconfig.jax.elastic_band) from the
  straight line between the stable shapes;
- NEB, descent start: the paper's pipeline: BITSS, then descent from both final
  images, the joined descent paths resampled into the band;
- single-ended climb: from one stable shape kicked in a random direction, climb
  along the softest mode (reconfig.jax.climb), Newton.

Starts depend on a seed (seed 0: the exact stable shapes or the straight line;
seeds 1-4: each starting image changed by a random combination of the 10 softest
modes of a stable shape, coefficients of standard deviation 0.5 mm; for the
single-ended climb, a random kick direction from the same modes).
Cost is counted the same way for all: every evaluation of the energy and its
gradient for one configuration counts once (a host callback inside the energy);
Hessian work (assemblies, factorisations) is counted separately. Wall times are
recorded per run as measured on a shared, loaded machine with the counter on
(single-threaded CPU process); they are indicative only. Writes
results/methods/<case>__<i>.json; --merge collects them into methods_<case>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import beam as bm  # noqa: E402
import run as R  # noqa: E402

import reconfig.jax as rj  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from reconfig.jax.binary_images import bitss  # noqa: E402
from reconfig.jax.elastic_band import interpolate, neb  # noqa: E402
from reconfig.path import resample  # noqa: E402

SEEDS = range(5)
NOISE = 0.5           # mm: standard deviation of each random mode coefficient of a start perturbation
N_MODES = 10          # perturbations are random combinations of the softest modes of a stable shape
KICK = 0.5            # mm: length of the random kick for the single-ended climb

_MODES = {}


def soft_modes(c, x, key):
    """The N_MODES softest Hessian eigenvectors at stable shape x (cached)."""
    k = (id(c), key)
    if k not in _MODES:
        _, _, V = c.index(x, k=N_MODES)
        _MODES[k] = V
    return _MODES[k]


def smooth_noise(c, refs, key, rng, amplitude=NOISE):
    """A random smooth shape change: sum_k a_k v_k over the softest modes of refs[key], a_k ~ N(0, amplitude^2).
    (Noise on every coordinate would excite the stiff element modes and add far more energy than the barrier.)"""
    V = soft_modes(c, refs[key], key)
    return V @ (amplitude * rng.standard_normal(V.shape[1]))


class Counter:
    def __init__(self):
        self.n = 0

    def inc(self, *_):
        self.n += 1


def counted(energy, counter):
    def f(x):
        jax.debug.callback(counter.inc, x[0])
        return energy(x)
    return f


class CountingHessian(bm._SparseHessian):
    """The example's sparse Hessian, counting assemblies and factorisations."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.assemblies = 0
        self.factorisations = 0

    def values(self, x):
        self.assemblies += 1
        return super().values(x)

    def _factor(self, vals, sigma):
        self.factorisations += 1
        return super()._factor(vals, sigma)


_HESS = {}


def hessian_for(c):
    """One counting sparse Hessian per loading (compiled and planned once, outside the timing);
    counters reset at each use."""
    key = id(c)
    if key not in _HESS:
        _HESS[key] = CountingHessian(c.E, c.plan)
    H = _HESS[key]
    H.assemblies = H.factorisations = 0
    return H


# ---------------------------------------------------------------------------
# methods: each returns (saddle estimate, record) and takes the energy to use
# ---------------------------------------------------------------------------

def m_bitss(c, E, refs, seed, f=0.05, alpha=10.0, eb="max", stop=0.05, inner_iter=300, x1=None, x2=None, **_):
    rng = np.random.default_rng(seed)
    a = refs["S1"] if x1 is None else x1
    b = refs["S2"] if x2 is None else x2
    if seed > 0:
        a = a + smooth_noise(c, refs, "S1", rng)
        b = b + smooth_noise(c, refs, "S2", rng)
    r = bitss(E, jnp.asarray(a), jnp.asarray(b), f=f, alpha=alpha, beta=0.1, stop_fraction=stop,
              eb_reference=eb, gtol=5e-8, inner_iter=inner_iter)
    h = r.history[-1]
    return r.midpoint, dict(rounds=r.rounds, inner_failures=r.inner_failures, final_target=h["target"],
                            final_distance=h["distance"], E1=h["E1"], E2=h["E2"], _bitss=r)


def m_string(c, E, refs, seed, n_images=11, n_steps=20, relax_iter=100, **_):
    rng = np.random.default_rng(seed)
    init = interpolate(refs["S1"], refs["S2"], n_images)
    if seed > 0:
        for i in range(1, n_images - 1):
            init[i] += smooth_noise(c, refs, "S1", rng)
    sched = (lambda s: 0.5 if s < 5 else 0.05 if s < 10 else 0.005 if s < 15 else 0.0005)
    st = rj.string_method(E, refs["S1"], refs["S2"], n_images=n_images, n_steps=n_steps, relax_iter=relax_iter,
                          max_step=sched, initial=init)
    H = hessian_for(c)
    cl, lam, _ = rj.climb(E, st.images[st.highest], st.tangent(), gtol=1e-6, max_step=0.05, hessian=H)
    return cl.x, dict(string_highest=float(st.energies.max()), climb_steps=cl.iterations,
                      climb_converged=cl.converged, hessian_assemblies=H.assemblies,
                      factorisations=H.factorisations)


def m_neb_straight(c, E, refs, seed, n_images=17, k=1e-5, tangent="improved", **_):
    rng = np.random.default_rng(seed)
    init = interpolate(refs["S1"], refs["S2"], n_images)
    if seed > 0:
        for i in range(1, n_images - 1):
            init[i] += smooth_noise(c, refs, "S1", rng)
    r = neb(E, jnp.asarray(init), k=k, tangent=tangent, ftol=1e-7, max_iter=200_000)
    return r.images[r.climbing] if r.climbing > 0 else r.saddle, dict(
        iterations=r.iterations, converged=r.converged, message=r.message, max_force=r.max_force,
        climb_started=r.climb_started, highest=float(r.energies.max()), _neb=r)


def m_neb_descent(c, E, refs, seed, n_images=17, k=1e-5, tangent="improved", **_):
    """The paper's pipeline: BITSS (f = 0.05, alpha = 10), descent from both images, band."""
    xm, rb = m_bitss(c, E, refs, seed)
    b = rb.pop("_bitss")
    paths = []
    for x0 in (b.x1, b.x2):
        d = rj.descent(E, jnp.asarray(x0), max_step=0.05, gtol=bm.GTOL_LBFGS, chunk=50, max_chunks=20000)
        paths.append(d.points)
    # orient: the path that ends nearer S1 comes first
    if np.linalg.norm(paths[0][-1] - refs["S1"]) > np.linalg.norm(paths[1][-1] - refs["S1"]):
        paths = paths[::-1]
    chain = np.vstack([refs["S1"][None], paths[0][::-1], paths[1], refs["S2"][None]])
    init = resample(chain, n_images)
    r = neb(E, jnp.asarray(init), k=k, tangent=tangent, ftol=1e-7, max_iter=200_000)
    return r.images[r.climbing] if r.climbing > 0 else r.saddle, dict(
        bitss=rb, iterations=r.iterations, converged=r.converged, message=r.message, max_force=r.max_force,
        climb_started=r.climb_started, highest=float(r.energies.max()))


def m_climb(c, E, refs, seed, start="S1", kick=KICK, **_):
    rng = np.random.default_rng(seed)
    v = smooth_noise(c, refs, start, rng, 1.0)
    v /= np.linalg.norm(v)
    H = hessian_for(c)
    # gtol 1e-8: next to the minimum the gradient is about 1e-6, so a looser test (1e-6) can be met
    # before the climb has moved (it was, in a first run)
    cl, lam, _ = rj.climb(E, jnp.asarray(refs[start] + kick * v), v, gtol=1e-8, max_step=0.05, hessian=H,
                          max_iter=200_000)
    return cl.x, dict(climb_steps=cl.iterations, climb_converged=cl.converged, message=cl.message,
                      hessian_assemblies=H.assemblies, factorisations=H.factorisations)


METHODS = {"BITSS": m_bitss, "string + climb": m_string, "NEB, straight start": m_neb_straight,
           "NEB, descent start (paper's pipeline)": m_neb_descent, "single-ended climb": m_climb}


# ---------------------------------------------------------------------------

def identify(c, x, refs):
    """Newton from a saddle estimate; the end point's index and which reference it is."""
    out = dict(raw_energy=c.energy_of(x), raw_distance_to_T=float(np.linalg.norm(x - refs["T"])))
    try:
        xs, g, n = c.newton_damped(x, max_steps=80)
    except RuntimeError as ex:
        out.update(newton="failed", reached="Newton failed", detail=str(ex))
        return out
    st = c.state("end", xs)
    names = {k: float(np.linalg.norm(xs - v)) for k, v in refs.items()}
    near = min(names, key=names.get)
    out.update(newton_steps=n, energy=st.energy, index=st.index, y_c=st.y_c,
               reached=near if names[near] < 1e-6 * bm.L else f"other (index {st.index})",
               distance_to_reached=names[near])
    return out


def run_method(c, refs, name, params, seeds=SEEDS, log=print):
    """One run per seed, with the evaluation counter on. The wall time of each run is recorded as
    measured: on a shared, loaded machine and with the counter's overhead, so it is indicative only;
    the cost measure is the number of gradient evaluations."""
    fn = METHODS[name]
    rows = []
    for seed in seeds:
        cnt = Counter()
        t = time.time()
        try:
            xe, rec = fn(c, counted(c.E, cnt), refs, seed, **params)
        except (RuntimeError, ValueError) as ex:          # recorded with its cause
            jax.effects_barrier()
            rows.append(dict(seed=seed, reached=f"failed: {ex}", gradient_evaluations=cnt.n,
                             raw_distance_to_T=float("nan"), raw_energy=float("nan"),
                             wall_seconds=time.time() - t))
            log(f"  {name} {params} seed {seed}: FAILED ({ex})")
            continue
        jax.effects_barrier()
        wall = time.time() - t
        rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        rec.update(identify(c, xe, refs))
        rec.update(seed=seed, gradient_evaluations=cnt.n, wall_seconds=wall)
        rows.append(rec)
        log(f"  {name} {params} seed {seed}: reached {rec['reached']}, E = {rec.get('energy', np.nan):.10f}, "
            f"{cnt.n} evaluations, {wall:.1f} s")
    return rows


def references(case):
    path = HERE / "runs" / "states_authors.npz"
    if path.exists():
        d = np.load(path)
        refs = {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith(case + "__")}
        if "T" in refs:
            return refs
    states = {}
    R.run_case(case, out_states=states)
    return {k.split("/", 1)[1]: v for k, v in states.items()}


PLAN = {      # (method, parameters[, number of seeds]); parameter variants get 2 seeds
    "flat": [("BITSS", dict(f=0.05, alpha=10.0, eb="max")), ("BITSS", dict(f=0.05, alpha=10.0, eb="mean")),
             ("BITSS", dict(f=0.5, alpha=10.0, eb="max", stop=0.01)),
             ("string + climb", dict()), ("NEB, straight start", dict()),
             ("NEB, straight start", dict(tangent="bisector"), 2),
             ("NEB, descent start (paper's pipeline)", dict()), ("single-ended climb", dict())],
    "rot5": [("BITSS", dict(f=0.05, alpha=10.0, eb="max")), ("BITSS", dict(f=0.05, alpha=10.0, eb="mean"), 2),
             ("string + climb", dict()), ("NEB, straight start", dict()),
             ("NEB, descent start (paper's pipeline)", dict()), ("single-ended climb", dict()),
             ("single-ended climb", dict(start="S2"))],
}


def summarise(rows):
    ok = [r for r in rows if r["reached"] == "T"]
    ev = [r["gradient_evaluations"] for r in rows]
    other = sorted({r["reached"] for r in rows if r["reached"] != "T"})
    return dict(success=f"{len(ok)}/{len(rows)}", reached_otherwise=other,
                evaluations_median=float(np.median(ev)), evaluations_range=[int(min(ev)), int(max(ev))],
                wall_seconds_median=float(np.median([r["wall_seconds"] for r in rows])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=["flat", "rot5"])
    ap.add_argument("--configs", nargs="*", type=int, default=None,
                    help="indices into PLAN[case] (default: all); each writes results/methods/<case>__<i>.json")
    ap.add_argument("--merge", action="store_true", help="merge results/methods/<case>__*.json into methods_<case>.json")
    ap.add_argument("--seeds", type=int, default=None,
                    help="seeds per configuration (default: 5, or the plan's number); fewer to cut repeats")
    ap.add_argument("--alpha-test", action="store_true")
    ap.add_argument("--alpha-test-second-order", action="store_true",
                    help="only the second-order runs of the alpha test (merged into its results)")
    ap.add_argument("--mesh-test", action="store_true")
    a = ap.parse_args()
    (HERE / "results" / "methods").mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        if a.merge:
            parts = sorted((HERE / "results" / "methods").glob(f"{case}__*.json"),
                           key=lambda p: int(p.stem.split("__")[1]))
            out = [json.loads(p.read_text()) for p in parts]
            (HERE / "results" / f"methods_{case}.json").write_text(json.dumps(out, indent=1, default=float))
            print(f"merged {len(out)} configurations into results/methods_{case}.json")
            continue
        refs = references(case)
        c = bm.Case(**R.CASES[case])
        print(f"[{case}] {c.label}: references " + ", ".join(
            f"{k} {c.energy_of(v):.10f}" for k, v in refs.items() if k in ("S1", "S2", "T", "T_mirror", "Sigma")),
            flush=True)
        for i in (a.configs if a.configs is not None else range(len(PLAN[case]))):
            name, params = PLAN[case][i][:2]
            seeds = range(PLAN[case][i][2]) if len(PLAN[case][i]) > 2 else SEEDS
            if a.seeds is not None:
                seeds = range(min(a.seeds, len(seeds)))
            rows = run_method(c, refs, name, params, seeds=seeds)
            d = dict(method=name, params=params, rows=rows, summary=summarise(rows), device=jax.default_backend())
            (HERE / "results" / "methods" / f"{case}__{i}.json").write_text(json.dumps(d, indent=1, default=float))
            print(f"  -> {name} {params}: {d['summary']}", flush=True)
    if a.mesh_test:
        mesh_test()
    if a.alpha_test or a.alpha_test_second_order:
        alpha_test(second_order_only=a.alpha_test_second_order and not a.alpha_test)


def mesh_test():
    """The paper (p. 8): the mesh's asymmetry selects which mirror saddle BITSS finds; reversing the
    diagonals should give the other. BITSS with the paper's settings from the exact stable shapes on
    the authors' mesh ("up", 99 x 4), its mirror image ("down"), and a checkerboard mesh symmetric under
    both mirrors (100 x 4); for each, the mirror image of the saddle found, refined by Newton."""
    out = []
    for nx, diag in ((99, "up"), (99, "down"), (100, "alternate")):
        c = bm.Case(0.01, nx=nx, diagonal=diag)
        _, groups = c.minima_from_random_starts(range(8))
        S = sorted([g for g in groups if g["index"] == 0], key=lambda g: -g["y_c"])
        r = bitss(c.E, jnp.asarray(S[0]["x"]), jnp.asarray(S[-1]["x"]), f=0.05, alpha=10.0, beta=0.1,
                  stop_fraction=0.05, gtol=5e-8, inner_iter=300)
        xs, g, n = c.newton_damped(r.midpoint, max_steps=80)
        st = c.state("BITSS saddle", xs)
        xm, g, n = c.newton_damped(c.mapped(xs), max_steps=80)
        sm = c.state("its mirror", xm)
        out.append(dict(nx=nx, diagonal=diag, E_stable=S[0]["energy"], energy=st.energy, y_c=st.y_c, index=st.index,
                        final_distance=r.distance, midpoint_energy=c.energy_of(r.midpoint),
                        mirror_energy=sm.energy, mirror_index=sm.index, mirror_y_c=sm.y_c))
        print(f"  mesh {nx} x 4 {diag}: BITSS (f = 0.05, alpha = 10) then Newton: E = {st.energy:.10f} mJ, "
              f"y_c = {st.y_c:+.4f}, index {st.index}; its mirror E = {sm.energy:.10f} (index {sm.index}, "
              f"y_c = {sm.y_c:+.4f}); final image distance {r.distance:.3f} mm", flush=True)
    (HERE / "results" / "methods_mesh_orientation.json").write_text(json.dumps(out, indent=1, default=float))


SECOND_ORDER = "BITSS, second order (the code's route)"


def alpha_test(second_order_only=False):
    """The paper's Fig. 6: at 5 % with 17 degrees, alpha = 10 lets the image from S2 slide over; alpha = 20 not.
    The gradient-only BITSS (3 seeds per alpha) and the authors' second-order route (reconfig.jax.second_order,
    one run per alpha from the exact stable shapes, with the weight counter over the whole search and with the
    counter restarted at every distance step)."""
    from reconfig.jax.second_order import bitss_matlab
    refs = references("rot17")
    c = bm.Case(**R.CASES["rot17"])
    path = HERE / "results" / "methods_rot17_alpha.json"
    out = json.loads(path.read_text()) if second_order_only and path.exists() else []
    out = [d for d in out if d["method"] != SECOND_ORDER]
    if not second_order_only:
        for alpha in (10.0, 20.0):
            rows = run_method(c, refs, "BITSS", dict(f=0.05, alpha=alpha, eb="max"), seeds=range(3))
            out.append(dict(method="BITSS", params=dict(f=0.05, alpha=alpha, eb="max"), rows=rows,
                            summary=summarise(rows)))
            print(f"  -> alpha {alpha}, E_B max: {out[-1]['summary']}", flush=True)
    for per_step, alpha in ((False, 10.0), (False, 20.0), (True, 10.0), (True, 20.0)):
        t = time.time()
        b = bitss_matlab(c.energy, refs["S1"], refs["S2"], c.plan, args=(c.xcj,), f=0.05, alpha=alpha, beta=0.1,
                         stop_fraction=0.05, count_per_step=per_step)
        h = b.history[-1]
        row = dict(seed=0, counter_per_step=per_step, E1=h["E1"], E2=h["E2"], final_distance=b.distance,
                   final_target=h["target"],
                   steps=len(b.stages), evaluations=sum(st["evaluations"] for st in b.stages),
                   gradient_evaluations=b.counts["gradient_evaluations"],
                   energy_only_evaluations=b.counts["energy_only_evaluations"],
                   hessian_assemblies=b.counts["hessian_assemblies"], factorisations=b.counts["factorisations"],
                   wall_seconds=time.time() - t)
        row.update(identify(c, b.midpoint, refs))
        out.append(dict(method=SECOND_ORDER, params=dict(f=0.05, alpha=alpha, eb="max", counter_per_step=per_step),
                        rows=[row], summary=summarise([row])))
        print(f"  second order, counter {'per step' if per_step else 'over the search'}, alpha {alpha}: images {h['E1']:.6f} / {h['E2']:.6f} mJ, {b.distance:.3f} mm apart "
              f"(target {h['target']:.3f}); Newton from the midpoint reaches {row['reached']}; "
              f"{row['evaluations']} evaluations, {row['wall_seconds']:.0f} s", flush=True)
    path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
