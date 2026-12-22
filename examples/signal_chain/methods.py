"""Survey methods side by side on the transition states of the chain.

    python examples/signal_chain/methods.py            # three problems, five methods, 10 seeds (about 40 min)
    python examples/signal_chain/methods.py --extra    # a variant row for P3: NEB-CI started from step states (3 min)
    python examples/signal_chain/methods.py --table    # the table from results/methods.json (+ methods_extra.json)

Problems (V of Fig. 3A, d = 17.5 mm):
- P1, front advance: uniform chain of 30 units at k = 5 N/m, below the pinning threshold k_c = 14.6 N/m (outside
  the paper's range; at the paper's k a front has no transition state to advance). Minima: the front after 15 and
  16 units; the transition state between them.
- P2, diode interface (the paper's parameters): 25 + 25 units, k = 80 and 2100 N/m. Minima: the frozen front and
  the all-switched chain; the transition state where the front enters the stiff part.
- P3, starting a front (k = 80 N/m, 40 units, free ends): minima: all unswitched and all switched; two equivalent
  transition states, one at each end.

Methods, each with fixed settings for every seed:
- BITSS: binary-image transition state search (reconfig.bitss: alpha = 10, beta = 0.1, f = 0.5), then Newton
  refinement of the midpoint of the two images (the same refinement, to |grad| < 1e-9 N, for every method).
- NEB-CI: nudged elastic band with climbing image (reconfig.neb, FIRE, spring 1 mJ/mm^2), straight-line start,
  stopped at a largest force of 1e-5 N, then Newton refinement of the climbing image.
- String: simplified string method (E, Ren and Vanden-Eijnden 2007; NumPy here so that every gradient is counted):
  steepest-descent steps of size 0.5 / (largest Hessian eigenvalue at the first end state), respacing by arc length
  after each step, until the images move less than 1e-7 mm per step; then Newton refinement of the highest image.
- Newton: Newton iterations on grad E = 0 (reconfig.refine_saddle) from the midpoint of the two minima.
- Front coordinate: the lowest energy at fixed number of switched units p, swept in steps of 0.05 between the two
  minima; a zero of dE/dp at a maximum is an index-1 saddle (statics.py). No random start.

Seeds: seed 0 starts from the exact minima (or the straight line); seeds 1-9 add random displacements of standard
deviation 0.05 mm to the starting points (the end states of BITSS, the inner images of NEB and string, the start
of Newton). Success: Newton-refined point with largest |grad| below 1e-8 N, Hessian index 1, and energy within
1e-6 mJ of the reference transition state (or of its mirror image in P3).
Cost: energy, gradient and Hessian evaluations counted separately; wall times on a shared machine.
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import potential as P  # noqa: E402
import statics as S  # noqa: E402
from chain import K_SOFT, K_STIFF, Chain  # noqa: E402
from reconfig import bitss, neb, refine_saddle  # noqa: E402
from reconfig.path import resample  # noqa: E402

SEEDS = range(10)
SIGMA = 0.05          # mm
GTOL = 1e-8           # N


def problems():
    pot = P.from_fig3a(17.5)
    out = {}
    # P1: pinned front advance at k = 5 N/m
    ch = Chain(pot, np.full(29, 0.005))
    a, _ = S.newton(ch, ch.step_state(15))
    b, _ = S.newton(ch, ch.step_state(16))
    g = ch.step_state(15)
    g[15] = pot.summary()["x_b"]
    ref, _ = S.newton(ch, g)
    out["P1 front advance (k = 5 N/m)"] = dict(chain=ch, a=a, b=b, refs=[ref])
    # P2: diode interface
    k = np.array([K_SOFT] * 25 + [K_STIFF] * 24)
    ch = Chain(pot, k)
    pr = S.profile(ch, ch.step_state(20), np.arange(20.0, 38.0 + 1e-9, 0.05))
    st = S.stationary_on_profile(ch, pr)
    a = [s_["x"] for s_ in st if s_["index"] == 0][0]
    ref = [s_["x"] for s_ in st if s_["index"] == 1][0]
    out["P2 diode interface (k = 80 / 2100 N/m)"] = dict(chain=ch, a=a, b=np.full(50, ch.x_s1), refs=[ref])
    # P3: starting a front at a free end
    ch = Chain(pot, np.full(39, K_SOFT))
    guess, _ = S.end_nucleus_guess(pot, K_SOFT, 40)
    ref, _ = S.newton(ch, guess)
    out["P3 start at a free end (k = 80 N/m)"] = dict(chain=ch, a=np.full(40, ch.x_s0), b=np.full(40, ch.x_s1),
                                                      refs=[ref, ref[::-1].copy()])
    return out


def judge(ch, x, refs):
    """(success, kind, index, |grad|, energy difference to the nearest reference)."""
    g = float(np.max(np.abs(ch.grad(x))))
    kd = S.kind(ch, x)
    dE = min(abs(ch.E(x) - ch.E(r)) for r in refs)
    return bool(g < GTOL and kd[1] == 1 and dE < 1e-6), kd[0], kd[1], g, dE


def m_bitss(prob, seed):
    ch, a, b = prob["chain"], prob["a"].copy(), prob["b"].copy()
    rng = np.random.default_rng(seed)
    if seed:
        a, b = a + SIGMA * rng.standard_normal(a.size), b + SIGMA * rng.standard_normal(b.size)
    cnt = S.Counter(ch)
    L = cnt.landscape()
    res = bitss(L, a, b, refine=False)
    x, ok = refine_saddle(L, res.midpoint, GTOL / 10)
    return x, cnt, "" if ok else "Newton refinement of the midpoint did not converge"


def m_neb(prob, seed, n_images=None):
    ch, a, b = prob["chain"], prob["a"], prob["b"]
    n_images = n_images or (11 if ch.n <= 30 else 21)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_images)[:, None]
    images = (1 - t) * a + t * b
    if seed:
        images[1:-1] += SIGMA * rng.standard_normal(images[1:-1].shape)
    cnt = S.Counter(ch)
    L = cnt.landscape()
    res = neb(L, images, k=1.0, climb=True, ftol=1e-5, max_iter=20000)
    x0 = res.images[res.climbing] if res.climbing is not None else res.saddle
    x, ok = refine_saddle(L, x0, GTOL / 10)
    note = "" if res.converged else f"band: {res.message}"
    if not ok:
        note += "; Newton refinement did not converge"
    return x, cnt, note.strip("; ")


def m_string(prob, seed, n_images=None, max_iter=20000):
    ch, a, b = prob["chain"], prob["a"], prob["b"]
    n_images = n_images or (11 if ch.n <= 30 else 21)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_images)[:, None]
    R = (1 - t) * a + t * b
    if seed:
        R[1:-1] += SIGMA * rng.standard_normal(R[1:-1].shape)
    cnt = S.Counter(ch)
    h = 0.5 / np.linalg.eigvalsh(cnt.hess(a))[-1]
    note = ""
    for it in range(max_iter):
        G = np.array([cnt.grad(r) for r in R[1:-1]])
        Rn = R.copy()
        Rn[1:-1] = R[1:-1] - h * G
        Rn = resample(Rn, n_images)
        move = float(np.max(np.abs(Rn - R)))
        R = Rn
        if move < 1e-7:
            break
    else:
        note = f"string still moving {move:.1e} mm per step after {max_iter} steps"
    E = np.array([ch.E(r) for r in R])
    L = cnt.landscape()
    x, ok = refine_saddle(L, R[int(np.argmax(E))], GTOL / 10)
    if not ok:
        note = (note + "; Newton refinement of the highest image did not converge").strip("; ")
    return x, cnt, note


def m_newton(prob, seed):
    ch, a, b = prob["chain"], prob["a"], prob["b"]
    rng = np.random.default_rng(seed)
    x0 = 0.5 * (a + b)
    if seed:
        x0 = x0 + SIGMA * rng.standard_normal(x0.size)
    cnt = S.Counter(ch)
    x, ok = refine_saddle(cnt.landscape(), x0, GTOL / 10, max_iter=100)
    return x, cnt, "" if ok else "Newton did not converge (steps halved until |grad| decreases)"


def m_front(prob, seed):
    ch, a, b = prob["chain"], prob["a"], prob["b"]
    cnt = S.Counter(ch)
    pa, pb = ch.switched_fraction(a).sum(), ch.switched_fraction(b).sum()
    ps = np.arange(pa, pb, 0.05 * np.sign(pb - pa))
    pr = S.profile(cnt, a, ps)
    st = S.stationary_on_profile(cnt, pr)
    sad = [s_ for s_ in st if s_["index"] == 1]
    if not sad:
        return a, cnt, "no maximum of the constrained energy along the front coordinate"
    best = max(sad, key=lambda s_: s_["energy"])
    return best["x"], cnt, ""


def m_neb_steps(prob, seed):
    """Variant for P3: NEB-CI started from step states (0, 2, ..., n units switched from the left end), which breaks
    the symmetry of the straight line between the two uniform states."""
    ch = prob["chain"]
    images = np.array([ch.step_state(n_sw) for n_sw in range(0, ch.n + 1, 2)])
    cnt = S.Counter(ch)
    L = cnt.landscape()
    res = neb(L, images, k=1.0, climb=True, ftol=1e-5, max_iter=20000)
    x, ok = refine_saddle(L, res.images[res.climbing], GTOL / 10)
    note = "" if res.converged else f"band: {res.message}"
    if not ok:
        note += "; Newton refinement did not converge"
    return x, cnt, note.strip("; ")


def m_climb(prob, seed):
    """Single-ended: reconfig.jax.climb (follow the softest Hessian mode uphill) from the first minimum, displaced by
    0.05 mm along its softest mode (plus the seed's random displacement), then the same Newton refinement.

    Gradients counted: the climb's steps (one gradient each) and the Newton refinement. Not counted: the
    Rayleigh-quotient iterations of each mode refresh (Hessian-vector products inside a compiled loop, at most 1000
    per refresh); the number of refreshes is given in the note.
    """
    import reconfig.jax as rj
    ch, a = prob["chain"], prob["a"]
    cnt = S.Counter(ch)
    w, V = np.linalg.eigh(cnt.hess(a))
    rng = np.random.default_rng(seed)
    x0 = a + SIGMA * V[:, 0]
    if seed:
        x0 = x0 + SIGMA * rng.standard_normal(a.size)
    refreshes = [0]
    res, lam, v = rj.climb(ch._energy, x0, tau0=V[:, 0], gtol=1e-6, max_iter=20000, update_every=100,
                           callback=lambda *args: refreshes.__setitem__(0, refreshes[0] + 1))
    cnt.n_g += res.iterations
    x, ok = refine_saddle(cnt.landscape(), np.asarray(res.x), GTOL / 10)
    note = f"climb {res.message}; {res.iterations} steps, {refreshes[0] + 1} mode refreshes (their Hessian-vector " \
           "products not counted)"
    if not ok:
        note += "; Newton refinement did not converge"
    return x, cnt, note


METHODS = {"BITSS": m_bitss, "NEB-CI": m_neb, "String": m_string, "Newton": m_newton, "Front coordinate": m_front}
EXTRA = {"P3 start at a free end (k = 80 N/m)": {"NEB-CI, start from step states (variant)": m_neb_steps,
                                                 "Climb along the softest mode (single-ended)": m_climb}}
ONE_RUN = ("Front coordinate", "NEB-CI, start from step states (variant)")      # deterministic: no random start


def run(extra=False):
    out = {}
    for pname, prob in problems().items():
        if extra and pname not in EXTRA:
            continue
        ch = prob["chain"]
        ref = prob["refs"][0]
        kd = S.kind(ch, ref)
        out[pname] = dict(reference=dict(barrier=ch.E(ref) - ch.E(prob["a"]), kind=kd[0], index=kd[1],
                                         grad=float(np.max(np.abs(ch.grad(ref))))), methods={})
        for mname, fn in (EXTRA[pname] if extra else METHODS).items():
            rows = []
            for seed in ([0] if mname in ONE_RUN else SEEDS):
                t0 = time.time()
                try:
                    x, cnt, note = fn(prob, seed)
                    ok, kind_, idx, g, dE = judge(ch, x, prob["refs"])
                except Exception as err:          # record the failure and its cause
                    rows.append(dict(seed=seed, success=False, note=f"error: {err}", n_E=0, n_g=0, n_H=0,
                                     seconds=time.time() - t0))
                    continue
                rows.append(dict(seed=seed, success=ok, kind=kind_, index=idx, grad=g, dE=dE,
                                 barrier=ch.E(x) - ch.E(prob["a"]), n_E=cnt.n_E, n_g=cnt.n_g, n_H=cnt.n_H,
                                 seconds=time.time() - t0, note=note))
            out[pname]["methods"][mname] = rows
            ok = [r_ for r_ in rows if r_["success"]]
            print(f"{pname} | {mname}: {len(ok)}/{len(rows)} succeed; gradients (median) "
                  f"{int(np.median([r_['n_g'] for r_ in rows]))}, Hessians {int(np.median([r_['n_H'] for r_ in rows]))}; "
                  f"failures: {sorted(set((r_.get('kind', ''), r_['note']) for r_ in rows if not r_['success']))}",
                  flush=True)
    return out


PATH_METHODS = ("NEB-CI", "String", "NEB-CI, start from step states (variant)")


def path_converged(r):
    note = r.get("note", "")
    return not ("not converged after" in note or "still moving" in note)


def ends_at(r):
    """Name of the state a failed run ends at (the states of P3 were identified from their profiles)."""
    idx, E = r.get("index"), r.get("barrier", float("nan"))
    if r.get("kind") == "minimum" and E < -3.0:
        return "ends in the all-switched minimum"
    if idx == 10 and abs(E - 3.4961) < 0.001:
        return f"ends at the symmetric state, every unit equal (index {idx}, {E:.4f} mJ)"
    if idx is not None and idx >= 2:
        return f"ends at a saddle of index {idx} ({E:.4f} mJ above the first minimum)"
    if idx == 1 and abs(E - 0.8327) < 0.001:
        return f"ends at a nucleus inside the chain (index 1, {E:.4f} mJ, twice the end barrier)"
    return f"ends at a {r.get('kind', '?')} (index {idx}, {E:.4f} mJ above the first minimum)"


def table(res):
    lines = ["Success criterion, the same for every method: after the common Newton refinement, largest |grad| below "
             "1e-8 N, Hessian index 1, and energy within 1e-6 mJ of the reference transition state (or its mirror "
             "image). 'Path converged' is asked only of the band and string methods: the band or string met its own "
             "stopping test before the cap of 20,000 iterations. A gradient count marked 'cap' is the count at the cap, "
             "not a cost of convergence.", "",
             "| Problem | Method | Transition state found | Path converged | Gradients (median, range) | "
             "Hessians (median) | Wall time per run (s, median) | Failures and causes |",
             "|---|---|---|---|---|---|---|---|"]
    for pname, pr in res.items():
        for mname, rows in pr["methods"].items():
            ok = [r for r in rows if r["success"]]
            ng = [r["n_g"] for r in rows]
            if mname in PATH_METHODS:
                conv = sum(path_converged(r) for r in rows)
                conv_text = f"{conv}/{len(rows)}"
                capped = len(rows) - conv
            else:
                conv_text, capped = "not a path method", 0
            fails = {}
            for r in rows:
                if not r["success"]:
                    key = r.get("note") if r.get("note", "").startswith(("no maximum", "Newton did not", "error")) else \
                        "transition state not found: " + ends_at(r)
                    fails[key] = fails.get(key, 0) + 1
                if mname in PATH_METHODS and not path_converged(r):
                    key = "path stopped at the cap (20,000 iterations)"
                    fails[key] = fails.get(key, 0) + 1
            fail_text = "; ".join(f"{v} x {k}" for k, v in fails.items()) or "none"
            g_text = f"{int(np.median(ng))} ({min(ng)}-{max(ng)})"
            if capped:
                g_text += f"; {capped} run(s) at the cap"
            lines.append(f"| {pname} | {mname} | {len(ok)}/{len(rows)} | {conv_text} | {g_text} | "
                         f"{int(np.median([r['n_H'] for r in rows]))} | "
                         f"{np.median([r['seconds'] for r in rows]):.1f} | {fail_text} |")
    return "\n".join(lines)


def check(res):
    out = []
    for pname, pr in res.items():
        ref = pr["reference"]
        out.append((f"{pname}: the reference point is an index-1 saddle", ref["index"] == 1 and ref["grad"] < GTOL,
                    f"{ref['kind']}, largest |grad| {ref['grad']:.1e} N (limit {GTOL:g}), barrier {ref['barrier']:.6f} mJ"))
        for mname, rows in pr["methods"].items():
            for r in rows:
                if r["success"]:
                    out.append((f"{pname} | {mname} seed {r['seed']}: the found saddle is the reference",
                                abs(r["dE"]) < 1e-6, f"energy difference {r['dE']:.1e} mJ (limit 1e-6), index {r['index']}"))
                    break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true", help="print the table from results/methods.json")
    ap.add_argument("--extra", action="store_true", help="the variant rows (results/methods_extra.json)")
    args = ap.parse_args()
    path = HERE / "results" / ("methods_extra.json" if args.extra else "methods.json")
    if args.table:
        res = json.loads((HERE / "results" / "methods.json").read_text())
        extra = HERE / "results" / "methods_extra.json"
        if extra.exists():
            for pname, pr in json.loads(extra.read_text()).items():
                res[pname]["methods"].update(pr["methods"])
        print(table(res))
        sys.exit(0)
    res = run(extra=args.extra)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=float))
    print(table(res))
    for name, ok, detail in check(res):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
