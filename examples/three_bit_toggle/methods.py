"""Survey methods side by side on the three-bit structure (15 unknowns, 7 stable shapes).

    python examples/three_bit_toggle/methods.py            # about 10 minutes on one core
    python examples/three_bit_toggle/methods.py --quick    # one seed, two transitions

Methods (all from reconfig, NumPy):
- stable shapes: L-BFGS from random starts (landscape.random_start), Newton-polished;
- transition state between two shapes: binary-image search (bitss) with
  Newton refinement; nudged elastic band with a climbing image (neb), started
  from the straight segment (with random perturbations) and from a path
  through the known saddle; the load path of the paper (continuation with the
  pushed bit's displacement as control) where its force falls through zero;
- every result is classified by its Hessian index.

Each method gets its own counting wrapper, so energy, gradient and Hessian
evaluations are counted the same way for all (the continuation counts its
residual, which is a gradient, and its Jacobian, which is a Hessian).

Cases: three transitions, with the saddle that the paper's load path crosses as
the reference (landscape.py shows that each is the transition state):
00-01 (C open, push B), 01-11 (C open, push A with B closed: unequal wells),
10-11 (C closed, push B: contact-dominated). The reset of C from 00 crosses the mirror
image of the 00-01 transition state (same energy; the forces of the two pushes differ,
because the rigid rotation is removed by holding triangle D, next to B) and is not repeated. Binary-image search: shrink factors 0.5, 0.2
and 0.05 from the two shapes (seed 0), and 0.2 from randomly perturbed starts
(seeds 1, 2). Elastic band: the default FIRE step once, a step below the stability
limit from two perturbed straight starts and once through the known saddle.
Writes results/methods.json.
"""
from __future__ import annotations

import os

# 15 unknowns: threaded BLAS only adds overhead, and its threads spin on a busy machine
# (measured: 18x slower wall time under load). Set before NumPy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# The model runs on the CPU; without this JAX would also open a context on a GPU.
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

import landscape as LS  # noqa: E402
import model as M  # noqa: E402
import run as paper  # noqa: E402

from reconfig import bitss, classify, neb, refine_saddle, resample  # noqa: E402

EIG_TOL = LS.EIG_TOL


def reference_cases(m):
    """Stable shapes and saddles from the paper's load paths (Algorithm 1)."""
    q0 = np.zeros(M.N)
    qC, loadC = paper.closed_C(m)
    q010, (ldB,) = paper.sequence(m, q0, "B")
    q110, (ldA,) = paper.sequence(m, q010, "A")
    q101, (ldA2,) = paper.sequence(m, qC, "A")
    q111, (ldB2,) = paper.sequence(m, q101, "B")
    return {
        "00-01 (C open, push B)": dict(a=q0, b=q010, ts=ldB["saddle"], path=ldB["path"]),
        "01-11 (C open, push A)": dict(a=q010, b=q110, ts=ldA["saddle"], path=ldA["path"]),
        "10-11 (C closed, push B)": dict(a=q101, b=q111, ts=ldB2["saddle"], path=ldB2["path"]),
        "C reset (00, C open-closed)": dict(a=q0, b=qC, ts=loadC["saddle"], path=loadC["path"]),
    }


def judge(m, L, x, ts_ref):
    """Newton-refine x, classify it, and compare with the reference saddle."""
    t0 = time.time()
    n0 = (L.n_E, L.n_g, L.n_H)
    y, ok = refine_saddle(L, x, paper.GTOL)
    cl = classify(L, y, tol=EIG_TOL)
    d = LS.scaled_distance(y, ts_ref)
    return dict(refined=bool(ok), kind=cl.kind, index=cl.index, distance_to_reference=d,
                success=bool(ok and cl.kind == "index-1 saddle" and d < 1e-5),
                newton_counts=dict(energy=L.n_E - n0[0], gradient=L.n_g - n0[1], hessian=L.n_H - n0[2]),
                newton_seconds=time.time() - t0)


def run_bitss(m, case, seed, f, perturb):
    L = LS.Counted(m.landscape())
    rng = np.random.default_rng(seed)
    a, b = case["a"].copy(), case["b"].copy()
    if perturb > 0:                                   # random start inside each basin
        w = np.ones(M.N)
        for bit in M.BITS:
            w[M.IU[bit]] = w[M.IV[bit]] = 10.0
        a += perturb * w * rng.normal(size=M.N)
        b += perturb * w * rng.normal(size=M.N)
    t0 = time.time()
    try:
        res = bitss(L, a, b, f=f, refine=False)
        x, err = res.midpoint, None
    except (ValueError, RuntimeError) as e:
        x, err = None, str(e)
    secs, counts = time.time() - t0, L.counts()
    rec = dict(method="binary-image search", settings=f"f = {f}, start perturbation {perturb}", seed=seed,
               seconds=secs, counts=counts, error=err)
    if x is not None:
        rec.update(judge(m, L, x, case["ts"]))
    else:
        rec.update(success=False)
    return rec


def stable_dt(m, case):
    """FIRE time step below the stability limit 2 / sqrt(largest Hessian eigenvalue) of the end states."""
    lam = max(np.linalg.eigvalsh(m.hess(case[k]))[-1] for k in ("a", "b"))
    return 1.0 / np.sqrt(lam), lam


def run_neb(m, case, seed, start, n_images=11, k=1.0, max_iter=20000, dt=None):
    L = LS.Counted(m.landscape())
    rng = np.random.default_rng(seed)
    if start == "straight":
        band = resample([case["a"], case["b"]], n_images)
        w = np.ones(M.N)
        for bit in M.BITS:
            w[M.IU[bit]] = w[M.IV[bit]] = 10.0
        band[1:-1] += 0.01 * w * rng.normal(size=(n_images - 2, M.N))
    else:                                             # through the known saddle
        band = resample([case["a"], case["ts"], case["b"]], n_images)
    t0 = time.time()
    if dt is None:
        res = neb(L, band, k=k, ftol=1e-6, max_iter=max_iter, climb_after=1e-2)
        dts = "FIRE dt 0.05, dt_max 0.5 (defaults)"
    else:
        res = neb(L, band, k=k, ftol=1e-6, max_iter=max_iter, climb_after=1e-2, dt=dt, dt_max=1.8 * dt)
        dts = f"FIRE dt {dt:.2e}, dt_max {1.8 * dt:.2e} (stability limit)"
    secs, counts = time.time() - t0, L.counts()
    rec = dict(method="elastic band, climbing image", settings=f"{n_images} images, k = {k}, start {start}, {dts}",
               seed=seed, seconds=secs, counts=counts, converged=res.converged, iterations=res.iterations,
               max_force=res.max_force, message=res.message, climbing_switched_on=res.climbing is not None)
    x = res.saddle
    if np.all(np.isfinite(x)):
        rec.update(judge(m, L, x, case["ts"]))
        rec["success"] = rec["success"] and res.converged
        rec["success_after_newton"] = (rec.get("refined") and rec.get("kind") == "index-1 saddle"
                                       and rec["distance_to_reference"] < 1e-5)
    else:
        rec.update(success=False)
    return rec


def run_neb_scaled(m, case, n_images=11, k=1.0, max_iter=20000):
    """Elastic band in coordinates z = C (x - x_a), with H(x_a) = C^T C (end-state Hessian as a fixed preconditioner),
    force tolerances relative to the largest force on the starting band, then Newton from the top image.
    The path is the minimum energy path in the metric H(x_a); its stationary points are those of the energy."""
    from reconfig import Landscape
    L = LS.Counted(m.landscape())
    xa = case["a"]
    C = np.linalg.cholesky(m.hess(xa)).T
    Ci = np.linalg.inv(C)
    Lz = Landscape(lambda z: L.E(xa + Ci @ z), lambda z: Ci.T @ L.grad(xa + Ci @ z))
    zb = C @ (case["b"] - xa)
    band = resample([np.zeros(M.N), zb], n_images)
    f_scale = max(np.linalg.norm(Lz.grad(z)) for z in band[1:-1])
    lam_z = max(np.linalg.eigvalsh(Ci.T @ m.hess(x) @ Ci)[-1] for x in (case["a"], case["b"]))
    dt = min(0.05, 1.0 / np.sqrt(lam_z))
    n0 = L.counts()
    t0 = time.time()
    res = neb(Lz, band, k=k, ftol=1e-3 * f_scale, climb_after=0.05 * f_scale, max_iter=max_iter, dt=dt, dt_max=1.8 * dt)
    secs, counts = time.time() - t0, L.counts()
    rec = dict(method="elastic band, climbing image, scaled coordinates",
               settings=f"{n_images} images, k = {k}, straight start, z = C (x - x_a) with H(x_a) = C^T C, "
                        f"FIRE dt {dt:.2g}, tolerances 1e-3 and 0.05 of the largest starting force ({f_scale:.3g})",
               seed=0, seconds=secs, counts=counts, converged=res.converged, iterations=res.iterations,
               max_force=res.max_force, message=res.message, climbing_switched_on=res.climbing is not None,
               largest_scaled_eigenvalue=float(lam_z))
    x = xa + Ci @ res.saddle
    if np.all(np.isfinite(x)):
        rec.update(judge(m, L, x, case["ts"]))
        rec["success"] = rec["success"] and res.converged
        rec["success_after_newton"] = (rec.get("refined") and rec.get("kind") == "index-1 saddle"
                                       and rec["distance_to_reference"] < 1e-5)
    else:
        rec.update(success=False)
    return rec


def run_minima_newton(m, seeds, n):
    """Trust-region Newton (scipy trust-exact, exact Hessian) from the same random starts as the L-BFGS survey."""
    from scipy.optimize import minimize
    per_seed, found = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        L = LS.Counted(m.landscape())
        t0 = time.time()
        ok, labels = 0, {}
        for _ in range(n):
            x0 = LS.random_start(m, rng)
            r = minimize(L.E, x0, jac=L.grad, hess=L.hess, method="trust-exact", options=dict(gtol=1e-8, maxiter=500))
            x, _ = refine_saddle(L, r.x, paper.GTOL)       # the same Newton polish as after L-BFGS
            cl = classify(L, x, tol=EIG_TOL)
            if cl.kind == "minimum" and cl.grad_norm < 1e-7:
                ok += 1
                lab = m.state_label(x)
                labels[lab] = labels.get(lab, 0) + 1
                if not any(LS.scaled_distance(x, y) < 1e-4 for y in found):
                    found.append(x)
        per_seed.append(dict(method="trust-region Newton (trust-exact) from random starts, Newton polish", seed=seed,
                             starts=n, reached_minimum=ok,
                             shapes_found=dict(sorted(labels.items())), all_7_found=len(labels) == 7,
                             seconds=time.time() - t0, counts=L.counts()))
    return per_seed


def extra():
    """The additions after review: the band runs again (recording whether the climbing image switched on),
    the band in scaled coordinates, and a Newton-type minimiser. Writes results/methods_extra.json."""
    m = M.Model(**paper.GEOMETRIES["a"])
    t_all = time.time()
    cases = reference_cases(m)
    out = dict(cases={}, minima_newton=run_minima_newton(m, (0, 1, 2), 40))
    for name in list(cases)[:3]:
        case = cases[name]
        dt, lam = stable_dt(m, case)
        recs = [run_neb(m, case, 0, "straight")]
        for seed in (0, 1):
            recs.append(run_neb(m, case, seed, "straight", dt=dt))
        recs.append(run_neb(m, case, 0, "through the saddle", dt=dt))
        recs.append(run_neb_scaled(m, case))
        out["cases"][name] = dict(records=recs)
        for r in recs:
            print(f"  {name} {r['settings'][:70]}: converged {r['converged']}, climbing on {r['climbing_switched_on']}, "
                  f"largest force {r['max_force']:.3g}, Newton {r.get('kind')} ({r.get('distance_to_reference', float('nan')):.2g}), "
                  f"{r['counts']['gradient']} gradients, {r['seconds']:.1f} s", flush=True)
    for st in out["minima_newton"]:
        print(f"  trust-exact seed {st['seed']}: {st['reached_minimum']} of {st['starts']}, shapes {st['shapes_found']}, "
              f"{st['counts']}, {st['seconds']:.1f} s", flush=True)
    out["seconds"] = time.time() - t_all
    (HERE / "results" / "methods_extra.json").write_text(json.dumps(paper._json(out), indent=1))
    print(f"total {out['seconds']:.0f} s")
    return out


def run_continuation(m, case):
    """The paper's load path as a saddle finder: follow it until the force falls through zero, refine that point."""
    from reconfig.continuation import equilibrium_path, refine_on_curve
    lp = case["path"]
    bit, i = lp.bit, M.IU[lp.bit]
    L = LS.Counted(m.landscape())
    sc = paper.path_scale(m)
    t0 = time.time()
    seen = dict(pos=False)

    def stop(y):                      # stop at the first point after the force has fallen through zero
        seen["pos"] = seen["pos"] or y[-1] > 0
        return seen["pos"] and y[-1] < 0

    c = equilibrium_path(L, lp.q0, i, +1.0, ds=0.01, ds_max=0.05, scale=sc, tol=paper.TOL, xtol=paper.XTOL, stop=stop)
    e = np.zeros(M.N)
    e[i] = 1.0
    G = lambda y: L.grad(y[:M.N]) - y[M.N] * e                       # noqa: E731
    J = lambda y: np.hstack([L.hess(y[:M.N]), -e[:, None]])          # noqa: E731
    kk = int(c.sign_changes(c.y[:, -1])[-1])
    try:
        y, _ = refine_on_curve(G, J, c, kk, lambda y, t: y[-1], scale=sc, tol=paper.TOL, xtol=paper.XTOL)
    except (RuntimeError, ValueError):
        y, _ = refine_on_curve(G, J, c, kk, lambda y, t: y[-1], scale=sc, tol=paper.TOL, xtol=paper.XTOL, along=i)
    secs, counts = time.time() - t0, L.counts()
    rec = dict(method="load path (continuation)", settings=f"push {bit}, its displacement as control", seed=None,
               seconds=secs, counts=counts, points=len(c.y), corner_steps=len(c.corner_steps))
    rec.update(judge(m, L, y[:M.N], case["ts"]))
    return rec


def run_minima(m, seeds, n):
    minima, stats = LS.survey_minima(m, seeds=seeds, n_per_seed=n)
    labs = sorted(m.state_label(x) for x in minima)
    per_seed = []
    for st in stats:
        per_seed.append(dict(method="L-BFGS from random starts + Newton", seed=st["seed"], starts=st["starts"],
                             reached_minimum=st["minima"], failed=st["failed"], failures=st["failures"],
                             shapes_found=st["by_label"], all_7_found=len(st["by_label"]) == 7,
                             seconds=st["seconds"], counts=dict(energy=st["energy"], gradient=st["gradient"],
                                                                hessian=st["hessian"])))
    return labs, per_seed


def main(quick=False):
    m = M.Model(**paper.GEOMETRIES["a"])
    t_all = time.time()
    seeds = (0,) if quick else (0, 1, 2)
    out = dict(cases={}, minima={})
    labs, per_seed = run_minima(m, seeds, 20 if quick else 40)
    out["minima"] = dict(found=labs, per_seed=per_seed)
    cases = reference_cases(m)
    # the reset of C from 00 crosses the mirror image of the 00-01 transition state (same energy): not repeated
    names = list(cases)[:2] if quick else list(cases)[:3]
    for name in names:
        case = cases[name]
        recs = [run_continuation(m, case)]
        dt, lam = stable_dt(m, case)
        # binary-image search: three shrink factors from the shapes themselves (seed 0), and the default-like
        # f = 0.2 from randomly perturbed starts (seeds 1, 2)
        for seed in seeds:
            for f in ((0.5, 0.2, 0.05) if seed == 0 else (0.2,)):
                recs.append(run_bitss(m, case, seed, f, perturb=0.0 if seed == 0 else 0.02))
        # elastic band: the default FIRE step once (its failure is deterministic), the step below the stability
        # limit from two perturbed straight starts, and once through the known saddle
        recs.append(run_neb(m, case, 0, "straight"))
        for seed in seeds[:2]:
            recs.append(run_neb(m, case, seed, "straight", dt=dt))
        recs.append(run_neb(m, case, 0, "through the saddle", dt=dt))
        out["cases"][name] = dict(E_a=m.E(case["a"]), E_b=m.E(case["b"]), E_ts=m.E(case["ts"]),
                                  largest_hessian_eigenvalue=lam, records=recs)
        print(f"--- {name}: barriers {m.E(case['ts']) - m.E(case['a']):.1f} / {m.E(case['ts']) - m.E(case['b']):.1f} mJ")
        for r in recs:
            c = r["counts"]
            extra = r.get("error") or r.get("message") or ""
            print(f"  {r['method']:30s} {r['settings']:40s} seed {r['seed']}: success {r.get('success')}, "
                  f"{r.get('kind', '-')}, E/g/H {c['energy']}/{c['gradient']}/{c['hessian']}, "
                  f"{r.get('seconds', 0):.1f} s {extra}")
    out["seconds"] = time.time() - t_all
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("methods_quick.json" if quick else "methods.json")).write_text(json.dumps(paper._json(out), indent=1))
    print(f"total {out['seconds']:.0f} s")
    return out


HESSIAN_IN_GRADIENTS = 5      # measured cost of one Hessian (130 us) over one gradient (27 us); 15 by finite differences


def table(out, extra=None):
    """Markdown table: success over seeds, evaluations (and gradient-equivalents), wall time, stop reasons.
    Band rows come from ``extra`` (the reruns that record whether the climbing image switched on) when given."""
    def geq(c):
        return c["gradient"] + HESSIAN_IN_GRADIENTS * c["hessian"]

    rows = ["| Case | Method and settings | Success | Gradients (energies, Hessians) per run | Gradient-equivalents | "
            "Wall time per run (one core, shared machine) | Why it stopped |",
            "|---|---|---|---|---|---|---|"]
    st = out["minima"]["per_seed"]
    n_ok, n = sum(r["reached_minimum"] for r in st), sum(r["starts"] for r in st)
    g = sum(r["counts"]["gradient"] for r in st) / n
    rows.append(f"| stable shapes | L-BFGS from random starts in a box, Newton polish | {n_ok} of {n} starts reached a "
                f"minimum; all 7 shapes in {sum(r['all_7_found'] for r in st)} of {len(st)} seeds | {g:.0f} per start | "
                f"{g:.0f} | {np.mean([r['seconds'] / r['starts'] for r in st]):.2f} s | - |")
    if extra and "minima_newton" in extra:
        st = extra["minima_newton"]
        n_ok, n = sum(r["reached_minimum"] for r in st), sum(r["starts"] for r in st)
        g = sum(r["counts"]["gradient"] for r in st) / n
        h = sum(r["counts"]["hessian"] for r in st) / n
        rows.append(f"| stable shapes | trust-region Newton (scipy trust-exact) from the same starts, Newton polish | "
                    f"{n_ok} of {n}; all 7 shapes in {sum(r['all_7_found'] for r in st)} of {len(st)} seeds | "
                    f"{g:.0f} ({h:.0f} Hessians) per start | {g + HESSIAN_IN_GRADIENTS * h:.0f} | "
                    f"{np.mean([r['seconds'] / r['starts'] for r in st]):.3f} s | - |")
    for name, c in out["cases"].items():
        recs = [r for r in c["records"] if not r["method"].startswith("elastic")]
        if extra and name in extra.get("cases", {}):
            recs += extra["cases"][name]["records"]
        else:
            recs += [r for r in c["records"] if r["method"].startswith("elastic")]
        groups = {}
        for r in recs:
            groups.setdefault((r["method"], r["settings"]), []).append(r)
        for (meth, sett), rs in groups.items():
            ok = sum(bool(r.get("success")) for r in rs)
            after = sum(bool(r.get("success_after_newton")) for r in rs)
            G = [r["counts"]["gradient"] for r in rs]
            E = [r["counts"]["energy"] for r in rs]
            H = [r["counts"]["hessian"] for r in rs]
            Q = [geq(r["counts"]) for r in rs]
            t = [r.get("seconds", 0.0) for r in rs]
            why = []
            for r in rs:
                if r.get("error"):
                    why.append(r["error"][:60])
                elif "converged" in r:
                    band = (f"band converged ({r['iterations']} iterations)" if r["converged"] else
                            f"band not converged in {r['iterations']} iterations (largest force {r['max_force']:.2g})")
                    climb = "climbing image on" if r.get("climbing_switched_on") else "climbing image never switched on"
                    if r.get("refined") and r.get("success_after_newton"):
                        newton = "Newton from the top image reaches the saddle"
                    elif r.get("refined"):
                        newton = f"Newton from the top image ends on a {r.get('kind')}"
                    else:
                        newton = "Newton from the top image does not converge"
                    why.append(f"{band}; {climb}; {newton}")
                elif r.get("success"):
                    why.append("reached the saddle")
                else:
                    why.append(f"ended on a {r.get('kind')} ({r.get('distance_to_reference', float('nan')):.2g} from the saddle)")
            okt = f"{ok} of {len(rs)}" + (f" ({after} after Newton)" if meth.startswith("elastic") else "")
            rng = (lambda v: f"{min(v)}" if min(v) == max(v) else f"{min(v)}-{max(v)}")
            rows.append(f"| {name} | {meth}, {sett} | {okt} | {rng(G)} ({rng(E)}, {rng(H)}) | {rng(Q)} | "
                        f"{np.mean(t):.1f} s | {'; '.join(sorted(set(why)))} |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--table", action="store_true", help="print the table from results/methods.json")
    ap.add_argument("--extra", action="store_true", help="only the runs added after review (about 7 min)")
    a = ap.parse_args()
    if a.extra:
        extra()
    elif a.table:
        ex = HERE / "results" / "methods_extra.json"
        print(table(json.loads((HERE / "results" / "methods.json").read_text()),
                    json.loads(ex.read_text()) if ex.exists() else None))
    else:
        print(table(main(a.quick)))
