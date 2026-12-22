"""Part 3: survey methods side by side on the flat-to-expanded transition state of Design III-C.

    python examples/inflatable_origami/methods.py            # all methods and seeds (about 10-20 min, one core)
    python examples/inflatable_origami/methods.py --quick    # one seed per method

Case: Design III-C (66 unknowns), kappa = 1e-6, rho = 1e3, rest = 0. The reference
transition state is the one of run.py (volume path, then Newton): index 1.

Methods (all from reconfig and reconfig.jax):
- Newton refinement (reconfig.refine_saddle) from three starts: the volume-path point where the pressure
  falls through zero (the route of run.py), the highest point of the straight segment between the two
  minima, the highest point of the rigid-facet path (every facet moved as a rigid body from its flat to its
  expanded placement, rotation by slerp; model.Unit.rigid_facet_path);
- binary-image transition state search (reconfig.bitss) with Newton refinement: from the two minima with
  the default weights (alpha = 10) and with alpha = 25, from randomly perturbed minima, and from two
  volume-path states on either side of the barrier;
- nudged elastic band with a climbing image (reconfig.neb), 13 images: from the straight segment and from
  the rigid-facet path (unperturbed and perturbed);
- simplified string method (reconfig.jax.string_method), 13 images, from the same two starts, followed by
  a climb along the softest mode (reconfig.jax.climb) and Newton (reconfig.refine_saddle);
- climb along the softest mode alone, single-ended, from randomly perturbed minima.

Counting, one rule for every method: a "gradient equivalent" is one evaluation that returns a gradient (a
NumPy gradient call, a JAX energy-and-gradient evaluation, a JAX Hessian-vector product); a dense Hessian
counts as n = 66 of them. Evaluations of the energy alone (NumPy energy calls, JAX energy evaluations without a
derivative) are listed in their own column and not added, for every method. The NumPy methods are counted
through a counting landscape; the JAX methods through a custom derivative rule around the energy that counts
evaluations with and without a derivative separately. The cost of producing each method's start (the minima,
the volume path, the scans along the straight segment and the rigid-facet path) is measured with the same
counter and given in its own column. Success: the end point is a stationary point (|grad| <= 1e-9) with one
negative Hessian eigenvalue and the reference energy to 1e-6 relative. Writes results/methods.json.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import geometry as G  # noqa: E402
import landscape as LS  # noqa: E402
import model as M  # noqa: E402
import solvers as S  # noqa: E402

from reconfig import bitss, max_along_segment, neb, refine_saddle  # noqa: E402
import reconfig.jax as RJ  # noqa: E402

KAPPA, RHO = 1e-6, 1e3
N_IMAGES = 13


class Counter:
    """E, g, H: NumPy energy, gradient and dense-Hessian calls; jE, jD: JAX evaluations without and with a
    derivative (energy and gradient, or a Hessian-vector product)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.E = self.g = self.H = self.jE = self.jD = 0

    def counts(self, n):
        return dict(energy=self.E, gradient=self.g, hessian=self.H, jax_energy=self.jE, jax_derivative=self.jD,
                    energy_only=self.E + self.jE, equivalent=self.g + self.jD + n * self.H)


C = Counter()


def setup():
    u = M.Unit(G.paper_designs()["III-C"], kappa=KAPPA, rho=RHO)
    prm = u.params()
    base = u.landscape(prm)
    from reconfig import Landscape

    def E(x):
        C.E += 1
        return base.E(x)

    def g(x):
        C.g += 1
        return base.grad(x)

    def H(x):
        C.H += 1
        return base.hess(x)

    L = Landscape(E, g, H)
    total = u._fns["total"]

    def cb_energy(v):
        C.jE += int(np.asarray(v).size)          # one per state (a batch of images counts each image)

    def cb_derivative(v):
        C.jD += int(np.asarray(v).size)

    @jax.custom_jvp
    def jenergy(x):                              # evaluated without a derivative
        jax.debug.callback(cb_energy, x[0])
        return total(x, prm)

    @jenergy.defjvp
    def _jenergy_jvp(primals, tangents):         # evaluated with a derivative: gradient or Hessian-vector product
        (x,), (t,) = primals, tangents
        jax.debug.callback(cb_derivative, x[0])
        return jax.jvp(lambda z: total(z, prm), (x,), (t,))

    return u, prm, L, jenergy


def verdict(L, x, E_ref, gtol=1e-9):
    """Classify an end point; returns (success, info)."""
    if x is None or not np.all(np.isfinite(x)):
        return False, dict(cause="no end point")
    g = float(np.linalg.norm(L.grad(x)))
    w = np.linalg.eigvalsh(L.hess(x))
    idx = int(np.sum(w < -1e-12))
    E = L.E(x)
    ok = g <= gtol and idx == 1 and abs(E - E_ref) <= 1e-6 * abs(E_ref)
    cause = "" if ok else (f"not stationary (|grad| = {g:.2e})" if g > gtol else
                           f"index {idx}, E = {E:.4e}" if idx != 1 else f"another saddle, E = {E:.4e}")
    return ok, dict(E=E, grad=g, index=idx, cause=cause)


ONLY = None     # run only the methods whose name contains this text (--only)


def run_one(name, fn, u, L, E_ref, start=None):
    """Run fn() -> end point, counting evaluations made by fn only (the verdict is not charged); start: the
    measured cost of producing the start, (label, counts)."""
    if ONLY is not None and ONLY not in name:
        return None
    C.reset()
    t0 = time.time()
    try:
        x, extra = fn()
        err = ""
    except Exception as e:  # a failure is a result: record its cause
        x, extra, err = None, {}, f"{type(e).__name__}: {e}"
    secs = time.time() - t0
    counts = C.counts(u.n)
    ok, info = verdict(L, x, E_ref)
    if err:
        info["cause"] = err
    st_label, st = start if start is not None else ("nothing (closed form)", dict(equivalent=0, energy_only=0))
    rec = dict(method=name, success=bool(ok), seconds=secs, counts=counts, start_from=st_label, start_counts=st,
               total_equivalent=counts["equivalent"] + st["equivalent"], **info, **extra)
    print(f"{name:58s} {'ok  ' if ok else 'FAIL'} E={info.get('E', float('nan')):.5e} "
          f"grad-eq {counts['equivalent']:8d} + start {st['equivalent']:6d} ({secs:6.1f} s) {info.get('cause', '')}",
          flush=True)
    return rec


def main(quick=False):
    u, prm, L, jenergy = setup()
    # reference states and transition state (not charged to any method)
    xf, xe, info = LS.states(u, prm)
    path = LS.volume_path(u, prm)
    xts, ti = LS.transition_state(u, prm, path)
    E_ref = ti["E"]
    print(f"reference: TS E = {E_ref:.6e}, index {ti['index']}; flat E = {info['flat']['E']:.2e}, "
          f"expanded E = {info['expanded']['E']:.4e}")
    E_line, _ = max_along_segment(L, xf, xe, 201)
    kin = u.rigid_facet_path(xf, xe, 201)
    E_kin = np.array([L.E(x) for x in kin])
    print(f"highest energy on the straight segment between the minima: {E_line:.3e} "
          f"({E_line / E_ref:.0f} x the barrier); on the rigid-facet path: {E_kin.max():.3e}")
    seeds = [1] if quick else [1, 2, 3]
    recs = []

    # cost of the starts, counted like the methods
    C.reset()
    xf_c = S.relax(L, u.x_flat)
    c_flat = C.counts(u.n)
    C.reset()
    xe_c = S.relax(L, u.x_dep)
    c_exp = C.counts(u.n)
    C.reset()
    with _unit_counting(u):
        p_c = LS.volume_path(u, prm)                     # the whole volume sweep
    c_path = C.counts(u.n)
    add = lambda *cs: dict(equivalent=sum(c["equivalent"] for c in cs),  # noqa: E731
                           energy_only=sum(c["energy_only"] for c in cs))
    scan = dict(equivalent=0, energy_only=201)          # 201 energies along a segment or path
    st_minima = ("both minima", add(c_flat, c_exp))
    st_flat, st_exp = ("flat minimum", add(c_flat)), ("expanded minimum", add(c_exp))
    st_path = ("volume path", add(c_path))
    st_line = ("both minima and 201 energies on the straight segment", add(c_flat, c_exp, scan))
    st_kin = ("both minima and 201 energies on the rigid-facet path", add(c_flat, c_exp, scan))
    print(f"starts: flat minimum {c_flat}, expanded minimum {c_exp}, volume path {c_path}; "
          f"same states as the reference: {np.linalg.norm(xf_c - xf):.1e}, {np.linalg.norm(xe_c - xe):.1e}")

    # Newton refinement alone
    def newton_from_volume_path():
        downs = [z for z in LS.zero_crossings(p_c) if z[0] == "down"]
        _, i, Vz = downs[0]
        t = (Vz - p_c["V"][i]) / (p_c["V"][i + 1] - p_c["V"][i])
        x0 = (1 - t) * p_c["X"][i] + t * p_c["X"][i + 1]
        x, okk = refine_saddle(L, x0, gtol=1e-11)
        return x, dict(start="volume path, p = 0")

    def newton_from(x0, label):
        def f():
            x, okk = refine_saddle(L, x0, gtol=1e-11, max_iter=100)
            return x, dict(start=label)
        return f

    recs.append(run_one("Newton from the volume path at p = 0 (route of run.py)", newton_from_volume_path, u, L, E_ref,
                        st_path))
    _, x_line = max_along_segment(L, xf, xe, 201)
    recs.append(run_one("Newton from the top of the straight segment", newton_from(x_line, "straight segment"), u, L,
                        E_ref, st_line))
    recs.append(run_one("Newton from the top of the rigid-facet path",
                        newton_from(kin[int(np.argmax(E_kin))], "rigid-facet path"), u, L, E_ref, st_kin))

    # BITSS
    def bitss_run(x1, x2, alpha, label):
        def f():
            r = bitss(L, x1, x2, alpha=alpha)
            return r.saddle, dict(start=label, refined=bool(r.refined), rounds=len(r.history), alpha=alpha,
                                  energy_scale=r.energy_scale)
        return f

    recs.append(run_one("BITSS from the two minima, alpha = 10", bitss_run(xf, xe, 10.0, "minima"), u, L, E_ref,
                        st_minima))
    recs.append(run_one("BITSS from the two minima, alpha = 25", bitss_run(xf, xe, 25.0, "minima"), u, L, E_ref,
                        st_minima))
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x1 = xf + 0.01 * rng.standard_normal(u.n)
        x2 = xe + 0.01 * rng.standard_normal(u.n)
        recs.append(run_one(f"BITSS from perturbed minima, seed {sd}", bitss_run(x1, x2, 10.0, f"perturbed minima {sd}"),
                            u, L, E_ref, st_minima))
    iV = lambda f: int(np.argmin(np.abs(path["V"] / path["V_c"] - f)))  # noqa: E731
    recs.append(run_one("BITSS from volume-path states at V/Vc = 0.70 and 0.90",
                        bitss_run(path["X"][iV(0.70)], path["X"][iV(0.90)], 10.0, "volume path 0.70/0.90"), u, L, E_ref,
                        st_path))

    # NEB with climbing image (FIRE); dt below the stability limit of the stiff facet modes
    lam_max = float(np.linalg.eigvalsh(L.hess(xe))[-1])
    dt = 0.5 / np.sqrt(lam_max)

    def neb_run(images, label):
        def f():
            r = neb(L, images, k=1e-3, climb=True, ftol=1e-8, max_iter=20000, dt=dt, dt_max=4 * dt,
                    climb_after=1e-5)
            x = r.saddle
            xr, okk = refine_saddle(L, x, gtol=1e-11)
            return (xr if okk else x), dict(start=label, converged=bool(r.converged), iterations=r.iterations,
                                             max_force=r.max_force, newton_after=bool(okk), message=r.message)
        return f

    straight = np.linspace(0, 1, N_IMAGES)[:, None] * (xe - xf)[None, :] + xf[None, :]
    kin13 = u.rigid_facet_path(xf, xe, N_IMAGES)
    recs.append(run_one("NEB-CI from the straight segment", neb_run(straight, "straight"), u, L, E_ref, st_minima))
    recs.append(run_one("NEB-CI from the rigid-facet path", neb_run(kin13, "rigid-facet path"), u, L, E_ref, st_minima))
    for sd in seeds[:2]:
        rng = np.random.default_rng(sd)
        im = kin13.copy()
        im[1:-1] += 0.01 * rng.standard_normal(im[1:-1].shape)
        recs.append(run_one(f"NEB-CI from the perturbed rigid-facet path, seed {sd}", neb_run(im, f"perturbed {sd}"),
                            u, L, E_ref, st_minima))

    # string method, then climb along the softest mode, then Newton
    sched = lambda step: 0.02 if step < 5 else 0.005 if step < 10 else 0.001 if step < 20 else 0.0002  # noqa: E731

    def string_run(images, label):
        def f():
            s = RJ.string_method(jenergy, images[0], images[-1], n_images=N_IMAGES, n_steps=30, relax_iter=100,
                                 max_step=sched, initial=images)
            i = s.highest
            r, lam, v = RJ.climb(jenergy, jnp.asarray(s.images[i]), s.tangent(i), gtol=1e-7, max_step=2e-3,
                                 update_every=50, max_iter=20000)
            x, okk = refine_saddle(L, np.asarray(r.x), gtol=1e-11)
            return x, dict(start=label, highest_image=int(i), string_E_max=float(s.energies.max()),
                           climb_iterations=int(r.iterations), climb_status=r.message, newton_after=bool(okk),
                           lam_after_climb=float(lam))
        return f

    recs.append(run_one("string (30 x 100 steps) + climb + Newton, straight start", string_run(straight, "straight"), u,
                        L, E_ref, st_minima))
    recs.append(run_one("string (30 x 100 steps) + climb + Newton, rigid-facet start",
                        string_run(kin13, "rigid-facet path"), u, L, E_ref, st_minima))
    for sd in seeds[:2]:
        rng = np.random.default_rng(sd)
        im = kin13.copy()
        im[1:-1] += 0.01 * rng.standard_normal(im[1:-1].shape)
        recs.append(run_one(f"string + climb + Newton, perturbed rigid-facet start, seed {sd}",
                            string_run(im, f"perturbed {sd}"), u, L, E_ref, st_minima))

    # climb along the softest mode alone, single-ended from perturbed minima
    def climb_run(x0, label, gtol=1e-7):
        def f():
            r, lam, v = RJ.climb(jenergy, jnp.asarray(x0), None, gtol=gtol, max_step=2e-3, update_every=50,
                                 max_iter=20000)
            x, okk = refine_saddle(L, np.asarray(r.x), gtol=1e-11)
            return x, dict(start=label, climb_gtol=gtol, climb_iterations=int(r.iterations), climb_status=r.message,
                           newton_after=bool(okk), lam_after_climb=float(lam))
        return f

    for sd in seeds:
        rng = np.random.default_rng(sd)
        recs.append(run_one(f"climb along the softest mode from the expanded minimum, seed {sd}",
                            climb_run(xe + 1e-3 * rng.standard_normal(u.n), f"expanded {sd}"), u, L, E_ref, st_exp))
        x0 = xf + 1e-3 * rng.standard_normal(u.n)
        # gtol = 1e-7 is a set-up failure: the force along the soft mode near the flat minimum is below it, so the
        # climb stops at once; kept, and run again with a gtol below that force
        recs.append(run_one(f"climb along the softest mode from the flat minimum, seed {sd}",
                            climb_run(x0, f"flat {sd}"), u, L, E_ref, st_flat))
        recs.append(run_one(f"climb along the softest mode from the flat minimum, gtol 1e-10, seed {sd}",
                            climb_run(x0, f"flat {sd}", gtol=1e-10), u, L, E_ref, st_flat))

    recs = [r for r in recs if r is not None]
    out = dict(case=dict(design="III-C", kappa=KAPPA, rho=RHO, n_unknowns=u.n, E_ts=E_ref, E_line=E_line,
                         E_rigid_facet_path_max=float(E_kin.max()), neb_dt=dt), records=recs)
    (HERE / "results").mkdir(exist_ok=True)
    path_out = HERE / "results" / ("methods_quick.json" if quick else "methods.json")
    if ONLY is not None and path_out.exists():          # merge into the stored results
        old = json.loads(path_out.read_text())
        names = {r["method"] for r in recs}
        out["records"] = [r for r in old["records"] if r["method"] not in names] + recs
    path_out.write_text(json.dumps(out, indent=1, default=float))
    return out


class _unit_counting:
    """Count the unit-level evaluations made by the volume path (energy, gradient, Hessian of E; the volume
    derivatives are counted with them: a volume gradient as a gradient, a volume Hessian as a Hessian)."""

    names = (("E", "E"), ("grad", "g"), ("hess", "H"), ("dvolume", "g"), ("hvolume", "H"))

    def __init__(self, u):
        self.u = u

    def __enter__(self):
        for name, attr in self.names:
            f = getattr(self.u, name)

            def wrapped(*a, _f=f, _attr=attr, **k):
                setattr(C, _attr, getattr(C, _attr) + 1)
                return _f(*a, **k)
            setattr(self.u, name, wrapped)

    def __exit__(self, *exc):
        for name, _ in self.names:
            delattr(self.u, name)          # back to the class methods
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None, help="run only the methods whose name contains this text")
    a = ap.parse_args()
    ONLY = a.only
    main(a.quick)
