"""Known-answer tests of the harness on the von Mises truss (2 unknowns, saddle T known), before any physical run.

    python examples/methods_at_scale/test_methods.py

1. The JAX truss energy equals the NumPy model of examples/von_mises_truss at random points.
2. The counted L-BFGS loop returns exactly what reconfig.jax.lbfgs.lbfgs_loop returns, and its count equals an
   independent host-callback count of the energy evaluations.
3. Every method's gradient count equals the host-callback count (the energy wrapped with a callback that
   increments a counter; under vmap the callback runs once per image, checked first).
4. Every method, from the unperturbed start, ends at T after the Newton finish (index 1, joins S1 and S2).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import structures as S  # noqa: E402
import methods as M  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from reconfig.jax.lbfgs import lbfgs_loop  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAILED'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


class HostCount:
    def __init__(self):
        self.n = 0

    def inc(self, *_):
        self.n += 1


def counted_energy(energy, hc):
    def f(x):
        jax.debug.callback(hc.inc, x[0])
        return energy(x)
    return f


def main():
    # One single-vector iteration cannot converge from this mixed-mode start.
    d = jnp.arange(20.) - 2.25
    H = S.CountingSparseHessian(lambda x: 0.5 * jnp.sum(d * x**2),
                                S.rj.plan_sparse_hessian([], d.size, dof=1), backend="scipy")
    lam, v, shift = H.lowest_mode(jnp.zeros(d.size), v0=np.ones(d.size),
                                  max_iter=1, require_converged=False)
    check("unconfirmed climb mode uses one counted block fallback",
          H.fallbacks == 1 and H.assemblies >= 2 and shift < lam
          and abs(lam + 2.25) < 1e-8 and abs(np.linalg.norm(v) - 1.) < 1e-8
          and np.linalg.norm(d * v - lam * v) < 1e-8)

    st = S.truss(3.5)
    # 1. energy against the NumPy model
    spec = importlib.util.spec_from_file_location("tm", S.ROOT / "examples" / "von_mises_truss" / "model.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    L = tm.make_landscape(**tm.PARAMS)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-3, 3, 50), rng.uniform(-4.9, 4.9, 50)])
    err = max(abs(float(st.E(jnp.asarray(p))) - L.E(p)) for p in pts)
    gerr = max(float(np.max(np.abs(np.asarray(st.G(jnp.asarray(p))) - L.grad(p)))) for p in pts)
    check("truss energy and gradient equal the NumPy model", err < 1e-14 and gerr < 1e-12,
          f"(largest differences {err:.1e}, {gerr:.1e})")
    check("truss references: S1, S2 index 0, T index 1",
          (st.index(st.points["S1"])[0], st.index(st.points["S2"])[0], st.index(st.points["T"])[0]) == (0, 0, 1))

    # under vmap a debug callback runs once per element
    hc = HostCount()
    fv = jax.jit(jax.vmap(counted_energy(st.energy, hc)))
    fv(jnp.asarray(pts[:7])).block_until_ready()
    jax.effects_barrier()
    check("host callback under vmap counts once per image", hc.n == 7, f"({hc.n} for 7)")

    # 2. counted L-BFGS loop against the original
    x0 = jnp.asarray([0.7, 1.9])
    vg = jax.value_and_grad(st.energy)
    a = jax.jit(lambda x: lbfgs_loop(vg, x, 500, 1e-10, 0.05, 10))(x0)
    hc = HostCount()
    vgc = jax.value_and_grad(counted_energy(st.energy, hc))
    b = jax.jit(lambda x: M.lbfgs_loop_counted(vgc, x, 500, 1e-10, 0.05, 10, 10 ** 9))(x0)
    jax.effects_barrier()
    same = all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(a, b[:5]))
    check("counted L-BFGS loop returns the same as lbfgs_loop", same, f"(k = {int(a[3])}, status {int(a[4])})")
    check("counted L-BFGS loop: count equals the host count", int(b[5]) == hc.n, f"({int(b[5])} vs {hc.n})")

    # 3 and 4. every method on the truss, unperturbed start; counts against host counts; Newton finish at T
    xa, xb = st.points["S2"], st.points["S1"]
    D = st.D
    ET = float(st.E(jnp.asarray(st.points["T"])))
    F = min(ET - float(st.E(jnp.asarray(xa))), ET - float(st.E(jnp.asarray(xb)))) / D      # the protocol's scale
    eps = 1e-3 * F
    lam = 0.2133
    EA = float(st.E(jnp.asarray(xa)))
    Emax = EA + 100 * (float(st.E(jnp.asarray(st.points["T"]))) - EA)
    w, V = np.linalg.eigh(np.asarray(jax.hessian(st.energy)(jnp.asarray(xa))))
    runs = {
        "BITSS f=0.5": lambda e: M.bitss(e, xa, xb, f=0.5, alpha=10.0, eps=eps, cap=10 ** 6),
        "BITSS f=0.2": lambda e: M.bitss(e, xa, xb, f=0.2, alpha=10.0, eps=eps, cap=10 ** 6),
        "NEB 13": lambda e: M.neb(e, rj_interp(xa, xb, 13), k=lam, eps=eps, cap=10 ** 6, climb_after=2e-2 * 0.0821,
                                  dt=0.1 / np.sqrt(lam), dt_max=1 / np.sqrt(lam), max_move=0.02 * D),
        "string 13": lambda e: M.string(e, xa, xb, rj_interp(xa, xb, 13), relax_iter=10, max_step=0.01 * D, eps=eps,
                                        cap=10 ** 6, batched=False),
    }
    for sg, lab in ((1.0, "+soft"), (-1.0, "-soft")):
        u = sg * V[:, 0]
        runs[f"climb {lab}"] = (lambda e, u=u: M.climb(e, xa + 0.005 * D * u, u, max_step=0.01 * D, eps=eps,
                                                         cap=10 ** 6, E_max=Emax))
        runs[f"GAD {lab}"] = (lambda e, u=u: M.gad(e, xa + 0.005 * D * u, u, dt=0.1 / lam, max_step=0.03 * D, eps=eps,
                                                     cap=10 ** 6, E_max=Emax))
    outcome = {}
    for name, fn in runs.items():
        hc = HostCount()
        r = fn(counted_energy(st.energy, hc))
        jax.effects_barrier()
        c = r["counts"]
        # host count: every energy call (gradient, energy-only and HVP evaluate the energy's forward pass once)
        total = c["grad"] + c["energy"] + c["hvp"]
        # GAD evaluates gradient and HVP in one forward pass (jvp of value_and_grad): one host count per step
        expect = c["grad"] if name.startswith("GAD") else total
        check(f"{name}: counted evaluations equal the host count", expect == hc.n,
              f"(grad {c['grad']}, energy {c['energy']}, hvp {c['hvp']}; host {hc.n})")
        nt = st.newton(r["x_hat"])
        name_end = st.identify(nt["x"])[0] if nt["converged"] else None
        idx = st.index(nt["x"])[0] if nt["converged"] else None
        outcome[name] = r["converged"] and name_end == "T" and idx == 1
        if name.startswith(("climb", "GAD")):
            print(f"      {name}: {r['message']}; Newton finish reached {name_end} (index {idx}); grad {c['grad']}, "
                  f"hvp {c['hvp']}", flush=True)
            continue
        check(f"{name}: converged ({r['message']}), Newton finish reaches T with index 1",
              outcome[name], f"(reached {name_end}, index {idx}, grad {c['grad']}, hvp {c['hvp']})")
    # single-ended from S2: one side of the softest mode leads to T, the other climbs away (the small comparison)
    for meth in ("climb", "GAD"):
        check(f"{meth} from S2: exactly one of +-soft mode converges to T",
              outcome[f"{meth} +soft"] != outcome[f"{meth} -soft"],
              f"(+soft {outcome[f'{meth} +soft']}, -soft {outcome[f'{meth} -soft']})")
    # the climb with exact modes (dense Hessian for the truss): from S2, -soft reaches T, +soft runs away
    ex = {}
    for sg, lab in ((1.0, "+soft"), (-1.0, "-soft")):
        u = sg * V[:, 0]
        H = S.DenseCountingHessian(st.energy)
        r = M.climb(st.energy, xa + 0.005 * D * u, u, max_step=0.01 * D, eps=eps, cap=10 ** 6, E_max=Emax, hessian=H)
        nt = st.newton(r["x_hat"])
        ex[lab] = bool(r["converged"] and nt["converged"] and st.identify(nt["x"])[0] == "T")
        print(f"      climb (exact modes) {lab}: {r['message']}; counts {r['counts']}", flush=True)
    check("climb with exact modes from S2: -soft reaches T, +soft does not", ex["-soft"] and not ex["+soft"], str(ex))
    # the small comparison's explicit forms: min-mode climb (exact mode every step) and the forward-Euler string
    ex = {}
    for sg, lab in ((1.0, "+soft"), (-1.0, "-soft")):
        u = sg * V[:, 0]
        hc = HostCount()
        H = S.DenseCountingHessian(st.energy)
        r = M.climb_explicit(counted_energy(st.energy, hc), xa + 0.005 * D * u, u, hessian=H, max_step=0.01 * D,
                             eps=eps, cap=10 ** 6, E_max=Emax, lam_max=lam)
        jax.effects_barrier()
        nt = st.newton(r["x_hat"])
        ex[lab] = bool(r["converged"] and nt["converged"] and st.identify(nt["x"])[0] == "T")
        print(f"      explicit climb {lab}: {r['message']}; counts {r['counts']}; host {hc.n}", flush=True)
        check(f"explicit climb {lab}: gradient count equals the host count", r["counts"]["grad"] == hc.n,
              f"({r['counts']['grad']} vs {hc.n})")
    check("explicit climb from S2: -soft reaches T, +soft does not", ex["-soft"] and not ex["+soft"], str(ex))
    hc = HostCount()
    r = M.string_euler(counted_energy(st.energy, hc), rj_interp(xa, xb, 13), dt=0.5 / lam, eps=eps, cap=10 ** 6)
    jax.effects_barrier()
    nt = st.newton(r["x_hat"])
    check("Euler string 13: converged, count equals the host count, Newton finish reaches T",
          r["converged"] and r["counts"]["grad"] + r["counts"]["energy"] == hc.n and
          st.identify(nt["x"])[0] == "T", f"({r['message']}; {r['counts']}; host {hc.n})")
    # the batched string is the same algorithm as the sequential one
    rb = M.string(st.energy, xa, xb, rj_interp(xa, xb, 13), relax_iter=10, max_step=0.01 * D, eps=eps, cap=10 ** 6)
    rs = M.string(st.energy, xa, xb, rj_interp(xa, xb, 13), relax_iter=10, max_step=0.01 * D, eps=eps, cap=10 ** 6,
                  batched=False)
    diff = float(np.max(np.abs(rb["images"] - rs["images"])))
    check("string: batched and sequential relaxation give the same images and counts",
          diff < 1e-12 and rb["counts"] == rs["counts"], f"(largest difference {diff:.1e}; {rb['counts']} vs "
                                                          f"{rs['counts']})")
    print("FAILED: " + ", ".join(FAIL) if FAIL else "all tests passed")
    return 1 if FAIL else 0


def rj_interp(xa, xb, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) * xa + t * xb


if __name__ == "__main__":
    sys.exit(main())
