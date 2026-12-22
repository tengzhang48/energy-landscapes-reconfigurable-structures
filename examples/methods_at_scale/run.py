"""One run of the protocol (SETUP_CARD.md): one structure, one method, one setting, one start.

    python examples/methods_at_scale/run.py beam neb 13 0            # NEB, 13 images, unperturbed start
    python examples/methods_at_scale/run.py beam bitss 0.5 1         # BITSS, f = 0.5, perturbed start, seed 1
    python examples/methods_at_scale/run.py ribbon climb 0.01 +soft  # min-mode climb, step 0.01 D, +softest mode
    python examples/methods_at_scale/run.py cylinder gad 0.1 rand1   # GAD, dt = 0.1 / lambda_max, random direction 1
    ... --probe --cap 20000                                           # a probe (written under results/probes/)

Methods: bitss, neb, string (L-BFGS, perpendicular relaxation), euler (the small comparison's forward-Euler string),
climb (L-BFGS on the reversed force, exact mode every 10 steps), climbx (the small comparison's explicit min-mode
climb, exact mode every step), gad. Settings: bitss f; neb, string, euler number of images; climb, climbx step
cap / D; gad dt x lambda_max. Starts: double-ended
0 (the straight line or the two minima), 1, 2 (seeded perturbations); single-ended +soft, -soft, rand1, rand2.
The run is judged by the common finish: Newton on the exact sparse Hessian of the example, the exact index, and
the minima reached by sliding down both sides. Writes results/runs/<structure>__<method>__<setting>__<start>.json.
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

import structures as S  # noqa: E402
import methods as M  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

CAP = 200_000               # the budget: gradient evaluations per run (Hessian-vector products capped alike)
FRACTION = 1e-3             # the stopping rule: max |dE/dx_i| <= FRACTION x (smaller barrier) / D
N_MODES = 10                # perturbations: random combinations of the softest modes of the minimum
DOUBLE = ("bitss", "neb", "string", "euler")
SINGLE = ("climb", "climbx", "gad")


def scales(st):
    ref = json.loads((HERE / "results" / f"refs_{st.name.split()[0]}.json").read_text())
    pts = ref["points"]
    EA, EB = pts[st.A]["energy"], pts[st.B]["energy"]
    saddles = {k: v for k, v in pts.items() if v["index"] == 1}
    T = min(saddles, key=lambda k: saddles[k]["energy"])            # the lowest reference saddle
    ET = saddles[T]["energy"]
    F = min(ET - EA, ET - EB) / ref["D"]
    lam = max(pts[st.A]["lambda_max"], pts[st.B]["lambda_max"])
    return dict(D=ref["D"], F=F, eps=FRACTION * F, lam_max=lam, E_A=EA, E_B=EB, E_T=ET, T=T,
                G0=ref["G0_2norm"], E_max=EA + 100.0 * (ET - EA))


def soft_modes(st, which):
    f = S.RUNS / f"modes_{st.name.split()[0]}.npz"
    d = dict(np.load(f)) if f.exists() else {}
    if f"V_{which}" not in d:
        w, V = st.modes(st.points[which], min(N_MODES, st.n))
        d[f"w_{which}"], d[f"V_{which}"] = w, V
        np.savez(f, **d)
    return d[f"w_{which}"], d[f"V_{which}"]


def perturbation(st, which, scale, rng):
    w, V = soft_modes(st, which)
    a = rng.standard_normal(V.shape[1])
    return scale * V @ a / np.sqrt(V.shape[1])


def band(st, n, seed, sc):
    xa, xb = st.points[st.A], st.points[st.B]
    t = np.linspace(0.0, 1.0, n)[:, None]
    X = (1 - t) * xa + t * xb
    if seed > 0:
        rng = np.random.default_rng(1000 + seed)
        for i in range(1, n - 1):
            X[i] += perturbation(st, st.A if i <= (n - 1) / 2 else st.B, 0.05 * sc["D"], rng)
    return X


def single_start(st, start, sc):
    w, V = soft_modes(st, st.A)
    if start in ("+soft", "-soft"):
        u = V[:, 0] * (1.0 if start == "+soft" else -1.0)
    else:
        rng = np.random.default_rng(int(start.replace("rand", "")))
        u = V @ rng.standard_normal(V.shape[1])
    u = u / np.linalg.norm(u)
    return st.points[st.A] + 0.005 * sc["D"] * u, u


def run_method(st, method, setting, start, sc, cap):
    E = st.energy
    eps, D, lam = sc["eps"], sc["D"], sc["lam_max"]
    if method == "bitss":
        x1, x2 = st.points[st.A].copy(), st.points[st.B].copy()
        seed = int(start)
        if seed > 0:
            rng = np.random.default_rng(seed)
            x1 = x1 + perturbation(st, st.A, 0.02 * D, rng)
            x2 = x2 + perturbation(st, st.B, 0.02 * D, rng)
        return M.bitss(E, x1, x2, f=float(setting), alpha=10.0, eps=eps, cap=cap)
    if method == "neb":
        X = band(st, int(setting), int(start), sc)
        return M.neb(E, X, k=lam, eps=eps, cap=cap, climb_after=100.0 * eps, dt=0.1 / np.sqrt(lam),
                     dt_max=1.0 / np.sqrt(lam), max_move=0.02 * D)
    if method == "string":
        X = band(st, int(setting), int(start), sc)
        return M.string(E, X[0], X[-1], X, relax_iter=20, max_step=0.01 * D, eps=eps, cap=cap)
    if method == "euler":
        X = band(st, int(setting), int(start), sc)
        return M.string_euler(E, X, dt=0.5 / lam, eps=eps, cap=cap)
    x0, u = single_start(st, start, sc)
    if method == "climbx":
        return M.climb_explicit(E, x0, u, hessian=st.counting_hessian(), max_step=float(setting) * D, eps=eps,
                                cap=cap, E_max=sc["E_max"], lam_max=lam)
    if method == "climb":
        return M.climb(E, x0, u, max_step=float(setting) * D, eps=eps, cap=cap, E_max=sc["E_max"],
                       hessian=st.counting_hessian())
    if method == "gad":
        return M.gad(E, x0, u, dt=float(setting) / lam, max_step=0.03 * D, eps=eps, cap=cap, E_max=sc["E_max"])
    raise ValueError(method)


def judge(st, method, res):
    out = dict(raw_energy=None, newton=None, index=None, reached=None, ends=None, success=False)
    x = res.get("x_hat")
    if x is None or not np.all(np.isfinite(x)):
        return out
    out["raw_energy"] = float(st.E(jnp.asarray(x)))
    out["raw_gmax"] = float(np.max(np.abs(np.asarray(st.G(jnp.asarray(x))))))
    out["raw_nearest"] = st.identify(x)[0]
    out["raw_distance"] = {k: float(np.linalg.norm(x - y)) for k, y in st.points.items()}
    t = time.time()
    try:
        nt = st.newton(x)
    except Exception as ex:                                     # noqa: BLE001  (recorded, not raised)
        nt = dict(x=x, converged=False, gmax=float("nan"), steps=0, hessians=0, message=f"error: {ex}")
    out["newton"] = dict(converged=nt["converged"], gmax=nt["gmax"], steps=nt["steps"], hessians=nt["hessians"],
                         message=nt["message"], seconds=time.time() - t)
    if not nt["converged"]:
        return out
    xn = nt["x"]
    try:
        idx, lam1, v1 = st.index(xn)
    except Exception as ex:                                     # noqa: BLE001
        out["error"] = f"index: {ex}"
        return out
    out.update(index=idx, lowest_eigenvalue=lam1, energy=float(st.E(jnp.asarray(xn))))
    name, dist = st.identify(xn)
    out.update(reached=name, reached_distance=dist)
    if idx == 1:
        t = time.time()
        try:
            ends = st.descend(xn, v1)
        except Exception as ex:                                 # noqa: BLE001
            out["error"] = f"descent: {ex}"
            ends = (None, None)
        names = [None if e is None else st.identify(e)[0] for e in ends]
        out["ends"] = names
        out["end_energies"] = [None if e is None else float(st.E(jnp.asarray(e))) for e in ends]
        out["descent_seconds"] = time.time() - t
        if method in DOUBLE:
            out["success"] = bool(res["converged"] and sorted(map(str, names)) == sorted([st.A, st.B]))
        else:
            out["success"] = bool(res["converged"] and st.A in names)
    out["x_newton"] = xn
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structure")
    ap.add_argument("method", choices=DOUBLE + SINGLE)
    ap.add_argument("setting")
    ap.add_argument("start")
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--sub", default=None, help="results subfolder (default: runs, or probes with --probe)")
    a = ap.parse_args()
    t0 = time.time()
    st = S.BUILDERS[a.structure]()
    sc = scales(st)
    t1 = time.time()
    try:
        res = run_method(st, a.method, a.setting, a.start, sc, a.cap)
    except Exception as ex:                                     # noqa: BLE001  (recorded as the run's outcome)
        import traceback
        res = dict(x_hat=None, converged=False, message=f"raised: {type(ex).__name__}: {ex}",
                   counts=dict(grad=-1, energy=-1, hvp=-1), traceback=traceback.format_exc()[-2000:])
    jax.effects_barrier()
    wall = time.time() - t1
    rec = dict(structure=a.structure, n=st.n, method=a.method, setting=a.setting, start=a.start, cap=a.cap,
               probe=a.probe, scales=sc, device=jax.default_backend(), method_seconds=wall,
               converged=bool(res["converged"]), message=res["message"], counts=res["counts"])
    for k, v in res.items():
        if k in ("x_hat", "x1", "x2", "images", "converged", "message", "counts"):
            continue
        rec[k] = v
    if not a.no_judge:
        j = judge(st, a.method, res)
        xn = j.pop("x_newton", None)
        rec["judge"] = j
        rec["success"] = j["success"]
    rec["total_seconds"] = time.time() - t0
    sub = a.sub or ("probes" if a.probe else "runs")
    out = HERE / "results" / sub
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.structure}__{a.method}__{a.setting}__{a.start}"
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
    keep = {"x_hat": res.get("x_hat")}
    if res.get("images") is not None:
        keep["images"] = res["images"]
    if not a.no_judge and xn is not None:
        keep["x_newton"] = xn
    (S.RUNS / sub).mkdir(parents=True, exist_ok=True)
    np.savez(S.RUNS / sub / f"{tag}.npz", **{k: np.asarray(v) for k, v in keep.items() if v is not None})
    j = rec.get("judge", {})
    print(f"{tag}: {res['message']}; counts {res['counts']}; {wall:.0f} s; finish: reached {j.get('reached')} "
          f"(index {j.get('index')}, E {j.get('energy')}), ends {j.get('ends')}, success {rec.get('success')}",
          flush=True)


if __name__ == "__main__":
    main()
