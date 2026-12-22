"""Step 4: survey methods side by side on the ribbon (3160 unknowns).

    python examples/magnetic_ribbon/methods_run.py zero        # C <-> L without field
    python examples/magnetic_ribbon/methods_run.py field       # left pattern, b = 0.01, phi = 60 deg, L <-> R

For one pair of stable states at one field, the transition state is sought with
(a) the simplified string method and a climb from its highest image (reconfig.jax), the
    initial chain perturbed by random smooth noise (one seed per run, seed 0 unperturbed);
(b) the single-ended climb along the softest mode from the first stable state, after a random
    kick (one seed per run);
(c) the transition state from a fold, followed in the field: the first state is followed to where
    it disappears, the saddle that merges with it there is found next to it, and that saddle is
    followed back to the field of the comparison, all by Newton on the exact sparse Hessian
    (deterministic; reported once).
Every result is refined by Newton on the exact sparse Hessian and accepted only with exactly one
negative eigenvalue. Recorded: success, the energy of the saddle found, energy and gradient
evaluations (counted inside the energy for (a) and (b), at every call for (c)), Newton Hessians
(each 22 Hessian-vector products), wall time, and the cause of each failure.
Writes results/methods_<case>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401

import ribbon as rb  # noqa: E402
import solvers  # noqa: E402
import saddles  # noqa: E402
import landscape_tools as lt  # noqa: E402
from states import ramp  # noqa: E402

CASES = {"zero": dict(pattern="flat", b=0.0, phi=0.0, a="C", b_state="L"),
         "field": dict(pattern="left", b=0.01, phi=60.0, a="L", b_state="R")}


def strip(d):
    return {k: v for k, v in d.items() if k != "x"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=list(CASES))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--checked-climb", action="store_true",
                    help="run only the climb with exact modes and step rejection, and add it to the results file")
    a = ap.parse_args()
    cfg = CASES[a.case]
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    pat, b, phi = cfg["pattern"], cfg["b"], cfg["phi"]
    args = (r.field(b, phi), r.coeff[pat])
    ends = {}
    for name in (cfg["a"], cfg["b_state"]):
        u = np.asarray(r.u_of(S[f"X_{name}"]))
        if b > 0:
            # raise the field at the angle of the comparison (R does not survive a ramp at 180 deg)
            u, ev, _ = ramp(r, N, u, pat, phi, np.round(np.linspace(0, b, 11)[1:], 9), log=lambda *x: None)
            if ev:
                raise RuntimeError(f"{name} does not survive the field ramp to b = {b} at phi = {phi}")
        res = N.newton_minimize(u, args, gtol=1e-8, max_step=0.05)
        idx, w, _ = N.index(res.x, args, k=2)
        ends[name] = dict(u=res.x, energy=res.energy, index=int(idx))
        print(f"{name}: E = {res.energy:.4f}, index {idx}", flush=True)
    ua, ub = ends[cfg["a"]]["u"], ends[cfg["b_state"]]["u"]
    if a.checked_climb:
        f = HERE / "results" / f"methods_{a.case}.json"
        out = json.loads(f.read_text()) if f.exists() else dict(case=a.case, config=cfg)
        out["climb_checked"] = []
        for seed in range(a.seeds):
            res = saddles.climb_checked(r, N, ends[cfg["a"]]["u"], b, phi, pat, seed=seed)
            print(f"climb (exact modes, step rejection) from {cfg['a']}, seed {seed}: success {res['success']}, "
                  f"E {res['energy']}, index {res['index']}, evals {res['evals']}, Newton Hessians "
                  f"{res['newton_hessians']}, {res['seconds']:.0f} s, climb {res['climb']}, failure {res['failure']}",
                  flush=True)
            out["climb_checked"].append(strip(res))
            f.write_text(json.dumps(out, indent=1, default=float))
        return
    out = dict(case=a.case, config=cfg, ends={k: dict(energy=v["energy"], index=v["index"]) for k, v in ends.items()},
               string=[], climb=[], follow=None)
    best_x = {}
    s_coord = (r.X[r.reps, 0] - r.X[r.reps, 0].min()) / np.ptp(r.X[r.reps, 0])
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        n_images = 12
        t = np.linspace(0, 1, n_images)[:, None]
        init = (1 - t) * ua + t * ub
        if seed > 0:
            for i in range(1, n_images - 1):
                dz = sum(rng.normal() / (k + 1) * np.sin((k + 1) * np.pi * s_coord) for k in range(4))
                pert = np.zeros_like(ua).reshape(-1, r.dof)
                pert[:, -1] = 1.0 * dz * np.sin(np.pi * t[i, 0])
                init[i] = init[i] + pert.ravel()
        t0 = time.time()
        try:
            res = saddles.string_climb_init(r, N, init, b, phi, pat)
        except Exception as e:                                       # noqa: BLE001
            res = dict(method="string+climb", success=False, failure=f"error: {e}", seconds=time.time() - t0)
        res["seed"] = seed
        if res.get("success"):
            best_x[seed] = res["x"]
        print(f"string seed {seed}: success {res.get('success')}, E {res.get('energy')}, index {res.get('index')}, "
              f"evals {res.get('evals')}, {res.get('seconds', 0):.0f} s, failure {res.get('failure')}", flush=True)
        out["string"].append(strip(res))
    out_f = HERE / "results" / f"methods_{a.case}.json"
    out_f.parent.mkdir(exist_ok=True)
    out_f.write_text(json.dumps(out, indent=1, default=float))           # saved after each method
    for start in (cfg["a"],):                       # single-ended: from the first state only
        for seed in range(a.seeds):
            res = saddles.climb_from_minimum(r, N, ends[start]["u"], b, phi, pat, seed=seed)
            res["start"] = start
            print(f"climb from {start}, seed {seed}: success {res.get('success')}, E {res.get('energy')}, "
                  f"index {res.get('index')}, evals {res.get('evals')}, {res.get('seconds', 0):.0f} s, "
                  f"failure {res.get('failure')}", flush=True)
            out["climb"].append(strip(res))
    out_f.write_text(json.dumps(out, indent=1, default=float))
    # (c) the transition state from a fold, followed in the field (Newton on the exact sparse Hessian
    # throughout): the first state is followed (continuation) to where it disappears at a fold, the saddle that
    # merges with it there is found next to it (along its softest mode), and that saddle is followed back to the
    # field of the comparison. Zero-field case: C under the left pattern's field at 180 deg, followed in strength
    # (its fold at b = 0.00125), the saddle followed back down to b = 0. Field case: L followed clockwise to its
    # fold near 16.7 deg, the saddle followed back to 60 deg. Deterministic; reported once, with every gradient
    # and Hessian counted (the continuation to the fold included).
    t0 = time.time()
    if a.case == "zero":
        cpat, kind, fixed, p0, p_targets = "left", "b", 180.0, 0.0, list(np.round(np.arange(0.00025, 0.0100001, 0.00025), 6))
    else:
        cpat, kind, fixed, p0, p_targets = pat, "phi", b, phi, list(np.arange(phi - 3.0, phi - 90.0, -3.0))
    cc = r.coeff[cpat]
    # count every energy, gradient and Hessian of this method (continuation, saddle search, following, refinement)
    cnt = dict(E=0, G=0, H=0)
    E_f, G_f, H_f = N.E, N.G, N.hessian

    def E_c(*x):
        cnt["E"] += 1
        return E_f(*x)

    def G_c(*x):
        cnt["G"] += 1
        return G_f(*x)

    def H_c(*x, **kw):
        cnt["H"] += 1
        return H_f(*x, **kw)

    N.E, N.G, N.hessian = E_c, G_c, H_c
    f = lt.continuation(r, N, ends[cfg["a"]]["u"], cc, kind, fixed, [p0] + p_targets, eig=False)
    follow = dict(method="saddle from the fold, followed in the field", pattern_for_fold=cpat, kind=kind)
    if f["fold"] is None:
        follow.update(success=False, failure="no fold of the first state on the way")
    else:
        fo = f["fold"]
        # the saddle half a degree (1e-4 in strength) before the fold, as in barrier_path.py
        d0 = 0.5 if kind == "phi" else 1e-4
        p_a = fo["phi_exists"] - d0 * np.sign(p_targets[-1] - p0)
        fa0 = lt.continuation(r, N, fo["u_last"], cc, kind, fixed, [fo["phi_exists"], p_a], eig=False)
        h_a = r.field(*((fixed, p_a) if kind == "phi" else (p_a, fixed)))
        res_s, rec = saddles.saddle_near_minimum(N, fa0["u_end"], (h_a, cc))
        follow.update(fold_at=float(fo["phi_exists"]), saddle_at=float(p_a), saddle_search=rec)
        if res_s is None:
            follow.update(success=False, failure="no saddle next to the state at its fold")
        else:
            rows, u_ts, p_end, reason, nG, nH = saddles.follow_saddle(r, N, res_s.x, cc, kind, fixed, [p_a, p0])
            done = abs(p_end - p0) < 1e-9
            res_t, idx_t, w_t, _ = saddles.refine(N, u_ts, args) if done else (None, None, None, None)
            follow.update(success=bool(done and res_t.converged and idx_t == 1), follow_stop=reason,
                          energy=None if not done else res_t.energy, index=idx_t,
                          saddle_rows=rows, follow_grads=nG, follow_hessians=nH)
            if done:
                best_x["follow"] = u_ts
    N.E, N.G, N.hessian = E_f, G_f, H_f
    follow.update(seconds=time.time() - t0, evals=cnt["E"] + cnt["G"], hessians=cnt["H"])
    out["follow"] = follow
    print(f"saddle from the fold: success {follow.get('success')}, E {follow.get('energy')}, "
          f"index {follow.get('index')}, evals {follow['evals']}, Hessians {follow['hessians']}, "
          f"{follow['seconds']:.0f} s, failure {follow.get('failure')}", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"methods_{a.case}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
