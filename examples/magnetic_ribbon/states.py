"""The stable states of the ribbon without a field.

    python examples/magnetic_ribbon/states.py          # writes results/states.npz and results/states.json
    python examples/magnetic_ribbon/states.py --search left 0.01 60    # the random search at one field

1. Centre peak C, along the authors' path: the box is compressed by 30 % in 60 increments
   (the free nodes remapped in x as ``fix deform ... remap x`` does) while the cylindrical
   indenter rises under the middle of the ribbon; Newton at every increment. Then the indenter
   is removed and the ribbon slides downhill to C. In this buckling stage the two nodes across
   the width move symmetrically (Poisson contraction free; no twist or sideways motion, which
   the one-element-wide model would otherwise allow; see SETUP.md).
2. From here on y is frozen at C, as in the authors' field stage.
3. Left peak L and right peak R: the field of the left (right) magnetisation pattern, pointing
   along -x (180 deg, the start of the authors' runs), is raised quasi-statically from 0 to
   b = 0.01 from C; where C disappears, the ribbon slides to the state it falls into. Then the
   field is lowered back to zero following that state.
4. A random search: C plus random smooth perturbations (several seeds and amplitudes), each
   relaxed at zero field, to look for further stable states. With --search, the same at one
   field (pattern, b, angle), each minimum compared with the states carried there
   (results/search_<pattern>_b<b>_phi<angle>.json).
Every state is checked: gradient below tolerance and no negative stiffness eigenvalue (exact
count by the inertia of the sparse Hessian).
"""
from __future__ import annotations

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
import landscape_tools as lt  # noqa: E402

GTOL = 1e-6


def centre_state(n_inc=60, log=print):
    r = rb.Ribbon(n_y=1, mode="sym")
    plan = r.plan()
    Np = solvers.RibbonNewton(r.energy_prep, plan)
    N = solvers.RibbonNewton(r.energy, plan)
    u = np.asarray(r.u_of(r.X))
    s_old = 1.0
    counts = dict(newton_steps=0, n_grad=0, n_hess=0)
    for k in range(1, n_inc + 1):
        f = k / n_inc
        s = 1.0 - (1.0 - rb.COMPRESSION) * f
        z_ind = rb.INDENT["z0"] + (rb.INDENT["z1"] - rb.INDENT["z0"]) * f
        u = np.where(r.x_mask, u * s / s_old, u)
        s_old = s
        res = Np.newton_minimize(u, (s, z_ind), gtol=GTOL, max_steps=300, max_step=0.3)
        if not res.converged:
            raise RuntimeError(f"compression increment {k} did not converge ({res.grad_max:.2e})")
        u = res.x
        counts["newton_steps"] += res.steps
        counts["n_grad"] += res.n_grad
        counts["n_hess"] += res.n_hess
    X_ind = r.full(u)
    args = (r.field(0.0, 0.0), r.coeff["flat"])
    pts, Es, info = lt.slide(N, u, args, ds=0.2, gtol=GTOL, max_steps=2000)
    res = N.newton_minimize(pts[-1], args, gtol=GTOL * 1e-2, max_steps=50, max_step=0.05)
    idx, w, _ = N.index(res.x, args, k=3)
    X = r.full(res.x)
    d = lt.state_of(r, res.x)
    log(f"C: {d['state']}, peak {d['peak_height_mm']:.3f} mm, side segments at {d['left']['incline_deg']:.2f} and "
        f"{d['right']['incline_deg']:.2f} deg, index {idx}, lowest eigenvalue {w[0]:.4g}, |g| {res.grad_max:.1e}")
    return dict(X=X, X_indented=X_ind, energy=res.energy, index=int(idx), lowest=[float(v) for v in w],
                grad_max=res.grad_max, describe=d, counts=counts, slide_steps=info["steps"])


def field_stage(X_C):
    """The ribbon of the field stage: y frozen at the centre state."""
    return rb.Ribbon(n_y=1, mode="xzsym", y_frozen=X_C[:, 1])


def ramp(r, N, u, pattern, phi, b_values, log=print, b_start=None):
    """Follow a state (a branch of minima, by continuation with a tangent predictor) while the field
    strength changes from ``b_start`` (default: one step before ``b_values[0]``) through ``b_values``
    at angle ``phi``. Where the branch ends (a fold), slide to the state it falls into and go on
    following that one. Returns the final solution, the events (fold strength, look before, state
    after) and per-strength rows."""
    c = r.coeff[pattern]
    b_values = [float(x) for x in b_values]
    if b_start is None:
        b_start = b_values[0] - (b_values[1] - b_values[0]) if len(b_values) > 1 else 0.0
    events, rows = [], []
    b_now = b_start
    while b_values:
        res = lt.continuation(r, N, u, c, "b", phi, [b_now] + b_values, gtol=GTOL, eig=False)
        rows += [dict(b=x["phi"], state=x["label"], energy=x["energy"], peak_x_mm=x["peak_x_mm"])
                 for x in res["rows"]]
        fo = res["fold"]
        if fo is None:
            u = res["u_end"]
            break
        events.append(dict(b=float(fo["phi_exists"]), b_gone=float(fo["phi_gone"]), from_state=fo["look_at_last"],
                           to_state=fo["falls_to"], energy_drop=fo["energy_drop"]))
        log(f"    {pattern} at {phi} deg: the {fo['look_at_last']} branch ends at b = {fo['phi_exists']:.5f}; "
            f"falls to {fo['falls_to']}")
        g = fo["phi_gone"]
        direction = np.sign(b_values[-1] - b_now) if len(b_values) > 1 else np.sign(b_values[0] - b_now)
        b_values = [x for x in b_values if (x - g) * direction > 1e-12]
        res2 = N.newton_minimize(fo["u_after"], (r.field(g, phi), c), gtol=GTOL, max_step=0.1)
        u, b_now = res2.x, g
    return u, events, rows


def side_states(r, X_C, log=print):
    N = solvers.RibbonNewton(r.energy, r.plan())
    uC = np.asarray(r.u_of(X_C))
    out = {}
    up = np.round(np.arange(0.0005, 0.01 + 1e-12, 0.0005), 6)
    for pattern in ("left", "right"):
        u, ev_up, rows_up = ramp(r, N, uC, pattern, 180.0, up, log)
        u, ev_down, rows_down = ramp(r, N, u, pattern, 180.0, up[::-1][1:].tolist() + [0.0], log)
        args = (r.field(0.0, 0.0), r.coeff[pattern])
        res = N.newton_minimize(u, args, gtol=GTOL * 1e-2, max_step=0.05)
        idx, w, _ = N.index(res.x, args, k=3)
        d = lt.state_of(r, res.x)
        log(f"  after the {pattern}-pattern field at 180 deg is raised to 0.01 and removed: {d['state']}, peak "
            f"{d['peak_height_mm']:.3f} mm at x = {d['peak_x_mm']:+.3f} mm, index {idx}, lowest {w[0]:.4g}")
        out[pattern] = dict(X=r.full(res.x), energy=res.energy, index=int(idx), lowest=[float(v) for v in w],
                            grad_max=res.grad_max, describe=d, events_up=ev_up, events_down=ev_down,
                            rows_up=rows_up, rows_down=rows_down)
    return out


def random_search(r, X_C, seeds=range(8), amplitudes=(1.0, 3.0, 6.0), log=print, args=None, keep=False):
    """C plus random smooth perturbations of the mid-plane (random Fourier modes along the ribbon,
    amplitude in code units, 0.1 mm), relaxed at zero field (or at ``args`` = (field, coefficients))."""
    N = solvers.RibbonNewton(r.energy, r.plan())
    if args is None:
        args = (r.field(0.0, 0.0), r.coeff["flat"])
    X = r.X
    s = (X[:, 0] - X[:, 0].min()) / np.ptp(X[:, 0])
    found = []
    for A in amplitudes:
        for seed in seeds:
            rng = np.random.default_rng(1000 * int(A) + seed)
            dz = sum(rng.normal() / (k + 1) * np.sin((k + 1) * np.pi * s) for k in range(6))
            dx = sum(rng.normal() / (k + 1) * np.sin((k + 1) * np.pi * s) for k in range(6))
            Y = X_C.copy()
            Y[:, 2] += A * dz
            Y[:, 0] += 0.5 * A * dx
            lift = (rb.WALL["z"] + 0.05) - Y[~r.fixed, 2].min()
            if lift > 0:
                Y[~r.fixed, 2] += lift
            res = N.newton_minimize(np.asarray(r.u_of(Y)), args, gtol=GTOL, max_steps=400, max_step=0.1)
            d = lt.state_of(r, res.x)
            idx = None
            if res.converged:
                idx, w, _ = N.index(res.x, args, k=1)
            found.append(dict(amplitude=A, seed=int(seed), converged=res.converged, state=d["state"],
                              energy=res.energy, index=None if idx is None else int(idx),
                              peak_x_mm=d["peak_x_mm"], peak_height_mm=d["peak_height_mm"]))
            if keep:
                found[-1]["x"] = res.x
            log(f"    random start A = {A}, seed {seed}: {d['state']} (E = {res.energy:.4f}, index {idx}, "
                f"converged {res.converged})")
    return found


def search_at_field(pattern, b, phi):
    """The random search at one field (the centre state plus random smooth perturbations, relaxed
    there); each minimum found is compared with the zero-field states carried there by raising the
    field at that angle (the branches the scans follow)."""
    t0 = time.time()
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    args = (r.field(b, phi), r.coeff[pattern])
    known = {}
    for name in ("C", "L", "R"):
        u, ev, _ = ramp(r, N, np.asarray(r.u_of(S[f"X_{name}"])), pattern, phi,
                        np.round(np.linspace(0, b, 11)[1:], 9), log=lambda *a: None)
        if not ev:
            known[name] = N.newton_minimize(u, args, gtol=GTOL, max_step=0.1).x
    print(f"{pattern}, b = {b}, phi = {phi}: zero-field states that survive the ramp: {sorted(known)}", flush=True)
    found = random_search(r, S["X_C"], args=args, keep=True)
    for f in found:
        x = f.pop("x")
        f["distance_to"] = {k: float(np.abs(x - v).max()) for k, v in known.items()}
    out = dict(pattern=pattern, b=b, phi=phi, survive_ramp=sorted(known), starts=found, seconds=time.time() - t0)
    (HERE / "results" / f"search_{pattern}_b{b:g}_phi{phi:g}.json").write_text(json.dumps(out, indent=1, default=float))
    for f in found:
        near = min(f["distance_to"].items(), key=lambda kv: kv[1]) if f["distance_to"] else ("-", np.nan)
        print(f"  A = {f['amplitude']}, seed {f['seed']}: {f['state']}, E = {f['energy']:.4f}, index {f['index']}, "
              f"nearest carried state {near[0]} at {near[1]:.2e}", flush=True)
    print(f"done in {out['seconds']:.0f} s")


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--search":
        search_at_field(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
        return
    t0 = time.time()
    c = centre_state()
    r = field_stage(c["X"])
    N = solvers.RibbonNewton(r.energy, r.plan())
    args0 = (r.field(0.0, 0.0), r.coeff["flat"])
    resC = N.newton_minimize(np.asarray(r.u_of(c["X"])), args0, gtol=GTOL * 1e-2, max_step=0.05)
    idxC, wC, _ = N.index(resC.x, args0, k=3)
    print(f"C with y frozen: index {idxC}, lowest {wC[0]:.4g}, |g| {resC.grad_max:.1e}")
    sides = side_states(r, c["X"])
    rs = random_search(r, c["X"])
    (HERE / "results").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "results" / "states.npz", X_C=c["X"], X_indented=c["X_indented"],
                        X_L=sides["left"]["X"], X_R=sides["right"]["X"], X_ref=r.X)
    summary = dict(C=dict(energy=resC.energy, index=int(idxC), lowest=[float(v) for v in wC], describe=c["describe"],
                          buckling_counts=c["counts"]),
                   L={k: v for k, v in sides["left"].items() if k != "X"},
                   R={k: v for k, v in sides["right"].items() if k != "X"},
                   random_search=rs, seconds=time.time() - t0)
    (HERE / "results" / "states.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
