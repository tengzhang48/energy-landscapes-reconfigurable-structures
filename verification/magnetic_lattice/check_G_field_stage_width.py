"""Check G: the one-element-wide field stage against the authors' field-stage freedom.

    python verification/magnetic_lattice/check_G_field_stage_width.py

In the field stage of the authors' input y is frozen (``fix setforce NULL 0.0 NULL``) while x and z
stay free at every node of their 27-element-wide ribbon. The example assumes in addition that x
and z are the same across the width (one element across). This check takes the zero-field
states C and L of examples/magnetic_ribbon/results/states.npz, copies them onto the 27-element
ribbon (y frozen at the centre state's values, scaled across the width; x and z free at every
node: 88,480 unknowns), relaxes them with Newton on the exact sparse Hessian and reports:
the energy of the copied states (equal to the reduced model's, as the reduction is exact for
width-uniform x and z), the energy released by the relaxation, the largest node move, the
number of negative Hessian eigenvalues and the four lowest eigenvalues (a width-uniform mode
of the reduced model appears divided by 28, the number of nodes across the width, because the
eigenvector is normalised over 28 times as many nodes). Only the zero-field minima are tested:
saddles and folds under field are not. Writes results/check_G_field_stage_width.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))

import reconfig.jax  # noqa: E402,F401
import jax.numpy as jnp  # noqa: E402

import ribbon as rb  # noqa: E402
import solvers  # noqa: E402


def main():
    t0 = time.time()
    S = np.load(ROOT / "examples" / "magnetic_ribbon" / "results" / "states.npz")
    r1 = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    X1 = r1.X
    key = {(round(X1[a, 0], 6), round(X1[a, 2], 6)): a for a in range(len(X1)) if X1[a, 1] > 0}
    ref = rb.Ribbon(n_y=27, mode="xz", gravity=False, wall=False)          # the 27-element mesh
    X27 = ref.X
    src = np.array([key[(round(x, 6), round(z, 6))] for x, _, z in X27])
    yfrac = X27[:, 1] / rb.HALF_WIDTH

    def to27(X):
        out = np.empty((len(X27), 3))
        out[:, 0], out[:, 2] = X[src, 0], X[src, 2]
        out[:, 1] = X[src, 1] * yfrac
        return out

    r = rb.Ribbon(n_y=27, mode="xz", y_frozen=to27(S["X_C"])[:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    N1 = solvers.RibbonNewton(r1.energy, r1.plan())
    a1 = (r1.field(0.0, 0.0), r1.coeff["flat"])
    a27 = (r.field(0.0, 0.0), r.coeff["flat"])
    print(f"27-element ribbon, y frozen: {r.n} unknowns, {r.plan().n_colors} colours", flush=True)
    out = dict(unknowns=int(r.n), states={})
    for name in ("C", "L"):
        u1 = np.asarray(r1.u_of(S[f"X_{name}"]))
        E1 = float(N1.E(jnp.asarray(u1), *a1))
        _, w1, _ = N1.index(u1, a1, k=4)
        X = to27(np.asarray(r1.full(u1)))
        u = np.asarray(r.u_of(X))
        E0 = float(N.E(jnp.asarray(u), *a27))
        res = N.newton_minimize(u, a27, gtol=1e-6, max_step=0.05, max_steps=60)
        idx, w, _ = N.index(res.x, a27, k=4)
        move = 0.1 * float(np.abs(np.asarray(r.full(res.x)) - X).max())
        out["states"][name] = dict(E_reduced=E1, E_copied=E0, E_relaxed=res.energy, released=E0 - res.energy,
                                   converged=bool(res.converged), grad_max=res.grad_max, message=res.message,
                                   index=int(idx), lowest_full_width=[float(x) for x in w],
                                   lowest_reduced_over_28=[float(x) / 28.0 for x in w1], max_move_mm=move)
        print(f"{name}: reduced {E1:.4f}, copied {E0:.4f} (difference {E0 - E1:.1e}); relaxed {res.energy:.4f} "
              f"(released {E0 - res.energy:.3f}, |g| {res.grad_max:.1e}, {res.message or 'converged'}), index {idx}, "
              f"largest node move {move:.4f} mm; lowest eigenvalues {np.round(w, 5)} against reduced / 28 "
              f"{np.round(np.asarray(w1) / 28.0, 5)}", flush=True)
    st = out["states"]
    out["dE_LC_reduced"] = st["L"]["E_reduced"] - st["C"]["E_reduced"]
    out["dE_LC_full_width"] = st["L"]["E_relaxed"] - st["C"]["E_relaxed"]
    checks = [
        ("copied states have the reduced energies (reduction exact for width-uniform x, z)",
         all(abs(s["E_copied"] - s["E_reduced"]) < 1e-6 * abs(s["E_reduced"]) for s in st.values())),
        ("C and L stay minima with x and z free at every node (no negative eigenvalue)",
         all(s["index"] == 0 and s["converged"] for s in st.values())),
    ]
    out["checks"] = [dict(name=n, passed=bool(ok)) for n, ok in checks]
    out["seconds"] = time.time() - t0
    (Path(__file__).resolve().parent / "results" / "check_G_field_stage_width.json").write_text(
        json.dumps(out, indent=1, default=float))
    print(f"E(L) - E(C): reduced {out['dE_LC_reduced']:.3f}, full width {out['dE_LC_full_width']:.3f} code units")
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"{out['seconds']:.0f} s")


if __name__ == "__main__":
    main()
