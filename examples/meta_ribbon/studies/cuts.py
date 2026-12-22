"""The four cuts of the octagon with kinks and creases (Fig. 4B-E of the paper), by continuation from exact anchors.

    python studies/cuts.py phi60        # crease angle 60 deg, kink angle swept   (Fig. 4B)
    python studies/cuts.py phi120       #                120 deg                  (Fig. 4C)
    python studies/cuts.py psi60        # kink angle 60 deg, crease angle swept   (Fig. 4D)
    python studies/cuts.py psi120       #            120 deg                      (Fig. 4E)

Anchors: a strip with straight sides whose corners all turn the frame by the same rotation closes rigidly, with zero
energy, on tan^2(psi/2) + tan^2(phi/2) = tan^2(k pi / 8) (k = 1: one turn, k = 3: three turns; tests/test_meta_ribbon.py).
Each cut meets the k = 3 curve; from that exact state the branch is followed both ways by pseudo-arclength
continuation, with the index at every point and the folds located (a fold is where the stable shape ends: the paper's
jump). The cut phi = 120 deg also has a branch at small psi that does not reach the k = 3 curve: it is started from
the k = 1 anchor (psi = 0, phi = 45 deg), followed in phi at psi = 0 up to 120 deg, then in psi. The cut psi = 60 deg
has a branch at small phi started from the stable kinked ring at (60 deg, 0) when results/kink_branch_N8.json and its
stable states exist (--kink-states).

Writes results/cut_<name>.json and the states to $META_RIBBON_STATES.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ring import Ring, shell_fold_angle  # noqa: E402
from states import load_state, require  # noqa: E402
from paths import branch, branch_switching  # noqa: E402
from branches import summarise  # noqa: E402

CUTS = {"phi60": ("psi", 60.0), "phi120": ("psi", 120.0), "psi60": ("phi", 60.0), "psi120": ("phi", 120.0)}


def anchor(R, control, fixed, turns=3):
    """Zero-energy rigid polygon on the cut: returns (angle swept, x, gap)."""
    f = np.deg2rad(fixed)
    t2 = np.tan(turns * np.pi / R.N) ** 2 - np.tan(f / 2) ** 2
    other = 2 * np.arctan(np.sqrt(t2))
    psi, phi = (other, f) if control == "psi" else (f, other)
    X_lay, gap = R.folded_layout(psi, float(shell_fold_angle(psi, phi)))
    X = np.zeros((R.grid.n_nodes, 3))
    X[R.grid.glue] = X_lay
    return float(other), R.x_of(R.gauge(X)), gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cut", help="phi<deg> (crease angle fixed, kink angle swept) or psi<deg>; e.g. phi60, psi120")
    ap.add_argument("--kink-states", default=None, help="npz (x, lam) of stable kinked rings at phi = 0")
    ap.add_argument("--starts", default="", help="comma-separated subset of the starts (anchor_down, anchor_up, "
                    "one_turn_down, one_turn_up, small_psi_up, small_phi_up); default all")
    ap.add_argument("--max-points", type=int, default=500)
    ap.add_argument("--max-switches", type=int, default=3)
    ap.add_argument("--sweep-from", default=None, help="name of a stored start (e.g. small_psi_up): relax in steps of "
                    "--step deg from the last point of its first segment up to --top deg, as the paper's protocol, and "
                    "write results/cut_<name>_sweep.json (for a branch whose continuation stopped)")
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--top", type=float, default=60.0)
    a = ap.parse_args()
    require(*([f"cut_{a.cut}_{a.sweep_from}_0.npz"] if a.sweep_from else []),
            *([a.kink_states] if a.kink_states else []))
    if a.cut.startswith("phi"):
        control, fixed = "psi", float(a.cut[3:])
    elif a.cut.startswith("psi"):
        control, fixed = "phi", float(a.cut[3:])
    else:
        raise SystemExit("cut must be phi<deg> or psi<deg>")
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring("both", 8, start="band")
    f = np.deg2rad(fixed)
    if a.sweep_from:
        from paths import sweep
        z = load_state(f"cut_{a.cut}_{a.sweep_from}_0.npz")
        lam0 = float(z["lam"][-1])
        grid = np.deg2rad(np.arange(np.ceil(np.rad2deg(lam0)), a.top + 1e-9, a.step))
        psis, phis = (grid, np.full_like(grid, f)) if control == "psi" else (np.full_like(grid, f), grid)
        log(f"sweep from the last point of {a.sweep_from} ({control} = {np.rad2deg(lam0):.3f} deg) to {a.top} deg in "
            f"steps of {a.step} deg")
        recs, _ = sweep(R, z["x"][-1], psis, phis, seed=0, amp=1e-6, log=log, gtol=1e-5, max_steps=60)
        (HERE / "results" / f"cut_{a.cut}_sweep.json").write_text(json.dumps(dict(
            cut=a.cut, control=control, fixed_deg=fixed, start=a.sweep_from, lam0=lam0, step_deg=a.step,
            records=recs, seconds=time.time() - t0), indent=1, default=float))
        log("done")
        return
    lam_hi = np.deg2rad(157.0 if control == "psi" else 160.0)
    out = dict(cut=a.cut, control=control, fixed_deg=fixed, branches={})
    lam_a, x_a, gap = anchor(R, control, fixed)
    psi, phi = (lam_a, f) if control == "psi" else (f, lam_a)
    E_a = R.shell_E(x_a, psi, phi)
    log(f"anchor (three turns) at {control} = {np.rad2deg(lam_a):.3f} deg: closure gap {gap:.1e}, E {E_a:.2e}, "
        f"index {R.index(x_a, psi, phi)}")
    out["anchor"] = dict(lam=lam_a, E=E_a, gap=gap)
    starts = [("anchor_down", x_a, lam_a, -1.0), ("anchor_up", x_a, lam_a, 1.0)]
    if control == "psi" and fixed < 45.0:
        # the one-turn curve crosses this cut too: a second anchor at small psi
        lam1, x1, gap1 = anchor(R, control, fixed, turns=1)
        log(f"one-turn anchor at psi = {np.rad2deg(lam1):.3f} deg: gap {gap1:.1e}")
        starts += [("one_turn_down", x1, lam1, -1.0), ("one_turn_up", x1, lam1, 1.0)]
    if control == "psi" and fixed > 45.0:
        # psi = 0: from the one-turn anchor (phi = 45 deg) up in phi to the fixed crease angle
        lam1, x1, gap1 = anchor(R, "phi", 0.0, turns=1)
        log(f"one-turn anchor at psi = 0, phi = {np.rad2deg(lam1):.3f} deg: gap {gap1:.1e}, E "
            f"{R.shell_E(x1, 0.0, lam1):.2e}")
        b0 = branch(R, x1, lam1, 0.0, control="phi", direction=1.0, lam_max=f + np.deg2rad(0.5), ds=0.01,
                    ds_max=0.04, max_points=400, gtol=1e-6)
        out["branches"]["psi0_phi_up"] = summarise(R, b0, "phi", 0.0)
        log(f"  psi = 0, phi up: {len(b0.lam)} points to {np.rad2deg(b0.lam[-1]):.2f} deg, indices "
            f"{sorted(set(b0.index.tolist()))}, folds {[round(float(np.rad2deg(q['lam'])), 2) for q in b0.folds]}")
        k = int(np.argmin(np.abs(b0.lam - f)))
        from reconfig.jax.newton import newton_stationary
        import jax.numpy as jnp
        r = newton_stationary(R.energy, jnp.asarray(b0.x[k]), R.plan, args=(jnp.float64(0.0), jnp.float64(f)),
                              gtol=1e-6, max_steps=30)
        starts.append(("small_psi_up", np.asarray(r.x), 0.0, 1.0))
    if control == "phi" and a.kink_states:
        ks = load_state(a.kink_states)
        i = int(np.argmin(np.abs(ks["lam"] - f)))
        starts.append(("small_phi_up", ks["x"][i], 0.0, 1.0))
    wanted = set(a.starts.split(",")) if a.starts else None
    for nm, x0, lam0, d in starts:
        if wanted is not None and nm not in wanted:
            continue
        segs, sw = branch_switching(R, x0, lam0, f, control=control, direction=d, lam_min=np.deg2rad(-0.5),
                                    lam_max=lam_hi, ds=0.01, ds_max=0.04, max_points=a.max_points, gtol=1e-6,
                                    log=log, max_switches=a.max_switches)
        out["branches"][nm] = dict(segments=[summarise(R, b, control, f) for b in segs], switches=sw)
        for j, b in enumerate(segs):
            idx = b.index
            log(f"  {nm} segment {j}: {len(b.lam)} points, {np.rad2deg(b.lam[0]):.2f} -> {np.rad2deg(b.lam[-1]):.2f} "
                f"deg, index changes at " + ", ".join(f"{np.rad2deg(b.lam[i]):.2f} ({idx[i - 1]}->{idx[i]})"
                                                    for i in range(1, len(idx)) if idx[i] != idx[i - 1])
                + f"; folds {[round(float(np.rad2deg(q['lam'])), 2) for q in b.folds]}; {b.message}")
            np.savez_compressed(STATES / f"cut_{a.cut}_{nm}_{j}.npz", x=b.x, lam=b.lam)
        (HERE / "results" / f"cut_{a.cut}.json").write_text(json.dumps(out, indent=1))
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"cut_{a.cut}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
