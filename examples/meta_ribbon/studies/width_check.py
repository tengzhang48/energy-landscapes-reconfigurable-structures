"""One refinement of the creased ring's key numbers: the strip at half the width (Part 2.1).

    python studies/width_check.py 8 --W 200

1. The open (unfolded) family: continuation from the flat annulus (phi = 0, zero energy) upwards, with the index at
   every point, to where the eight-fold symmetric ring loses stability (a pair of eigenvalues crosses zero); there
   branch switching (paths.switch_at_pitchfork, with the sum and difference of the pair) onto the stable saddle,
   followed upwards until its first fold: the angle where the open ring ends.
2. From just past the fold, the branch returning towards smaller angles (the transition states) down to 79.5 deg.
3. At exactly 80 deg: the open ring, the transition state and the folded star (from results/folded_N<N>_W<W>.json
   and its states) refined by Newton steps, their indices, and the two barriers.

The lower end of the interval of two stable shapes at this width comes from studies/bisect_index.py on the stored
folded branch. Writes results/width_check_N<N>_W<W>.json and the states to $META_RIBBON_STATES.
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

from ring import Ring  # noqa: E402
from states import load_state, require  # noqa: E402
from paths import branch, switch_at_pitchfork  # noqa: E402
from branches import summarise  # noqa: E402
from switching import refine_free  # noqa: E402
from reconfig.jax.newton import newton_minimize  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--W", type=float, default=200.0)
    ap.add_argument("--at", type=float, default=80.0, help="angle of the barriers (deg)")
    ap.add_argument("--symmetric-top", type=float, default=16.0, help="follow the symmetric ring up to this angle")
    ap.add_argument("--step-off", type=float, default=1.5, help="relax the saddle this far above the pitchfork (deg)")
    a = ap.parse_args()
    require(f"folded_N{a.N}_W{a.W:g}_down.npz")           # read at the end, checked now
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring("creases", a.N, W=a.W, start="flat")
    gtol = 1e-6 * (a.W / 100.0) ** 3            # the gradient's round-off floor grows with the stiffness ratio
    x0 = R.x_of(R.X_flat)
    log(f"N = {a.N}, w = l/{a.W:g}: {R.n_free} unknowns; flat annulus E {R.shell_E(x0, 0.0, 0.0):.1e}")
    b0 = branch(R, x0, 0.0, 0.0, control="phi", direction=1.0, lam_max=np.deg2rad(a.symmetric_top), ds=0.01,
                ds_max=0.04, max_points=200, gtol=gtol)
    i0 = b0.index
    ks = [k for k in range(1, len(i0)) if i0[k - 1] == 0 and i0[k] > 0]
    log(f"  symmetric ring: {len(b0.lam)} points to {np.rad2deg(b0.lam[-1]):.3f} deg, index changes at "
        + ", ".join(f"{np.rad2deg(b0.lam[i]):.3f} ({i0[i - 1]}->{i0[i]})" for i in range(1, len(i0)) if i0[i] != i0[i - 1]))
    if not ks:
        raise SystemExit("the symmetric ring stays stable: raise --symmetric-top")
    cands, bracket, lowest = switch_at_pitchfork(R, b0, ks[0], 0.0, control="phi", log=log, combos=True, gtol=gtol)
    stable = [c for c in cands if c[2] == 0]
    if not stable:
        raise SystemExit("no stable candidate at the pitchfork")
    c = min(stable, key=lambda c: c[3])
    # the candidate lies next to the pitchfork, where the continuation turns back and forth; the stable saddle is
    # first relaxed a little further up (trust-region Newton from the candidate), and followed from there
    phi1 = c[1] + np.deg2rad(a.step_off)
    r1 = newton_minimize(R.energy, jnp.asarray(c[0]), R.plan, args=(jnp.float64(0.0), jnp.float64(phi1)), gtol=gtol,
                         radius=1e-3, max_steps=100)
    i1 = int(R.index(np.asarray(r1.x), 0.0, phi1))
    log(f"  stable saddle relaxed at {np.rad2deg(phi1):.3f} deg: E {R.shell_E(r1.x, 0.0, phi1):.5f}, index {i1}, "
        f"converged {r1.converged} ({r1.steps} steps)")
    b1 = branch(R, np.asarray(r1.x), float(phi1), 0.0, control="phi", direction=1.0, lam_max=np.deg2rad(125.0),
                ds=0.005, ds_max=0.04, max_points=500, gtol=gtol, stop_after_folds=1)
    idx = b1.index
    log(f"  open family: {len(b1.lam)} points to {np.rad2deg(b1.lam[-1]):.3f} deg, indices {sorted(set(idx.tolist()))}, "
        f"index changes at " + ", ".join(f"{np.rad2deg(b1.lam[i]):.3f} ({idx[i - 1]}->{idx[i]})"
                                         for i in range(1, len(idx)) if idx[i] != idx[i - 1])
        + f"; folds {[round(float(np.rad2deg(q['lam'])), 4) for q in b1.folds]}; {b1.message}; {b1.evaluations} "
        f"evaluations, {b1.wall:.0f} s")
    np.savez_compressed(STATES / f"width_check_N{a.N}_W{a.W:g}_open.npz", x=b1.x, lam=b1.lam)
    out = dict(N=a.N, W=a.W, n_w=R.n_w, M=R.M, unknowns=int(R.n_free), symmetric=summarise(R, b0, "phi", 0.0),
               pitchfork_bracket_deg=[float(np.rad2deg(v)) for v in bracket], lowest_at_pitchfork=lowest,
               open=summarise(R, b1, "phi", 0.0))
    real = [q for q in b1.folds if np.rad2deg(q["lam"]) > 30.0]
    if real:
        out["fold_deg"] = float(np.rad2deg(real[0]["lam"]))
    else:
        raise SystemExit(f"no fold of the open ring above 30 deg (folds {[np.rad2deg(q['lam']) for q in b1.folds]})")
    (HERE / "results" / f"width_check_N{a.N}_W{a.W:g}.json").write_text(json.dumps(out, indent=1))
    b2 = branch(R, b1.x[-1], float(b1.lam[-1]), 0.0, control="phi", direction=-1.0,
                lam_min=np.deg2rad(a.at - 0.5), ds=0.005, ds_max=0.04, max_points=300, gtol=gtol)
    log(f"  returning branch: {len(b2.lam)} points, {np.rad2deg(b2.lam[0]):.3f} -> {np.rad2deg(b2.lam[-1]):.3f} deg, "
        f"indices {sorted(set(b2.index.tolist()))}; {b2.message}; {b2.evaluations} evaluations, {b2.wall:.0f} s")
    np.savez_compressed(STATES / f"width_check_N{a.N}_W{a.W:g}_ts.npz", x=b2.x, lam=b2.lam)
    out["returning"] = summarise(R, b2, "phi", 0.0)
    # the three states at exactly the given angle
    phi = np.deg2rad(a.at)
    k1 = int(np.argmin(np.abs(b1.lam - phi)))
    k2 = int(np.argmin(np.abs(b2.lam - phi)))
    fo = load_state(f"folded_N{a.N}_W{a.W:g}_down.npz")
    k3 = int(np.argmin(np.abs(fo["lam"] - phi)))
    states = {}
    for nm, x in (("open", b1.x[k1]), ("transition state", b2.x[k2]), ("folded", fo["x"][k3])):
        st = refine_free(R, np.asarray(R.full(x)), 0.0, phi, gtol=gtol)
        states[nm] = dict(E=st["E"], index=st["index"], converged=st["converged"], grad_max=st["grad_max"])
        log(f"  {nm} at {a.at:g} deg: E {st['E']:.4f}, index {st['index']} (converged {st['converged']}, |g| "
            f"{st['grad_max']:.1e})")
    out["at_deg"] = a.at
    out["states"] = states
    out["barriers"] = {"open to folded": states["transition state"]["E"] - states["open"]["E"],
                       "folded to open": states["transition state"]["E"] - states["folded"]["E"]}
    log(f"  barriers at {a.at:g} deg: open -> folded {out['barriers']['open to folded']:.3f}, folded -> open "
        f"{out['barriers']['folded to open']:.3f}")
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"width_check_N{a.N}_W{a.W:g}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
