"""Locate where a stored branch loses stability, by bisection on the index (Newton steps at fixed angle).

    python studies/bisect_index.py creases 8 folded_N8_down.npz                # the folded branch, 8 creases
    python studies/bisect_index.py creases 8 folded_N8_W200_down.npz --W 200   # the same at width l/200

The branch file (in $META_RIBBON_STATES) holds states x and angles lam (radians) of one branch in order; the first
neighbouring pair whose index goes from 0 to more than 0 is bisected 14 times (the bracket shrinks by 2^14).
Writes results/bisect_<file stem>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax.numpy as jnp  # noqa: E402

from reconfig.jax.hessian import count_below, sparse_lowest_eigenvalues  # noqa: E402
from reconfig.jax.newton import newton_stationary  # noqa: E402

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["creases", "kinks", "both"])
    ap.add_argument("N", type=int)
    ap.add_argument("branch")
    ap.add_argument("--other", type=float, default=0.0, help="the fixed angle (deg)")
    ap.add_argument("--control", choices=["phi", "psi"], default="phi")
    ap.add_argument("--W", type=float, default=100.0, help="l / w")
    ap.add_argument("--skip-above", type=float, default=None, help="start the scan at the first stored point below "
                    "this angle (deg)")
    a = ap.parse_args()
    R = Ring(a.kind, a.N, W=a.W, start="flat" if a.kind == "creases" else "band")
    gtol = 1e-6 * (a.W / 100.0) ** 3            # the gradient's round-off floor grows with the strip's stiffness ratio
    z = load_state(a.branch)
    X, lam = z["x"], z["lam"]
    other = np.deg2rad(a.other)

    def angles(l):
        return (other, l) if a.control == "phi" else (l, other)

    def idx_at(x, l):
        r = newton_stationary(R.energy, jnp.asarray(x), R.plan, args=tuple(jnp.float64(v) for v in angles(l)),
                              gtol=gtol, max_steps=30)
        if not r.converged:
            return np.asarray(r.x), None
        return np.asarray(r.x), int(count_below(R.hessian(r.x, *angles(l)), 0.0))

    idx = []
    k0 = 0
    if a.skip_above is not None:
        k0 = max(0, int(np.argmax(np.rad2deg(lam) < a.skip_above)) - 1)
    for k in range(len(lam)):
        if k < k0:
            idx.append(0)
            continue
        x, i = idx_at(X[k], lam[k])
        idx.append(i)
        if k > 0 and idx[k - 1] == 0 and i is not None and i > 0:
            break
    else:
        raise SystemExit("no loss of stability along the stored branch")
    lo, hi, xlo, xhi = lam[k - 1], lam[k], X[k - 1], X[k]
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        xm, im = idx_at(0.5 * (xlo + xhi), mid)
        if im is None:
            break
        if im == 0:
            lo, xlo = mid, xm
        else:
            hi, xhi = mid, xm
    w, _, i_hi = sparse_lowest_eigenvalues(R.hessian(xhi, *angles(hi)), k=3)
    out = dict(branch=a.branch, bracket_deg=[float(np.rad2deg(lo)), float(np.rad2deg(hi))],
               E=R.shell_E(xlo, *angles(lo)), index_above=int(i_hi), lowest_above=w.tolist())
    print(json.dumps(out), flush=True)
    (HERE / "results" / f"bisect_{Path(a.branch).stem}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
