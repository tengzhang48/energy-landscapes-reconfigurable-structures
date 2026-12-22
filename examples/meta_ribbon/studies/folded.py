"""The folded (three-turn) branch of the creased ring, from its exact zero-energy shape (Parts 1.1 and 2.1).

    python studies/folded.py 8

Rigid arcs of 2 pi/N with creases phi close in three turns when cos(phi/2) = cos(3 pi/N)/cos(pi/N)
(tests/test_meta_ribbon.py): the annulus folded crease by crease at that angle is a closed shape of zero energy.
From it the folded branch is followed by pseudo-arclength continuation up to 165 deg and down until it loses
stability, with the index at every point and the folds located.

Writes results/folded_N<N>.json and the states to $META_RIBBON_STATES.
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
from paths import branch  # noqa: E402
from branches import summarise  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--W", type=float, default=100.0)
    a = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring("creases", a.N, W=a.W)
    tag = f"folded_N{a.N}" + ("" if a.W == 100 else f"_W{a.W:g}")
    phi_star = 2 * np.arccos(np.cos(3 * np.pi / a.N) / np.cos(np.pi / a.N))
    X_lay, gap = R.folded_layout(0.0, phi_star)
    X = np.zeros((R.grid.n_nodes, 3))
    X[R.grid.glue] = X_lay
    x = R.x_of(R.gauge(X))
    E0, idx0 = R.shell_E(x, 0.0, phi_star), R.index(x, 0.0, phi_star)
    log(f"N = {a.N}: folded anchor at phi* = {np.rad2deg(phi_star):.4f} deg (6 pi/N = {1080 / a.N:.2f}): gap {gap:.1e}, "
        f"E {E0:.2e}, index {idx0}")
    out = dict(N=a.N, W=a.W, phi_star=float(phi_star), anchor=dict(E=E0, index=int(idx0), gap=gap))
    for d, nm in ((-1.0, "down"), (1.0, "up")):
        b = branch(R, x, phi_star, 0.0, control="phi", direction=d, lam_min=np.deg2rad(-0.5),
                   lam_max=np.deg2rad(165.0), ds=0.01, ds_max=0.04, max_points=600, gtol=1e-6 * (a.W / 100.0) ** 3)
        out[nm] = summarise(R, b, "phi", 0.0)
        idx = b.index
        log(f"  {nm}: {len(b.lam)} points to {np.rad2deg(b.lam[-1]):.2f} deg, index changes at " + ", ".join(
            f"{np.rad2deg(b.lam[i]):.3f} ({idx[i - 1]}->{idx[i]})" for i in range(1, len(idx)) if idx[i] != idx[i - 1])
            + f"; folds {[round(float(np.rad2deg(q['lam'])), 3) for q in b.folds]}; {b.message}; {b.evaluations} "
            f"evaluations, {b.wall:.0f} s")
        np.savez_compressed(STATES / f"{tag}_{nm}.npz", x=b.x, lam=b.lam)
        (HERE / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
