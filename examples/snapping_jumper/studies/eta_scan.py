"""Where snapping begins: for theta = 60 deg and the roller support (the inner-cap support of Fig. 3 of the paper),
the released energy against eta = R/t, and the eta at which the limit point in volume appears, by bisection on the
existence of a volume fold, for 4, 6 and 8 elements through the thickness. Figure eta_scan.png.

Run from the example folder: PYTHONPATH=../../src python studies/eta_scan.py   (about 5 min on a loaded machine).
Writes results/eta_scan.json and eta_scan.png.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from caps import build_cap, cap_path, snap_summary  # noqa: E402

THETA = 60.0


def one(eta, nt):
    t = time.time()
    m, s = build_cap(eta, THETA, "roller", ring=True, nt=nt)
    path = cap_path(s, eta, v_stop=1.2, max_steps=4000)
    sgn = np.sign(path.dVds)
    out = dict(eta=eta, nt=nt, folds_in_V=int(np.sum(sgn[1:] != sgn[:-1])))
    try:
        r, _ = snap_summary(s, m, path)
        out.update(snaps=True, dE=r["dE_drop"], dy_outer=r["dy"]["pole_outer"], V_L=r["L"]["V"], V_M=r["M"]["V"])
    except ValueError:
        out.update(snaps=False)
    out["seconds"] = time.time() - t
    return out


def bisect(nt, lo=6.5, hi=7.5, tol=0.01):
    runs = []
    a, b = one(lo, nt), one(hi, nt)
    runs += [a, b]
    if a["snaps"] or not b["snaps"]:
        raise RuntimeError(f"the bracket [{lo}, {hi}] does not contain the start of snapping at nt = {nt}")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        o = one(mid, nt)
        runs.append(o)
        lo, hi = (lo, mid) if o["snaps"] else (mid, hi)
    return (lo, hi), runs


def main():
    t0 = time.time()
    scan = [one(eta, 4) for eta in (5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0)]
    for o in scan:
        print(json.dumps(o), flush=True)
    brackets, extra = {}, []
    for nt in (4, 6, 8):
        br, runs = bisect(nt)
        brackets[nt] = br
        extra += runs
        print(f"nt {nt}: limit point in volume appears for eta in [{br[0]:.4f}, {br[1]:.4f}]", flush=True)
    out = dict(theta=THETA, support="u_z = 0 at the outer base corner, ring", scan=scan, brackets=brackets,
               bisection_runs=extra, seconds=time.time() - t0)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "eta_scan.json").write_text(json.dumps(out, indent=1))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(out["scan"], key=lambda r: r["eta"])
    eta = np.array([r["eta"] for r in rows])
    dE = np.array([r["dE"] if r["snaps"] else 0.0 for r in rows])
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.axvspan(6.3, 7.1, color="#d8d7d2", alpha=0.6, lw=0)
    ax.text(6.7, 0.62, "end of the\nno-snap region\nread from\nFig. 3A", ha="center", va="center", fontsize=7,
            color="#52514e")
    ax.plot(eta, dE * 1e3, "o-", color="#2a78d6", lw=2, ms=4, label="Delta E, 4 elements through the thickness")
    styles = {"4": "-", "6": "--", "8": ":"}
    for nt, (lo, hi) in out["brackets"].items():
        ax.axvline(0.5 * (lo + hi), color="#eb6834", lw=1, ls=styles[str(nt)])
    ax.plot([], [], color="#eb6834", lw=1, label="limit point appears (4, 6, 8 elements)")
    ax.set_ylim(-0.05, 1.45)
    ax.set_xlabel("normalised radius  eta = R / t   (theta = 60 deg, roller support)")
    ax.set_ylabel("released energy  Delta E / (1e-3 mu R^3)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.grid(True, color="#e6e5e1", lw=0.6)
    fig.tight_layout()
    fig.savefig(HERE / "eta_scan.png", dpi=130)


if __name__ == "__main__":
    main()
