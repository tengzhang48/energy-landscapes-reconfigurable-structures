"""Figures of the magnetic ribbon example, from the results files.

    python examples/magnetic_ribbon/figures.py

states.png    the three stable states without a field (side view)
windows.png   where each state exists as the field rotates, per magnetisation pattern and strength:
              bars where the branch through that zero-field state exists, folds (ticks, labelled with the
              state the ribbon falls into), and the authors' switching angles (triangles, b = 0.01)
barriers.png  barriers of the switches on the protocol path against the distance from the fold
dynamics.png  total kinetic energy against the field angle in the damped dynamics, with the authors' logs
              and the quasi-static folds
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COLOR = {"C": "#2a78d6", "L": "#eb6834", "R": "#1baf7a"}     # categorical slots 1-3 (validated all-pairs)
NAMES = {"C": "centre peak", "L": "left peak", "R": "right peak"}
UJ = 1e-4                                                     # code energy unit in uJ


def style(ax):
    ax.grid(alpha=0.6, lw=0.5, color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_states():
    import ribbon as rb
    S = np.load(HERE / "results" / "states.npz")
    st = json.loads((HERE / "results" / "states.json").read_text())
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    E0 = st["C"]["energy"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.6), sharey=True)
    sel = np.isclose(r.X[:, 1], r.X[:, 1].min())
    for ax, name in zip(axs, ("L", "C", "R")):
        X = S[f"X_{name}"]
        ax.axhline(0.0, color=MUTED, lw=0.8)
        for xp in (-1, 1):
            x0 = 0.1 * xp * 26.285
            ax.add_patch(plt.Rectangle((x0 if xp > 0 else x0 - 0.92 * 0.7, 0.01), 0.92 * 0.7, 0.18, color=MUTED, lw=0))
        ax.scatter(0.1 * X[sel, 0], 0.1 * (X[sel, 2] - rb.WALL["z"]), s=0.3, color=COLOR[name], lw=0)
        e = (st[name]["energy"] - E0) * UJ
        lam = st[name]["lowest"][0]
        ax.set_title(f"{NAMES[name]}: E - E(C) = {e:.3f} uJ, lowest stiffness {lam:.3g}", fontsize=8.5, color=INK)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)", fontsize=8, color=MUTED)
        style(ax)
    axs[0].set_ylabel("height above the substrate (mm)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "states.png", dpi=150)
    plt.close(fig)


def main():
    fig_states()
    for f in ("fig_windows", "fig_barriers", "fig_dynamics"):
        if f in globals():
            globals()[f]()



# the authors' switching angles (kinetic-energy peaks in their logs, b = 0.01), mapped onto the
# pattern whose landscape they cross: the right-magnetised run is the mirror image of the left
# pattern at the opposite angle (E_R(MX, phi) = E_L(X, -phi)), and its states swap (L <-> R)
AUTHORS = {"left": [("L", 5.4, "R"), ("R", -89.0, "L"), ("L", -36.0, "R"), ("R", 135.0, "L")],
           "center": [("R", 73.0, "C"), ("C", 312.5, "L")],
           "flat": []}


def windows_of(st):
    """(start, end) of the existence interval in degrees, going counterclockwise, and the folds."""
    if st.get("start_phi") is None:
        return None
    f_ccw, f_cw = st["ccw"]["fold"], st["cw"]["fold"]
    hi = f_ccw["phi_exists"] if f_ccw else None
    lo = f_cw["phi_exists"] if f_cw else None
    return lo, hi, f_cw, f_ccw, st["start_phi"]


def fig_windows():
    scans = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "results").glob("scan_*.json"))}
    if not scans:
        return
    patterns = [p for p in ("left", "center", "flat") if any(k.startswith(f"scan_{p}_") for k in scans)]
    bs = sorted({s["b"] for s in scans.values()})
    fig, axs = plt.subplots(len(patterns), len(bs), figsize=(5.2 * len(bs), 1.9 * len(patterns)), squeeze=False)
    lanes = {"L": 2, "C": 1, "R": 0}
    for i, p in enumerate(patterns):
        for j, b in enumerate(bs):
            ax = axs[i, j]
            s = scans.get(f"scan_{p}_b{b:g}")
            ax.set_xlim(0, 360)
            ax.set_ylim(-0.6, 2.6)
            ax.set_yticks([0, 1, 2], ["R", "C", "L"])
            ax.set_xticks(range(0, 361, 45))
            style(ax)
            ax.set_title(f"{p}-magnetised, b = {b:g}", fontsize=8.5, color=INK)
            if s is None:
                continue
            for name, st in s["states"].items():
                w = windows_of(st)
                y = lanes[name]
                if w is None:
                    ax.text(180, y, "not stable at this field", ha="center", va="center", fontsize=7, color=MUTED)
                    continue
                lo, hi, f_cw, f_ccw, p0 = w
                lo_u = lo if lo is not None else p0 - 360.0          # unwrapped angles of the two ends
                hi_u = hi if hi is not None else p0 + 360.0
                if hi_u - lo_u >= 360.0:
                    segs = [(0, 360)]
                    if lo is not None and hi is not None:
                        ax.annotate(f"winds {hi_u - lo_u:.0f} deg", (180, y - 0.42), fontsize=6.5, color=MUTED,
                                    ha="center", va="top")
                else:
                    a, bb = lo_u % 360, hi_u % 360
                    segs = [(a, bb)] if a < bb else [(a, 360), (0, bb)]
                for a, bb in segs:
                    ax.plot([a, bb], [y, y], color=COLOR[name], lw=5, solid_capstyle="butt")
                for f in (f_cw, f_ccw):
                    if f:
                        x = f["phi_exists"] % 360
                        ax.plot([x, x], [y - 0.28, y + 0.28], color=INK, lw=1)
                        ax.annotate(f"to {f['falls_to']}", (x, y + 0.3), fontsize=6.5, color=MUTED,
                                    ha="center", va="bottom")
            if b == 0.01:
                for frm, ang, to in AUTHORS[p]:
                    ax.plot(ang % 360, lanes[frm] - 0.38, marker="^", ms=4.5, color=INK, lw=0)
    for ax in axs[-1]:
        ax.set_xlabel("field angle (deg, from +x towards +z)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "windows.png", dpi=150)
    plt.close(fig)



def fig_barriers():
    """Barriers of the switches on the protocol path (barrier_path.py): the barrier of the old state against the
    distance from its fold, log-log, with slopes 3/2 and 2 for reference."""
    sw = []
    for f in sorted((HERE / "results").glob("barrier_path_*.json")):
        d = json.loads(f.read_text())
        for x in d["switches"]:
            rows = [r for r in x.get("saddle_rows", []) if r.get("barrier_from") is not None and r["barrier_from"] > 0]
            if rows:
                sw.append((d["pattern"], x, rows))
    if not sw:
        return
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]      # categorical slots 1-6
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for k, (pattern, x, rows) in enumerate(sw):
        unit = " deg" if x["kind"] == "phi" else " (strength b)"
        lab = f"{pattern}, {x.get('stage')}: fold at {x['p_fold']:.4g}{unit}"
        dist = np.array([abs(r["param"] - x["p_fold"]) for r in rows]) * (1.0 if x["kind"] == "phi" else 1e3)
        bar = np.array([r["barrier_from"] for r in rows]) * UJ * 1e3
        o = np.argsort(dist)
        ax.loglog(dist[o], bar[o], "o-", color=palette[k % len(palette)], lw=1.4, ms=3, label=lab)
    xs = np.array([0.01, 20.0])
    for expo, ls in ((1.5, ":"), (2.0, "--")):
        ax.loglog(xs, 0.02 * xs ** expo, ls, color=MUTED, lw=0.8, label=f"slope {expo:g}")
    ax.set_xlabel("distance from the fold (deg; for the ramp, 0.001 in b)", fontsize=8, color=MUTED)
    ax.set_ylabel("barrier of the old state (nJ)", fontsize=8, color=MUTED)
    style(ax)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(HERE / "barriers.png", dpi=150)
    plt.close(fig)


def fig_dynamics():
    """Total kinetic energy (code units, log scale) against the field angle during the two rotations: this model
    (first rotation from the full run; second rotation from the run resumed after the pause, and the CPU window
    dashed) and the authors' logs (KinEng per atom times their 67,536 atoms), with the quasi-static folds. The
    thermal levels differ because the reduced model has about 1/40 of the authors' degrees of freedom; the energy of
    a snap does not depend on that."""
    logs_f = HERE / "results" / "authors_logs_field_stage.json"
    if not logs_f.exists():
        return
    logs = json.loads(logs_f.read_text())["cases"]
    key = {"left": "Lmag-cw", "right": "Rmag-cw", "center": "Cmag-ccw"}
    cases = [c for c in ("left", "right", "center")             # the flat pattern has no event
             if (HERE / "results" / f"dynamics_{c}_b0.01_dt0.002.npz").exists()]
    if not cases:
        return
    run_f = HERE / "results" / "run_b0.01.json"
    folds = {}
    if run_f.exists():                                           # the quasi-static folds of the same protocol
        P = json.loads(run_f.read_text())["protocol"]
        for c in cases:
            for e in P[c]["events"]:
                folds.setdefault((c, e["stage"]), []).append(e["phi_exists"])
    fig, axs = plt.subplots(len(cases), 2, figsize=(10, 2.1 * len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        D = np.load(HERE / "results" / f"dynamics_{c}_b0.01_dt0.002.npz")
        rot = {"rotate1": [(np.concatenate([D["rotate1"], D["pause"]]), "-", "this model")]}
        f2 = HERE / "results" / f"dynamics_{c}_b0.01_dt0.002_resumed.npz"
        rot["rotate2"] = []
        if f2.exists():
            D2 = np.load(f2)
            rot["rotate2"].append((np.concatenate([D2["rotate2"], D2["final"]]), "-", "this model"))
        w = HERE / "results" / f"window_{c}_rotate2.json"
        if w.exists():
            W = json.loads(w.read_text())
            rot["rotate2"].append((np.stack([np.zeros(len(W["phi"])), W["phi"], W["kinetic"]], axis=1), "--",
                                   "this model, CPU window"))
        L = np.array(logs[key[c]])
        n_atoms = 67536                                     # atoms of the authors' data file (KinEng is per atom)
        for j, stage in enumerate(("rotate1", "rotate2")):
            ax = axs[i, j]
            style(ax)
            for R, ls, lab in rot[stage]:
                ax.semilogy(R[:, 1], np.maximum(R[:, 2], 1e-2), ls, color=COLOR["C"], lw=1.2, label=lab)
            t0, t1 = (2500.0, 5500.0) if stage == "rotate1" else (5500.0, 8500.0)
            m = (L[:, 0] >= t0) & (L[:, 0] <= t1)
            ax.semilogy(L[m, 1], L[m, 3] * n_atoms, color=COLOR["L"], lw=1.2, label="authors' log")
            for k, pf in enumerate(folds.get((c, stage), [])):
                ax.axvline(pf, color=MUTED, lw=0.8, ls=":", label="quasi-static fold" if k == 0 else None)
            ax.set_title(f"{c}-magnetised, {'first' if j == 0 else 'second'} rotation", fontsize=8, color=INK)
            if i == 0:
                ax.legend(frameon=False, fontsize=6.5)
            if c in ("left", "right"):
                ax.invert_xaxis()                       # clockwise rotation: the angle decreases with time
    for ax in axs[-1]:
        ax.set_xlabel("field angle (deg)", fontsize=8, color=MUTED)
    for ax in axs[:, 0]:
        ax.set_ylabel("kinetic energy (code units)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "dynamics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
