"""Figures of the ribbon studies, from results/*.json (python figures.py after the studies have run).

folds.png  fold angles against the paper's Fig. 5B and 5D
skip.png   energy released at the first fold against the second barrier (dW/L = 0.40), and the snap
           trajectories in the plane of the paper's two order parameters with the transition state
delay.png  delay of the snap against the rotation rate, with the paper's Fig. 8C
fast.png   the paper's runs at 1.00 rad/s (Figs. 10, 12, 13): midpoint height against rotation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PAPER = json.loads((HERE / "paper_data.json").read_text())
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED})


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def folds_fig():
    d = load("folds")
    if d is None:
        return
    rows = d["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (key, var, other, val) in enumerate((("B_dW037", "dL", "dW", 0.37), ("D_dL040", "dW", "dL", 0.40))):
        p = PAPER["fig5"][key]
        rr = sorted([r for r in rows if abs(r[other] - val) < 1e-9], key=lambda r: r[var])
        x = [r[var] for r in rr]
        for c, lab in (("alpha_c1", "alpha_c1"), ("alpha_c2", "alpha_c2")):
            ax[k].plot(p[var], p[c + "_line"], "-", color=MUTED, lw=1.0)
            ax[k].plot(p[var], p[c], "s", mfc="none", mec=MUTED, ms=6)
            ax[k].plot(x, [r[c] for r in rr], "o", color=BLUE if c == "alpha_c2" else ORANGE, ms=5, label=f"{lab}, this example (N = 200)")
        ax[k].plot([], [], "s", mfc="none", mec=MUTED, ms=6, label="paper, discrete model (read)")
        ax[k].plot([], [], "-", color=MUTED, lw=1.0, label="paper, AUTO (read)")
        ax[k].set(xlabel="end-shortening dL/L" if var == "dL" else "shear dW/L", ylabel="fold angle (rad)",
                  title=f"{'dW/L = 0.37' if var == 'dL' else 'dL/L = 0.40'} (paper's Fig. 5{'B' if var == 'dL' else 'D'})")
        ax[k].legend(frameon=False, fontsize=7)
        style(ax[k])
    fig.tight_layout()
    fig.savefig(HERE / "folds.png", dpi=150)
    plt.close(fig)


def skip_fig():
    d = load("skip")
    if d is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    c = sorted(d["criterion"], key=lambda r: r["dL"])
    x = [r["dL"] for r in c]
    ax[0].plot(x, [r["release"] for r in c], "o-", color=ORANGE, lw=1.6, ms=6, label="energy released by the first snap")
    ax[0].plot(x, [r["barrier"] for r in c], "s-", color=BLUE, lw=1.6, ms=6, label="barrier U+S- to U-S- at alpha_c1")
    # Fig. 11, slowest rate (0.01 rad/s), symbol rows nu = 0.56 ... 45: skip up to the value given, no skip above
    slow = {0.40: "no skip", 0.39: "no skip", 0.38: "skip, nu <= 2.1", 0.37: "skip, nu <= 3.2", 0.36: "skip, nu <= 5",
            0.35: "skip, nu <= 7.7"}
    for xi, r in zip(x, c):
        ax[0].annotate(slow.get(round(xi, 2), ""), (xi, r["release"]), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=7, color=MUTED)
    ax[0].set(xlabel="end-shortening dL/L (dW/L = 0.40)", ylabel="energy (J)", ylim=(0, 5.6),
              title="first snap: energy released and next barrier\n(labels: paper's slow-rate outcome, Fig. 11)")
    ax[0].legend(frameon=False, fontsize=7, loc="center left")
    style(ax[0])
    if "paths" in d:
        shown = [(0.40, 0.1, BLUE), (0.35, 0.3, ORANGE)]
        for dL, nu, col in shown:
            run = next((r for r in d["runs"] if r["dL"] == dL and r["nu"] == nu), None)
            if run is None:
                continue
            ser = run["series"]
            ax[1].plot(ser["m1y"], ser["z"], "-", color=col, lw=0.8, alpha=0.8,
                       label=f"snap at dL/L = {dL}, nu = {nu}: ends in {run['dest']}")
            meps = d["paths"][str(dL)]["mep"]
            for m in meps:
                mid = np.asarray(m["mid"])
                ax[1].plot(mid[:, 1], mid[:, 0], "--", color=col, lw=1.4)
                ax[1].plot(mid[-1, 1], mid[-1, 0], "o", color=col, ms=7, mec="white", mew=1.0)
            s0 = np.asarray(meps[0]["mid"])[0]
            ax[1].plot(s0[1], s0[0], "X", color=INK, ms=9, mec="white", mew=1.0)
            ax[1].plot([], [], "--", color=col, lw=1.4, label=f"path through the transition state (dL/L = {dL})")
        ax[1].plot([], [], "X", color=INK, ms=9, label="transition state")
        ax[1].plot([], [], "o", color=MUTED, ms=7, label="stable shapes (U+S- above, U-S- below)")
        ax[1].set(xlabel="midpoint normal m1(1/2) . e_y", ylabel="midpoint height z(1/2) / L",
                  title="snap trajectories and the minimum-energy path\n(fixed alpha just past alpha_c1)")
        ax[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        style(ax[1])
    fig.tight_layout()
    fig.savefig(HERE / "skip.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def delay_fig():
    d = load("delay")
    if d is None:
        return
    tol = str(d["delay_tol"])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    # overdamped runs from rest, as in the paper's Fig. 8A, with the static branches of the default run
    over = sorted([r for r in d["rows"] if r["nu"] == 1e3 and r["start"] == "rest"], key=lambda r: r["rate"])
    default = load("default")
    if default is not None:
        for k in ("U+S-", "U-S-"):
            b = default["branches"][k]
            a, z, idx = map(np.asarray, (b["alpha"], b["z"], b["index"]))
            ax[0].plot(a, np.where(idx == 0, z, np.nan), "--", color=INK, lw=0.9)
        ax[0].plot([], [], "--", color=INK, lw=0.9, label="static branches (U+S-, U-S-)")
    shades = [AQUA, BLUE, ORANGE, MUTED]
    for r, col in zip(over, shades):
        s = r["series"]
        ax[0].plot(s["alpha"], s["z"], "-", color=col, lw=1.2, label=f"{r['rate']:g} rad/s")
        ev = r["arrive"][tol]
        if ev is not None:
            a_ev = r["alpha_c2"] + ev["delay"]
            ax[0].plot(a_ev, np.interp(a_ev, s["alpha"], s["z"]), "o", mfc="none", mec=col, ms=7)
    ax[0].plot([], [], "o", mfc="none", mec=MUTED, ms=7, label=f"arrival: within {tol} of the lower branch")
    ax[0].set(xlim=(0, 1.2), ylim=(-0.3, 0.3), xlabel="end rotation alpha (rad)", ylabel="midpoint height z(1/2) / L",
              title="overdamped (nu = 1e3 /s) from rest at alpha = 0\n(compare the paper's Fig. 8A)")
    ax[0].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.42))
    style(ax[0])
    # delays against the rate
    p = np.asarray(PAPER["fig8C"]["nu_1e3"])
    ax[1].loglog(p[:, 0], p[:, 1], "s", mfc="none", mec=ORANGE, ms=6, label="paper, nu = 1e3: circles (Fig. 8C read)")
    ax[1].loglog([r["rate"] for r in over], [r["arrive"][tol]["delay"] for r in over], "o", color=ORANGE, ms=6,
                 label=f"here, nu = 1e3: arrival (slope {d['fits']['1000.0']['slope']:.3f})")
    pa = PAPER["fig8A"]
    ax[1].loglog(pa["rate"], np.asarray(pa["alpha_zero"]) - pa["alpha_fold"], "^", mfc="none", mec=AQUA, ms=6,
                 label="paper, nu = 1e3: z(1/2) = 0 (Fig. 8A read)")
    ax[1].loglog([r["rate"] for r in over], [r["delay_zero"] for r in over], "^", color=AQUA, ms=6,
                 label=f"here, nu = 1e3: z(1/2) = 0 (slope {d['fits']['1000.0']['slope_zero']:.3f})")
    under = sorted([r for r in d["rows"] if r["nu"] == 1e-3 and r["start"] == "branch"], key=lambda r: r["rate"])
    p = np.asarray(PAPER["fig8C"]["nu_1e-3"])
    ax[1].loglog(p[:, 0], p[:, 1], "s", mfc="none", mec=BLUE, ms=6, label="paper, nu = 1e-3: circles (Fig. 8C read)")
    ax[1].loglog([r["rate"] for r in under], [r["delay"] for r in under], "o", color=BLUE, ms=6,
                 label=f"here, nu = 1e-3: first minimum (slope {d['fits']['0.001']['slope']:.3f})")
    ax[1].set(xlabel="rotation rate (rad/s)", ylabel="rotation past alpha_c2 (rad)",
              title="delayed snap at alpha_c2 (path 1), dL/L = 0.40, dW/L = 0.37")
    ax[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    style(ax[1])
    fig.tight_layout()
    fig.savefig(HERE / "delay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fast_fig():
    d = load("fast")
    if d is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, dL in enumerate((0.40, 0.35)):
        for run, col in zip([r for r in d["runs"] if r["dL"] == dL], (BLUE, ORANGE, AQUA, MUTED)):
            s = run["series"]
            lab = f"{run['label']}: nu = {run['nu']}{', stop ' + str(run['stop']) if run['stop'] else ''} -> {run['dest']}"
            ax[k].plot(s["alpha"], s["z"], "-", color=col, lw=1.2, label=lab)
        ax[k].set(xlabel="end rotation alpha (rad)", ylabel="midpoint height z(1/2) / L",
                  title=f"rotation at 1.00 rad/s, dL/L = {dL}, dW/L = 0.40")
        ax[k].legend(frameon=False, fontsize=7)
        style(ax[k])
    fig.tight_layout()
    fig.savefig(HERE / "fast.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    folds_fig()
    skip_fig()
    delay_fig()
    fast_fig()
