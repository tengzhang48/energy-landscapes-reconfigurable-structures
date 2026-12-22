"""Figures of the shell-imperfections example from the stored results (no computation):

    knockdown_gaussian.png     kappa against deltā for Lee's eight Gaussian widths (Fig. 6a) and ours
    knockdown_experiments.png  Lee's measurements and FEM lines (Fig. 4) with ours, and the dimple shapes (Fig. 3b)
    barrier.png                branches against Fig. 5b, barrier against pressure, near-fold scaling, saddle shapes

    PYTHONPATH=src python examples/shell_imperfections/figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ACCENT = "#2a78d6"
MOLD_COL = {585: "#2a78d6", 975: "#eb6834", 1170: "#1baf7a"}          # categorical slots 1-3
MOLD_MK = {585: "o", 975: "s", 1170: "^"}                              # Lee's marker shapes
AMP_COL = {0.03: "#5598e7", 0.1: "#2a78d6", 0.3: "#1c5cab", 1.0: "#0d366b"}   # ordinal blue ramp
ETA = 100.0

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def kd(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def fig_gaussian(L):
    lams = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.4), sharex=True, sharey=True)
    for ax, lam in zip(axs.ravel(), lams):
        dl, kl = L[f"fig6a_dbar_{lam:g}"], L[f"fig6a_kappa_{lam:g}"]
        gaps = np.nonzero(np.diff(dl) > 0.05)[0]
        for seg in np.split(np.arange(len(dl)), gaps + 1):
            ax.plot(dl[seg], kl[seg], color="#b9b8b2", lw=4.0, solid_capstyle="round", zorder=1,
                    label="Lee et al., Fig. 6a (ODE and FEM, read)" if seg[0] == 0 else None)
        r = kd(RES / f"knockdown_gauss_eta100_lam{lam:g}.txt")
        ax.plot(r[:, 0], r[:, 1], color=ACCENT, lw=0.9, marker="o", ms=3.8, zorder=3,
                label="this model, largest p on the path")
        two = r[:, 1] != r[:, 3]
        if two.any():
            ax.plot(r[two, 0], r[two, 3], ls="none", marker="o", ms=3.8, mfc="white", mec=ACCENT, zorder=3)
        b0 = lam / ((12 * 0.75) ** 0.25 * np.sqrt(ETA))
        ax.set_title(f"λ = {lam:g}  (β0 = {np.rad2deg(b0):.2f}°)", fontsize=9, color=INK)
        ax.set_xlim(0, 3.05)
        ax.set_ylim(0, 1.0)
    for ax in axs[1]:
        ax.set_xlabel("dimple amplitude δ/t")
    for ax in axs[:, 0]:
        ax.set_ylabel("knockdown p_max/p_c")
    from matplotlib.lines import Line2D
    h, lab = axs[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="o", ms=3.8, mfc="white", mec=ACCENT))
    lab.append("first maximum, where the path has a later, higher one")
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Gaussian dimple, R/t = 100: this axisymmetric shell model (blue) on Lee et al.'s computed curves (gray)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(HERE / "knockdown_gaussian.png", dpi=170)
    plt.close(fig)


def fig_experiments(L):
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(10.5, 5.0), gridspec_kw=dict(width_ratios=[1.55, 1]))
    for t in (585, 975, 1170):
        c = MOLD_COL[t]
        de, ke = L[f"fig4_exp_dbar_{t}"], L[f"fig4_exp_kappa_{t}"]
        ax.plot(de, ke, ls="none", marker=MOLD_MK[t], ms=6, mfc=c, mec="white", mew=0.8, alpha=0.9,
                label=f"measured, t_mold = {t} µm")
        dF, kF = L[f"fig4_fem_dbar_{t}"], L[f"fig4_fem_kappa_{t}"]
        o = np.argsort(dF)
        dF, kF = dF[o], kF[o]
        for i, seg in enumerate(np.split(np.arange(len(dF)), np.nonzero(np.diff(dF) > 0.03)[0] + 1)):
            ax.plot(dF[seg], kF[seg], color=c, lw=1.0, ls=(0, (4, 2)),
                    label=f"Lee FEM, {t} µm (read parts)" if i == 0 else None)
        f = RES / f"knockdown_mold{t}.txt"
        if f.exists():
            r = kd(f)
            ax.plot(r[:, 0], r[:, 1], color=c, lw=2.0, label=f"this model, {t} µm shape")
            ax.annotate(f"{t} µm", (r[-1, 0], r[-1, 1]), xytext=(4, {585: 6, 975: 0, 1170: -7}[t]),
                        textcoords="offset points", fontsize=7.5, color=INK2, va="center")
    ax.set_xlim(-0.05, 3.35)
    ax.set_ylim(0, 1)
    ax.annotate("δ = 0 shells: intrinsic defects,\nκ = 0.69 ± 0.06 (Lee, Sec. 4)", (0.02, 0.69), xytext=(0.35, 0.86),
                fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel("dimple amplitude δ/t")
    ax.set_ylabel("knockdown p_max/p_c")
    ax.set_title("Measured knockdown (Lee et al., Fig. 4) and this model, R/t = 108", fontsize=9.5, color=INK)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    for t in (585, 975, 1170):
        c = MOLD_COL[t]
        b, s = L[f"fig3b_raw_beta_deg_{t}"], L[f"fig3b_raw_shape_{t}"]
        axp.plot(b, s, color=c, lw=0.6, alpha=0.5)
        bt, st = L[f"fig3b_beta_{t}"], L[f"fig3b_shape_{t}"]
        axp.plot(np.rad2deg(bt), st, color=c, lw=1.8, label=f"t_mold = {t} µm")
    axp.axhline(0, color=INK2, lw=0.6)
    axp.set_xlim(0, 40)
    axp.set_ylim(-0.1, 1.05)
    axp.set_xlabel("zenith angle β (deg)")
    axp.set_ylabel("dimple shape −w_I/δ")
    axp.set_title("Dimple shapes used: Lee's FEM profiles,\nδ = 207 µm (Fig. 3b); thin: read pixels, thick: table", fontsize=9, color=INK)
    axp.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(HERE / "knockdown_experiments.png", dpi=170)
    plt.close(fig)


def fig_barrier(L):
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 8.0))
    ax_b, ax_g, ax_l, ax_s = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    for d, c in AMP_COL.items():
        f = RES / f"barrier_dbar{d:g}.npz"
        if not f.exists():
            continue
        B = np.load(f)
        rows = B["rows"]
        wl, pl = L[f"fig5b_w_{d:g}"], L[f"fig5b_p_{d:g}"]
        ax_b.plot(wl, pl, color=INK2, lw=2.6, alpha=0.35, label="Lee et al., Fig. 5b" if d == 0.03 else None)
        fl = RES / f"branch_fig5_dbar{d:g}.npz"                       # the branch to w̄ = 10.5
        Bl = np.load(fl) if fl.exists() else B
        ax_b.plot(Bl["branch_wbar"], Bl["branch_p"], color=c, lw=1.4, label=f"δ/t = {d:g}")
        ok = np.isfinite(rows[:, 4])
        ax_b.plot(rows[ok, 10], rows[ok, 1], ls="none", marker="o", ms=4, color=c)
        ax_b.plot(rows[ok, 9], rows[ok, 1], ls="none", marker="o", ms=4, mfc="white", mec=c)
        bar = rows[ok, 4] * ETA ** 2                                   # E t^3
        ax_g.plot(rows[ok, 1], bar, color=c, lw=1.2, marker="o", ms=4, label=f"δ/t = {d:g}")
        ax_g.axvline(float(B["pmax"]), color=c, lw=0.8, ls=":")
        dp = float(B["pmax"]) - rows[ok, 1]
        ax_l.loglog(dp, bar, color=c, lw=1.2, marker="o", ms=4, label=f"δ/t = {d:g}")
        f8 = 0.8
        if f"ts_r_{f8:g}" in B.files:
            for kind, ls in (("pre", (0, (3, 2))), ("ts", "-")):
                r, z = B[f"{kind}_r_{f8:g}"], B[f"{kind}_z_{f8:g}"]
                th = np.rad2deg(np.arctan2(r, z))
                w = (1.0 - np.hypot(r, z)) * ETA                        # inward deviation from the sphere, in t
                ax_s.plot(th, w, color=c, lw=1.3, ls=ls, label=f"δ/t = {d:g}" if kind == "ts" else None)
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 1)
    ax_b.set_xlabel("pole deflection w/t (beyond the dimple)")
    ax_b.set_ylabel("pressure p/p_c")
    ax_b.set_title("Equilibrium branches; open dots: prebuckled states,\nfilled dots: transition states used for the barrier", fontsize=9, color=INK)
    ax_b.legend(fontsize=7.5, loc="upper right")
    ax_g.set_yscale("log")
    ax_g.set_xlabel("pressure p/p_c")
    ax_g.set_ylabel("barrier ΔG / (E t³)")
    ax_g.set_title("Enthalpy barrier G(saddle) − G(prebuckled);\ndotted lines: buckling pressure of each amplitude", fontsize=9, color=INK)
    ax_g.legend(fontsize=7.5)
    x = np.array([2e-4, 3e-2])
    ax_l.loglog(x, 2.0 * x ** 1.5, color=INK2, lw=0.9, ls="--", label="slope 3/2")
    ax_l.set_xlabel("(p_max − p)/p_c")
    ax_l.set_ylabel("barrier ΔG / (E t³)")
    ax_l.set_title("Near the fold the barrier vanishes as (p_max − p)^(3/2)", fontsize=9, color=INK)
    ax_l.legend(fontsize=7.5)
    ax_s.set_xlim(0, 30)
    ax_s.legend(fontsize=7.5, loc="upper right")
    ax_s.set_xlabel("polar angle (deg)")
    ax_s.set_ylabel("inward deviation from the sphere (in t)")
    ax_s.set_title("Shapes at p = 0.8 p_max: prebuckled (dashed) and transition state (solid)", fontsize=9, color=INK)
    fig.suptitle("Fig. 5 shell of Lee et al. (R/t = 100, Gaussian β0 = 8.83°): barriers against pressure",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "barrier.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    L = np.load(RES / "lee_data.npz")
    fig_gaussian(L)
    fig_experiments(L)
    fig_barrier(L)
    print("figures written")
