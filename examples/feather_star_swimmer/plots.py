"""Static figures regenerated from the stored swimmer calculations."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid

from landscape import CASES, read_panel


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
COLORS = dict(zip(CASES, ["#244a75", "#178691", "#c66b27"]))
CAPTIONS = dict(zip(CASES, ["Original", "Trimmed", "Treated"]))
MOTION = ["#4c4384", "#b44869"]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 160, "font.size": 10,
                     "axes.titlelocation": "left", "legend.frameon": False})


def points(name):
    return np.loadtxt(RESULTS / (name + ".csv"), delimiter=",", skiprows=1).T


def save(fig, name):
    fig.savefig(RESULTS / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def setup():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    ax, plan, fin = axes
    ax.set_title("A   Indentation path (Fig. S7)")
    ax.plot([-0.85, 0.85], [0.78, 0.78], color="#333333", lw=5)
    for x in [-0.74, 0.74]:
        ax.plot([x, x], [0.4, 0.78], color="#555555", lw=2)
    for x in [-0.30, 0.30]:
        ax.plot([x, x], [-0.20, 0.215], color="#555555", lw=3)
    ax.plot([-0.66, 0.66], [-0.20, -0.20], color="#333333", lw=5)
    xx = np.linspace(-0.8, 0.8, 101)
    ax.plot(xx, 0.17 + 0.38 * xx ** 2, color=COLORS["original"], lw=2.6)
    ax.annotate(r"probe $u=D\bar{u}$", xy=(0.96, 0.25), xytext=(1.04, 0.87), ha="center",
                arrowprops=dict(arrowstyle="-|>", color="#353535", lw=1.4))
    ax.text(-0.80, 0.89, "Moving upper holder")
    ax.text(-0.68, -0.36, "Fixed lower holder")
    ax.text(-0.68, -0.51, "Movie S2 stroke 30–31 mm")
    ax.set(xlim=(-1.08, 1.39), ylim=(-0.55, 1.02))
    ax.axis("off")

    plan.set_title("B   Isolated-arm model")
    width = 2.5
    base = (18 + width) / 2
    for y in [-base, base]:
        plan.fill_between([0, 45], y - width / 2, y + width / 2,
                          color=COLORS["original"], alpha=0.82)
        plan.scatter([45], [y], s=18, color="#444444", zorder=4)
    plan.plot([0, 0], [-14, 14], color="#333333", lw=4)
    plan.annotate("", xy=(0, -16), xytext=(45, -16), arrowprops={"arrowstyle": "<->"})
    plan.text(22.5, -19, "45 mm", ha="center")
    plan.text(21, 13.5, "Ribbon 2.5 × 0.55 mm", ha="center")
    plan.text(21, 5, "18 mm gap", ha="center")
    plan.annotate("Root clamp", xy=(0, 2), xytext=(-12, 19), ha="left",
                  arrowprops={"arrowstyle": "-", "color": "#444444"})
    for y in [-base, base]:
        plan.annotate("", xy=(48, 0), xytext=(45, y),
                      arrowprops={"arrowstyle": "->", "color": "#444444"})
    plan.text(51, 0, "Tips join\nat a pin", va="center", fontsize=9)
    plan.set(xlim=(-13, 65), ylim=(-25, 23), aspect="equal")
    plan.axis("off")

    fin.set_title("C   Prescribed jelly fin")
    fin.fill([0, 45, 0], [-10.25, 0, 10.25], color=MOTION[0], alpha=0.25)
    fin.plot([0, 0], [-10.25, 10.25], color="#333333", lw=3)
    fin.annotate("Hinge", xy=(0, 5), xytext=(7, 20), ha="center",
                 arrowprops={"arrowstyle": "-", "color": "#444444"})
    fin.annotate("45 mm", xy=(45, -15), xytext=(1, -15), va="center",
                 arrowprops={"arrowstyle": "<->", "shrinkA": 20, "shrinkB": 0})
    fin.text(20, 15, "4 fins, fixed body")
    fin.text(20, 10, "20.5 mm base")
    fin.set(xlim=(-7, 67), ylim=(-25, 23), aspect="equal")
    fin.axis("off")
    save(fig, "setup")


def landscape_plot(report):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for case in CASES:
        color = COLORS[case]
        label = CAPTIONS[case]
        u, force, work, published, fit = points(case + "_curve")
        um, fm = read_panel(case, "force")
        uc, ec = read_panel(case, "energy")
        axes[0].scatter(um[::6], fm[::6], s=11, facecolors="none", edgecolors=color, lw=0.5)
        axes[0].plot(u, force, color=color, label=label)
        axes[1].plot(u, work, label=label, color=color)
        axes[1].scatter(uc[::7], ec[::7], color=color, facecolors="none", s=11, lw=0.5)
        for point in report["landscape"][case]["stationary"]:
            x = point["u"]
            mode = "^" if point["index"] else "o"
            axes[0].scatter([x], [0], marker=mode, facecolors="white", edgecolors=color, zorder=5)
            axes[1].scatter([x], [point["work_mJ_S2_scale"]], marker=mode,
                            facecolors="white", edgecolors=color, zorder=5)
    axes[0].axhline(0, color="0.35", lw=0.65, ls="--")
    axes[0].set(title="A   Fixture force", ylabel="Force (N)")
    axes[0].legend(loc="upper left")
    axes[1].set(title="B   Work along the fixture path", ylabel="Work (mJ)")
    force, u, energy, index = points("treated_probe_load")
    ix = index == 0
    axes[2].scatter(u[ix], force[ix], s=3, color=COLORS["treated"], label="Stable on this path")
    axes[2].scatter(u[~ix], force[~ix], s=3, color="#5b5b5b", label="Unstable on this path")
    fo = report["landscape"]["treated"]["force_extrema"]
    axes[2].scatter([r["u"] for r in fo], [r["force_N"] for r in fo], facecolors="white",
                    edgecolors="#222222", zorder=4, marker="D", s=36, label="Loss of stability")
    axes[2].set(title="C   Treated specimen under probe force", ylabel="Prescribed load (N)")
    axes[2].legend(loc="upper right", bbox_to_anchor=(0.78, 0.46))
    for ax in axes:
        ax.set_xlabel(r"Normalized indentation $\bar{u}$")
        ax.set_xlim(-0.03, 1.03)
    fig.text(0.5, -0.03, "A: dots digitized from Fig. 2B; lines regularized.   "
             "B: dots digitized from Fig. 2C; lines integrate Fig. 2B with Movie S2 stroke.   "
             "C: scalar dead-load calculation.",
             ha="center", fontsize=9)
    save(fig, "landscape")


def jelly_plot(report):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax_t, ax_path, ax_f, ax_i = axes.ravel()
    t, dx_l, dz_l, dx_r, dz_r, *_ = points("jelly_tip_motion")
    ax_t.plot(t * 1000, dz_l, color="#228898", label="Left tip, Movie S3")
    ax_t.plot(t * 1000, dz_r, color="#294574", ls="--", label="Right tip, Movie S3")
    for lo, hi, label in [(86, 112, "Snapthrough"), (220, 246, "Snapback")]:
        ax_t.axvspan(lo, hi, color="#dadada", zorder=0)
        ax_t.text((lo + hi) / 2, -58, label, fontsize=8, ha="center")
    ax_t.set(title="A   Frame timing (Fig. S13 windows)", xlabel="Time in stroke (ms)",
             ylabel="Tip height change (mm)", ylim=(-62, 8))
    ax_t.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, fontsize=8)

    for side, dx, dz, color in [("left", dx_l, dz_l, "#228898"), ("right", dx_r, dz_r, "#294574")]:
        paper = np.loadtxt(HERE / "data" / ("fig2h_" + side + ".csv"), skiprows=1, delimiter=",")
        origin = np.median(paper[paper[:, 1] > np.percentile(paper[:, 1], 96)], axis=0)
        paper -= origin
        ax_path.scatter(*paper[::4].T, s=4, color=color, alpha=0.55, label=f"{side.title()}, Fig. 2H")
        ax_path.plot(dx, dz, color=color, ls="--", lw=1.5, label=f"{side.title()}, Movie S3")
    ax_path.set(title="B   Whole tip paths, aligned at rest", xlabel="Horizontal change (mm)",
                ylabel="Vertical change (mm)", xlim=(-15, 15))
    ax_path.legend(loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.21))

    for i, label in enumerate(("baseline", "candidate")):
        time, theta, _, force = points("drag_" + label)
        ax_f.plot(time * 1000, force * 1000, color=MOTION[i], lw=1.2, label=label.title())
        impulse = cumulative_trapezoid(force, time, initial=0)
        ax_i.plot(time * 1000, impulse * 1000, color=MOTION[i], label=label.title())
    ax_f.set(title="C   Prescribed motion, normal drag law", xlabel="Time (ms)",
             ylabel=r"Upward force / $C_D$ (mN)")
    ax_i.set(title="D   Complete-cycle impulse", xlabel="Time (ms)",
             ylabel=r"Upward impulse / $C_D$ (mN s)")
    ax_f.axhline(0, lw=0.6, color="0.35")
    for ax in (ax_f, ax_i):
        ax.legend(loc="upper right")
    save(fig, "jelly")


def draw_arm(ax, mesh, bounds=50):
    a, b = mesh[1:4], mesh[4:7]
    ax.plot(*a, color=COLORS["original"], lw=2.4)
    ax.plot(*b, color=COLORS["trimmed"], lw=2.4)
    ax.scatter(*a[:, -1], s=19, color="black")
    ax.scatter(*np.column_stack([a[:, 0], b[:, 0]]), s=21, marker="s", color="#555555")
    ax.set(xlim=(0, bounds), ylim=(-12, 12), zlim=(-20, 20))
    ax.set_box_aspect((bounds, 24, 40))
    ax.view_init(16, -63)
    ax.set_axis_off()


def rod_plot(report):
    outputs = report["rod"]["transition"]
    n = outputs[-1]["n"]
    trial = outputs[-1]
    states = trial["states"]
    saddle = [s for s in states if s["index"] == 1]
    selected = [states[1], *saddle[:1], states[2], states[0]]
    fig = plt.figure(figsize=(12, 6), layout="constrained")
    gs = fig.add_gridspec(2, len(selected), height_ratios=[1, 1.3])
    label_types = ["Lower minimum", "Index-one saddle", "Planar equilibrium", "Upper minimum"]
    if not saddle:
        label_types.remove("Index-one saddle")
    for i, (s, label) in enumerate(zip(selected, label_types)):
        ax = fig.add_subplot(gs[0, i], projection="3d")
        p = points(f"arm_shape_{n}_{s['seed']}")
        draw_arm(ax, p)
        ax.set_title(f"{label}\n$z$ = {(0.0 if abs(s['tip_z_mm']) < 1e-8 else s['tip_z_mm']):.1f} mm, index {s['index']}", fontsize=10)
    ax = fig.add_subplot(gs[1, :])
    for j in range(2):
        height, energy, *_ = points(f"arm_height_{n}_{j}")
        ax.plot(height, energy, "o-" if j == 0 else "--", ms=3, color=MOTION[j],
                label=("Height constraint, swept from lower shape" if j == 0
                       else "Height constraint, swept from upper shape"))
    converged_strings = [s for s in trial.get("strings", []) if s.get("converged", False)]
    for status in converged_strings[:1]:
        z, energy = points(f"arm_string_{n}_{status['seed']}")
        ax.plot(z, energy, "s-", color="#49744a", ms=3, label="Constrained string")
    for k, path in enumerate(trial["downhill"][:2]):
        z, energy = points(f"arm_release_{n}_{path['seed']}_{k}")
        ax.plot(z, energy, color="#88883e", ls=":", lw=2, label="Released downhill" if k == 0 else None)
    for s in selected:
        ax.scatter(s["tip_z_mm"], s["energy_scaled"], marker="^" if s["index"] else "o",
                   facecolors="white", edgecolors="black", zorder=5)
    ax.annotate("Planar equilibrium (index 3)", (states[2]["tip_z_mm"], states[2]["energy_scaled"]),
                xytext=(12, 12), textcoords="offset points", fontsize=8)
    ax.set(title="Joined-arm rod limit", xlabel="Common tip height (mm)",
           ylabel=r"Elastic energy / ($E I_{weak}/L$)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "snapshots")


def figures(report):
    setup()
    landscape_plot(report)
    jelly_plot(report)
    if "rod" in report:
        rod_plot(report)
