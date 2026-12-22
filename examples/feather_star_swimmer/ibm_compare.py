"""Aggregate and plot the isolated-fin Taichi loads, in lattice units."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main():
    fig, (force_plot, impulse_plot) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    cases = {}
    for motion, color in (("baseline", "#4c4384"), ("candidate", "#b44869")):
        time, angle, angular_rate, force = np.loadtxt(RESULTS / f"ibm_{motion}.csv",
                                                     delimiter=",", skiprows=1).T
        impulse = cumulative_trapezoid(force, initial=0)
        split = int(np.argmin(angle))
        speed_lb = 9 * np.max(np.abs(angular_rate))
        force_plot.plot(1000 * time, force, color=color, label=motion.title(), lw=1.2)
        impulse_plot.plot(1000 * time, impulse, color=color, label=motion.title(), lw=1.2)
        cases[motion] = {
            "period_steps": int(len(time) - 1),
            "peak_Re_mean_chord": float(2.05 * speed_lb / 0.04),
            "peak_Mach": float(np.sqrt(3) * speed_lb),
            "max_force_first_10_steps_lattice": float(abs(force[:11]).max()),
            "peak_force_lattice": float(abs(force).max()),
            "end_force_lattice": float(force[-1]),
            "down_to_lowest_pose_lattice_impulse": float(impulse[split]),
            "recovery_lattice_impulse": float(impulse[-1] - impulse[split]),
            "cycle_lattice_impulse": float(impulse[-1]),
        }
    for ax in (force_plot, impulse_plot):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Time in imposed stroke (ms)")
        ax.axhline(0, color="0.4", lw=0.65, zorder=0)
        ax.legend(frameon=False)
    force_plot.set(title="A   Single fin, Taichi immersed boundary", ylabel="Force along up axis (lattice units)")
    impulse_plot.set(title="B   First-cycle impulse from still water", ylabel="Integrated force (lattice units)")
    fig.savefig(RESULTS / "ibm.png", dpi=160, bbox_inches="tight")
    (RESULTS / "ibm_summary.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
