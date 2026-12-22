"""The problem-setup figure (setup.png) and the simulation snapshots (snapshots.png) of the thick roller cap.

Drawn from the model's own mesh and parameters (caps.py, reconfig.models.axisym_solid): eta = 8.5, theta = 60 deg,
ring R/30 by R/10, 4 elements through the thickness, u_z = 0 at the outer base corner, kappa/mu = 1e4. The
snapshots are computed configurations of the pressure-volume path (stored in results/snapshots.json on the first
run; --recompute redoes them).

    python figures.py               # about 15 s the first time, 3 s from results/snapshots.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from caps import CAPS, JM, build_cap  # noqa: E402

INK, MUTED = "#0b0b0b", "#8a8986"
CAP, RING, LIQ, POLE = "#9cc3ec", "#5f8fc4", "#d9ecfb", "#eb6834"
V_TS = 0.70                      # the fixed volume of Part 2


def _snapshots(recompute=False):
    f = HERE / "results" / "snapshots.json"
    if f.exists() and not recompute:
        return json.loads(f.read_text())
    from caps import single_cap
    from landscape import states_at_volume
    r, d = single_cap("thick_roller", nt=4)
    s, mesh, path, ev = d["solid"], d["mesh"], d["path"], d["events"]
    X = np.asarray(mesh.X)

    def shape(q):                                  # current positions (r, z) of all nodes
        return np.asarray(s.full_x(q)).reshape(-1, 2).tolist()

    A, S, B = states_at_volume(s, path, V_TS)
    kend = int(np.argmin(np.abs(path.V[ev["kI"]:] - 1.0))) + ev["kI"]
    states = [("1", "rest", np.zeros(s.n_free), 0.0, 0.0),
              ("2", "pressure maximum", ev["Pmax"]["q"], ev["Pmax"]["V"], ev["Pmax"]["p"]),
              ("3", "limit volume (just before the snap)", ev["L"]["q"], ev["L"]["V"], ev["L"]["p"]),
              ("4", f"transition state at fixed volume", S["q"], V_TS, S["p"]),
              ("5", "just after the snap (inverted)", ev["I"]["q"], ev["I"]["V"], ev["I"]["p"]),
              ("6", "further filling", path.q[kend], float(path.V[kend]), float(path.p[kend]))]
    out = dict(quads=np.asarray(mesh.quads).tolist(), X=X.tolist(),
               path=dict(V=np.asarray(path.V).tolist(), p=np.asarray(path.p).tolist()),
               states=[dict(label=a, name=b, V=float(V), p=float(p), x=shape(q)) for a, b, q, V, p in states])
    (HERE / "results").mkdir(exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def _fill(ax, x, quads, color, mirror=True, lw=0.0, edge=None):
    from matplotlib.collections import PolyCollection
    polys = [x[q] for q in quads]
    if mirror:
        polys += [x[q] * np.array([-1.0, 1.0]) for q in quads]
    ax.add_collection(PolyCollection(polys, facecolors=color, edgecolors=edge or color, linewidths=lw))


def setup_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, FancyArrowPatch, Polygon
    plt.rcParams.update({"font.size": 8.5})
    eta, theta, _ = CAPS["thick_roller"]
    mesh, s = build_cap(eta, theta, "roller", nt=4)
    X = np.asarray(mesh.X)
    Q = np.asarray(mesh.quads)
    outer, inner = np.asarray(mesh.surfaces["outer"]), np.asarray(mesh.surfaces["inner"])
    c6 = X[mesh.nodes["corner_outer"]]
    th = np.deg2rad(theta)
    ring_q = [q for q in Q if X[q][:, 1].max() <= c6[1] + 1e-12]
    cap_q = [q for q in Q if X[q][:, 1].max() > c6[1] + 1e-12]

    fig = plt.figure(figsize=(10.4, 4.6))
    axA = fig.add_axes([0.0, 0.02, 0.47, 0.93])
    axB = fig.add_axes([0.47, 0.30, 0.29, 0.62])
    axC = fig.add_axes([0.77, 0.30, 0.23, 0.62])
    axZ = fig.add_axes([0.50, 0.02, 0.22, 0.26])

    # --- A: the cap as modelled, to scale
    ax = axA
    po = X[outer]
    ang = np.arctan2(po[:, 0], po[:, 1])
    lid = po + np.c_[np.sin(ang), np.cos(ang)] * 0.16
    ax.add_patch(Polygon(np.vstack([po, lid[::-1]]), closed=True, fc=LIQ, ec="none"))
    _fill(ax, X, cap_q, CAP, mirror=False)
    _fill(ax, X, ring_q, RING, mirror=False)
    ax.plot([0, 0], [-0.05, 1.32], color=INK, lw=0.8, ls="-.")
    ax.text(-0.02, 1.33, "axis of symmetry\n(u_r = 0 on it)", fontsize=8, va="top", ha="right")
    # pressure arrows on the convex face
    for a in np.deg2rad([8, 22, 36, 50]):
        p0 = np.array([np.sin(a), np.cos(a)]) * (1 + 0.5 / eta + 0.11)
        p1 = np.array([np.sin(a), np.cos(a)]) * (1 + 0.5 / eta + 0.01)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, color="#2a78d6", lw=1.0))
    ax.text(0.83, 1.12, "liquid on the convex face\npressure p\nvolume controlled: Delta V\nprescribed, p follows\n"
            "(pressure controlled: p\nprescribed)", fontsize=7.5, color="#1f5fa8", va="top")
    # the 20 degree pole region
    a20 = np.linspace(0, np.deg2rad(20), 30)
    ro = 1 + 0.5 / eta
    ax.plot(ro * np.sin(a20), ro * np.cos(a20), color=POLE, lw=3.2, solid_capstyle="butt")
    ax.annotate("pole region (outer face within 20 deg):\nits mean vertical displacement is\nthe coordinate of "
                "the landscape picture", xy=(ro * np.sin(np.deg2rad(12)), ro * np.cos(np.deg2rad(12))),
                xytext=(0.05, 1.47), fontsize=7.5, color=POLE, va="top",
                arrowprops=dict(arrowstyle="-", lw=0.7, color=POLE))
    # radius, angle, thickness
    O = np.array([0.0, 0.0])
    ax.plot(*O, "k+", ms=7)
    ax.text(0.02, -0.04, "centre", fontsize=7.5, va="top")
    am = np.deg2rad(40)
    ax.add_patch(FancyArrowPatch(O, np.array([np.sin(am), np.cos(am)]), arrowstyle="-|>", mutation_scale=9,
                                 color=INK, lw=0.8))
    ax.text(0.66 * np.sin(am) - 0.035, 0.66 * np.cos(am) + 0.03, "R (mid-surface)", fontsize=8, rotation=90 - 40,
            ha="center", va="center")
    ax.plot([0, np.sin(th)], [0, np.cos(th)], color=MUTED, lw=0.7, ls="--")
    ax.add_patch(Arc(O, 0.5, 0.5, theta1=90 - theta, theta2=90, color=INK, lw=0.8))
    ax.text(0.08, 0.27, "theta = 60 deg", fontsize=8)
    ax.annotate("", xy=(0, 1 - 0.5 / eta), xytext=(0, 1 + 0.5 / eta),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK))
    ax.text(-0.02, 1.0, "t = R/8.5", fontsize=8, ha="right", va="center")
    # ring and support
    ax.annotate("ring R/30 thick,\nR/10 beyond the corner", xy=(c6[0] - 0.05, c6[1] - 0.017),
                xytext=(c6[0] - 0.08, c6[1] - 0.28), fontsize=7.5,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
    tri = np.array([c6, c6 + [-0.035, -0.055], c6 + [0.035, -0.055]])
    ax.add_patch(Polygon(tri, closed=True, fc=INK, ec=INK, zorder=5))
    for dx in (-0.022, 0.0, 0.022):
        ax.add_patch(plt.Circle((c6[0] + dx, c6[1] - 0.066), 0.0095, fc="white", ec=INK, lw=0.7, zorder=5))
    ax.text(c6[0] + 0.05, c6[1] - 0.085, "roller: u_z = 0 at the\nouter base corner only", fontsize=7.5, va="top")
    ax.text(0.45, 0.06, "Gent rubber: shear modulus mu,\nJ_m = 24; bulk modulus 1e4 mu\n(nearly incompressible);\n"
            "results in units of R and mu", fontsize=7.5, va="top")
    ax.set_xlim(-0.36, 1.32)
    ax.set_ylim(-0.24, 1.50)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A  the thick cap as modelled (to scale, half section)", fontsize=9, loc="left")

    # --- B: the mesh at its real size (same scale as A)
    ax = axB
    _fill(ax, X, cap_q, "white", mirror=False, lw=0.35, edge=INK)
    _fill(ax, X, ring_q, "#dfe9f5", mirror=False, lw=0.35, edge=INK)
    ax.set_xlim(-0.05, 1.12)
    ax.set_ylim(0.38, 1.14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"B  the mesh: {len(Q)} four-node elements,\n4 through the thickness ({s.n_free} unknowns)",
                 fontsize=8.5, loc="left")
    # zoom on the rim
    ax = axZ
    _fill(ax, X, cap_q, "white", mirror=False, lw=0.5, edge=INK)
    _fill(ax, X, ring_q, "#dfe9f5", mirror=False, lw=0.5, edge=INK)
    ax.add_patch(Polygon(tri * 0.25 + c6 * 0.75, closed=True, fc=INK, ec=INK, zorder=5))
    ax.set_xlim(c6[0] - 0.20, c6[0] + 0.13)
    ax.set_ylim(c6[1] - 0.06, c6[1] + 0.12)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("rim, enlarged (triangle: the roller)", fontsize=7.5, loc="left")

    # --- C: the clamped variant and the closing of the cavity
    ax = axC
    _fill(ax, X, cap_q, CAP, mirror=False)
    _fill(ax, X, ring_q, RING, mirror=False)
    yb = c6[1] - 1.0 / 30
    xr = X[ring_q[0]][:, 0].min()
    xR = max(X[q][:, 0].max() for q in ring_q)
    for xh in np.linspace(xr, xR, 9):
        ax.plot([xh, xh - 0.03], [yb, yb - 0.04], color=INK, lw=0.6)
    ax.plot([xr, xR], [yb, yb], color=INK, lw=1.2)
    ax.plot([0, c6[0] + 0.08], [c6[1], c6[1]], color="#2a78d6", lw=0.9, ls="--")
    ax.plot([c6[0], c6[0]], [c6[1], c6[1] + 0.62], color="#2a78d6", lw=0.9, ls="--")
    ax.text(0.02, c6[1] + 0.02, "closing plane z = R cos(theta)", fontsize=7, color="#1f5fa8")
    ax.text(c6[0] - 0.02, c6[1] + 0.62, "vertical wall\nat the corner", fontsize=7, color="#1f5fa8", va="top",
            ha="right")
    ax.text(0.02, yb - 0.07, "clamped variant: the ring's\nbottom face fully fixed", fontsize=7.5, va="top")
    ax.set_xlim(-0.04, 1.12)
    ax.set_ylim(0.22, 1.14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("C  clamped cap; the cavity is closed\nby a fixed plane and a wall", fontsize=8.5, loc="left")
    fig.savefig(HERE / "setup.png", dpi=110)
    plt.close(fig)


def snapshots_figure(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5})
    Q = np.asarray(data["quads"])
    X0 = np.asarray(data["X"])
    states = data["states"]
    zb = np.cos(np.deg2rad(CAPS["thick_roller"][1]))          # base plane z = R cos(theta), R = 1
    ringmask = np.array([X0[q][:, 1].max() <= zb + 1e-12 for q in Q])
    short = {"1": "rest", "2": "pressure maximum", "3": "limit volume, before the snap", "4": "transition state",
             "5": "just after the snap (inverted)", "6": "further filling"}
    fig = plt.figure(figsize=(10.4, 4.4))
    for i, st in enumerate(states):
        row, col = divmod(i, 3)
        ax = fig.add_axes([0.005 + col * 0.205, 0.50 - row * 0.48, 0.20, 0.44])
        x = np.asarray(st["x"])
        _fill(ax, x, Q[~ringmask], CAP, lw=0.3)
        _fill(ax, x, Q[ringmask], RING, lw=0.3)
        ax.plot([0, 0], [0.18, 1.12], color=MUTED, lw=0.5, ls="-.")
        ax.set_xlim(-1.16, 1.16)
        ax.set_ylim(0.04, 1.42)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-1.14, 1.42, f"{st['label']}  {short[st['label']]}".replace("\n", " "), fontsize=8.2, va="top",
                fontweight="bold")
        ax.text(-1.14, 1.27, f"Delta V/R^3 = {st['V']:.3f},  p/mu = {st['p']:.5f}", fontsize=7.6, va="top")
    ax = fig.add_axes([0.685, 0.50, 0.30, 0.42])
    V, p = np.asarray(data["path"]["V"]), np.asarray(data["path"]["p"])
    ax.plot(V, p, color="#2a78d6", lw=1.4)
    for st in states:
        ax.plot(st["V"], st["p"], "o", color=POLE, ms=4.5)
        ax.annotate(st["label"], (st["V"], st["p"]), textcoords="offset points", xytext=(4, 3), fontsize=8.5,
                    fontweight="bold")
    ax.set_xlabel("volume of liquid  Delta V / R^3")
    ax.set_ylabel("pressure  p / mu")
    ax.grid(True, color="#e6e5e1", lw=0.6)
    ax.set_title("the computed pressure-volume path", fontsize=8.5, loc="left")
    fig.text(0.685, 0.33, "Slow filling at controlled volume. The cap is\npressed down (1, 2), holds until the limit\n"
             "volume (3), then snaps at constant volume to\nthe inverted shape (5). State 4 is the transition\n"
             "state between the upright and the inverted\nshape at Delta V/R^3 = 0.70 (Part 2). Computed\n"
             "shapes (4 elements through the thickness),\nmirrored about the axis, all at one scale.",
             fontsize=8, va="top")
    fig.savefig(HERE / "snapshots.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    setup_figure()
    snapshots_figure(_snapshots(recompute="--recompute" in sys.argv))
