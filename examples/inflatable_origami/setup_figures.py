"""The problem as modelled (setup.png) and the computed unit while it is filled (snapshots.png).

    python examples/inflatable_origami/plots.py --setup     # these two figures only (about 10 s)

Both are drawn from the model's own geometry and parameters (model.py, geometry.py, run.py) and from the
stored results (results/run_default.json, results/states_default.npz); the two states between the stored ones
are taken from the volume path, recomputed here (landscape.volume_path, a few seconds). Shapes are shown after a
rigid rotation that puts the axis through the two apices upright (the model holds facet 0 instead; panel d of
setup.png shows that frame).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

import geometry as G  # noqa: E402

INK, MUTED, RED, GREEN = "#0b0b0b", "#52514e", "#c0392b", "#1f6f3f"
TYPE_COLOR = {1: "#7fb2e8", 2: "#f2b06b"}           # triangle 1 and triangle 2 of the design
LIGHT = np.array([-0.3, -0.5, 0.81])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _unit(name="III-C", **kw):
    import model as M
    import run as R
    return M.Unit(R.DESIGNS[name], kappa=kw.get("kappa", R.KAPPA), rho=kw.get("rho", R.RHO),
                  rest=kw.get("rest", R.REST))


def _apices(unit):
    return (0, 1) if unit.design.kind == "III" else (unit.nv - 2, unit.nv - 1)


def upright(unit, X):
    """Rigid rotation of vertex positions X onto the frame of unit.coords (apex axis along z, first boundary
    vertex on +x), by least squares (Kabsch) against the reference shape with the same apex height."""
    i, j = _apices(unit)
    w = 0.5 * np.linalg.norm(X[i] - X[j])
    Y = unit._coords(min(w, unit.design.w_c))
    cX, cY = X.mean(axis=0), Y.mean(axis=0)
    H = (X - cX).T @ (Y - cY)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    Rm = U @ D @ Vt
    return (X - cX) @ Rm + cY


def draw_solid(ax, unit, X, view=(28, -150), box=None, highlight=None, zoom=1.35):
    """The unit as a shaded solid: facets filled (colour by triangle type, lit from one side), edges drawn.
    box = (centre, half-widths) fixes the scale; highlight = facet index outlined in red."""
    polys, colors = [], []
    for f, tri in enumerate(unit.facets):
        P = X[tri]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        n = n / max(np.linalg.norm(n), 1e-300)
        k = 0.5 + 0.5 * abs(float(n @ LIGHT))
        polys.append(P)
        colors.append(tuple(min(1.0, k * c) for c in to_rgb(TYPE_COLOR[int(unit.ftype[f])])))
    ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolors=INK, linewidths=0.8, alpha=1.0))
    if highlight is not None:
        P = X[unit.facets[highlight]]
        ax.plot(*np.r_[P, P[:1]].T, color=RED, lw=2.4)
    if box is None:
        c = 0.5 * (X.max(axis=0) + X.min(axis=0))
        h = 0.5 * (X.max(axis=0) - X.min(axis=0)) + 0.05
        box = (c, h)
    c, h = box
    ax.set_xlim(c[0] - h[0], c[0] + h[0])
    ax.set_ylim(c[1] - h[1], c[1] + h[1])
    ax.set_zlim(c[2] - h[2], c[2] + h[2])
    ax.set_box_aspect(tuple(h), zoom=zoom)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_axis_off()
    return box


# --- setup.png -------------------------------------------------------------------------------------------------

def _panel_block(ax, d):
    """Triangle 2 of III-C to scale (lengths in ||AB(1)||): flat, turned about BC at the largest misfit, and
    deployed (compatible); the misfit Delta as a length."""
    a, b, AB = d.a2, d.b2, d.AB2
    AC = AB * np.sin(b) / np.sin(a + b)
    wc = G.w_compatible(a, b, AB)
    ws = np.linspace(0, wc, 4001)
    Ds = G.incompatibility(a, b, ws, AB)
    k = int(np.argmax(np.abs(Ds)))
    w, D = ws[k], abs(float(Ds[k]))

    def proj(wv):
        axy = G.projected_alpha(a, b, wv, AB)
        return (np.zeros(2), np.array([np.sqrt(AB ** 2 - wv ** 2), 0.0]),
                np.sqrt(AC ** 2 - wv ** 2) * np.array([np.cos(axy), np.sin(axy)]))
    A, B, C = proj(0.0)
    ax.fill(*np.c_[A, B, C], color=TYPE_COLOR[2], alpha=0.55, lw=0)
    ax.plot(*np.c_[A, B, C, A], color=INK, lw=1.5, label="flat (w = 0)")
    A1, B1, C1 = proj(w)
    ax.plot(*np.c_[A1, B1, C1, A1], color=INK, lw=1.0, ls="--", label=f"turned about BC, w = {w:.3f}")
    A2, B2, C2 = proj(wc)
    ax.plot(*np.c_[A2, B2, C2, A2], color=MUTED, lw=1.0, ls=":", label=f"deployed, w = w_c = {wc:.3f}")
    u = np.array([np.cos(a), np.sin(a)])
    ax.plot([0, 1.08 * AC * np.cos(a)], [0, 1.08 * AC * np.sin(a)], color=RED, lw=0.7, ls="-")
    foot = (C1 @ u) * u
    ax.annotate("", xy=foot, xytext=C1, arrowprops=dict(arrowstyle="<->", color=RED, lw=1.5,
                                                         shrinkA=0, shrinkB=0))
    ax.text(-0.04, 0.335, f"Δ = {D:.4f} ‖AB(1)‖ at its largest", color=RED, fontsize=8)
    ax.text(-0.04, 0.27, "red line: the neighbour's edge\n(at angle α from AB)", color=RED, fontsize=7)
    for P, lab, off in ((A, "A", (-0.035, -0.03)), (B, "B", (0.01, -0.035)), (C, "C", (-0.01, 0.015))):
        ax.text(P[0] + off[0], P[1] + off[1], lab, fontsize=9, weight="bold", color=INK)
    ax.text(0.075, 0.018, "α", fontsize=9)
    ax.text(0.47, 0.018, "β", fontsize=9)
    ax.text(0.27, -0.04, f"AB = {AB:.3f}", fontsize=7, color=MUTED, ha="center")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax.set_aspect("equal")
    ax.set_xlim(-0.06, 0.62)
    ax.set_ylim(-0.07, 0.50)
    ax.set_axis_off()
    # the misfit enlarged
    ins = ax.inset_axes([0.64, 0.52, 0.35, 0.44])
    ins.plot(*np.c_[A1, B1, C1, A1], color=INK, lw=1.0, ls="--")
    ins.plot([0, 1.08 * AC * np.cos(a)], [0, 1.08 * AC * np.sin(a)], color=RED, lw=0.8)
    ins.annotate("", xy=foot, xytext=C1, arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3, shrinkA=0,
                                                          shrinkB=0))
    ins.text(*(0.5 * (C1 + foot) + np.array([0.004, 0.0])), "Δ", color=RED, fontsize=9)
    ins.set_xlim(C1[0] - 0.035, C1[0] + 0.035)
    ins.set_ylim(C1[1] - 0.03, C1[1] + 0.03)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_title("near C, enlarged", fontsize=7)
    ax.set_title(f"a. building block: triangle 2 of III-C\n(α = {np.degrees(a):.1f}°, β = {np.degrees(b):.2f}°), "
                 "seen from above; A rises by w\nas it turns about BC; misfit Δ is zero flat and deployed",
                 fontsize=8)


def _panel_flat(ax, unit):
    """III-C folded flat, seen from above: the top layer (its 4 facets; triangle 2 lies on triangle 1)."""
    X = unit.X_flat
    order = sorted([f for f, tri in enumerate(unit.facets) if 0 in tri], key=lambda f: unit.ftype[f])
    for f in order:
        P = X[unit.facets[f]]
        ax.fill(P[:, 0], P[:, 1], color=TYPE_COLOR[int(unit.ftype[f])], alpha=0.95, lw=0)
    for h in unit.hinges:
        ax.plot(X[[h[6], h[7]], 0], X[[h[6], h[7]], 1], color=INK, lw=1.4)
    names = {0: "A", 2: "B", 3: "C(1)", 4: "C(1)'", 5: "C(2)"}
    offs = {0: (-0.08, -0.02), 2: (0.02, -0.02), 3: (0.0, 0.03), 4: (0.0, -0.07), 5: (0.0, 0.025)}
    for v, lab in names.items():
        ax.text(X[v, 0] + offs[v][0], X[v, 1] + offs[v][1], lab, fontsize=8, color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-0.12, 1.08)
    ax.set_ylim(-0.42, 0.42)
    ax.set_axis_off()
    ax.set_title("b. III-C folded flat, seen from above:\n4 facets per layer, two layers; every edge "
                 "is a hinge", fontsize=8)


def _panel_hinge(ax, unit):
    """One hinge: two facets with their own nodes, stretching springs between the two copies of the shared
    edge, a rotational spring about it (gap enlarged, not to scale)."""
    gap = 0.10
    left = np.array([[-gap / 2, 0.0], [-gap / 2, 1.0], [-0.72, 0.42]])
    right = np.array([[gap / 2, 0.0], [gap / 2, 1.0], [0.70, 0.62]])
    for P, col in ((left, TYPE_COLOR[1]), (right, TYPE_COLOR[2])):
        ax.fill(P[:, 0], P[:, 1], color=col, alpha=0.95, lw=0)
        ax.plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]], color=INK, lw=1.2)
        ax.plot(P[:, 0], P[:, 1], "o", color=INK, ms=4)
    for y in np.linspace(0.07, 0.93, 6):
        xs = np.linspace(-gap / 2, gap / 2, 9)
        ax.plot(xs, y + 0.022 * np.array([0, 1, -1, 1, -1, 1, -1, 1, 0]), color=RED, lw=1.1)
    t = np.linspace(-1.2, 1.2, 60)
    ax.plot(0.16 * np.sin(t), 1.08 + 0.05 * np.cos(t), color=GREEN, lw=1.8)
    ax.annotate("", xy=(0.16 * np.sin(1.2), 1.08 + 0.05 * np.cos(1.2)),
                xytext=(0.16 * np.sin(1.0), 1.08 + 0.05 * np.cos(1.0)),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))
    ax.text(0.24, 1.12, "hinge bending, k_b:\n(k_b/2) L (θ − θ0)²", color=GREEN, fontsize=8)
    ax.text(0.74, 0.3, "hinge stretching, k_s:\n(k_s/2) ∫|gap|² ds,\ngap in any\ndirection",
            color=RED, fontsize=8)
    ax.text(-0.95, 0.9, "facets: edge springs\nk_f, (k_f/2) L0 ε²\n(stiff)", color=INK, fontsize=8)
    lines = [f"κ = k_b / (k_s‖AB‖²) = {unit.kappa:g}",
             f"ρ = k_f / (k_s‖AB‖²) = {unit.rho:g}",
             f"rest angle θ0 = θ_flat + rest·(θ_open − θ_flat), rest = {unit.rest:g}",
             f"unknowns: 9 per facet × {unit.nf} facets − 6 held = {unit.n}"]
    for i, ln in enumerate(lines):
        ax.text(-0.95, -0.14 - 0.13 * i, ln, fontsize=8, color=INK)
    ax.set_xlim(-1.0, 1.35)
    ax.set_ylim(-0.66, 1.3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("c. the model at one hinge (gap drawn enlarged, not to scale)", fontsize=8)


def _panel_held(ax, unit, lr):
    """The unit in the model's own frame (facet 0 fixed), the six held degrees of freedom and the control."""
    X = unit.vertices(unit.x_dep)
    ax.computed_zorder = False                     # labels drawn on top of the facets
    box = draw_solid(ax, unit, X, view=(32, -150), highlight=0, zoom=1.2)
    P0 = X[unit.facets[0]]
    for P in P0:
        ax.scatter(*P, color=RED, s=30, depthshade=False, zorder=15)
    e = np.eye(3)
    for v, lab in zip(e, ("x", "y", "z")):
        ax.quiver(*P0[0], *(0.28 * v), color=INK, lw=1.2, arrow_length_ratio=0.25)
        ax.text(*(P0[0] + 0.36 * v), lab, color=INK, fontsize=9, weight="bold", zorder=20,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.text2D(0.0, 0.02, "facet 0 (red), in the model's frame:\n"
              "node 0 at A: x, y, z held\nnode 1 at B: y, z held\nnode 2 at C(1): z held\n"
              "(6 held = the rigid motions)", transform=ax.transAxes, fontsize=7.5, color=RED, va="bottom")
    ax.text2D(0.62, 0.02, "control: water volume V inside,\nprescribed step by step\n"
              "output: pressure p (Lagrange\nmultiplier of the volume)", transform=ax.transAxes, fontsize=7.5,
              color="#1d5fa8", va="bottom")
    Vc = lr["V_c"]
    ax.set_title("d. held and loaded (closed unit, open state)\n"
                 f"landscape coordinate: V / V_c; 0 flat, 1 open, V_c = {Vc:.4f} ‖AB‖³", fontsize=8)
    return box


def fig_setup(r, out: Path, name="III-C"):
    lr = r["land"][name]
    unit = _unit(name, kappa=lr["kappa"], rho=lr["rho"], rest=lr["rest"])
    fig = plt.figure(figsize=(11.0, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], width_ratios=[1.1, 1.0, 1.0])
    _panel_block(fig.add_subplot(gs[0, 0]), unit.design)
    _panel_flat(fig.add_subplot(gs[0, 1]), unit)
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    draw_solid(ax, unit, upright(unit, unit.vertices(unit.x_dep)))
    ax.set_title("closed unit, open (compatible) state:\n8 facets; blue triangle 1, orange triangle 2",
                 fontsize=8)
    _panel_hinge(fig.add_subplot(gs[1, 0]), unit)
    _panel_held(fig.add_subplot(gs[1, 1:], projection="3d"), unit, lr)
    d = unit.design
    fig.suptitle(f"Design III-C as modelled. Lengths in ‖AB‖ of triangle 1; triangle 1: α = {np.degrees(d.a1):.1f}°, "
                 f"β = {np.degrees(d.b1):.1f}°; triangle 2: α = {np.degrees(d.a2):.1f}°, β = {np.degrees(d.b2):.2f}° "
                 "(Eq. 40); κ, ρ, rest: defaults of run.py", fontsize=8.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.08, hspace=0.25)
    fig.savefig(out / "setup.png", dpi=110)
    plt.close(fig)


# --- snapshots.png -------------------------------------------------------------------------------------------

def snapshot_states(r, states, name="III-C"):
    """(label, V/V_c, p, unknowns) at the key moments of filling: flat, largest pressure, transition state,
    deepest suction, open. The volume path is recomputed for the two states that are not stored."""
    import landscape as LS
    lr = r["land"][name]
    unit = _unit(name, kappa=lr["kappa"], rho=lr["rho"], rest=lr["rest"])
    path = LS.volume_path(unit, unit.params())
    Vc = path["V_c"]
    V, p, ok = path["V"] / Vc, path["p"], np.asarray(path["ok"], bool)
    i_dn = [z for z in LS.zero_crossings(path) if z[0] == "down"][0][1]
    i_max = int(np.argmax(np.where(ok[: i_dn + 1], p[: i_dn + 1], -np.inf)))
    sl = np.arange(i_dn, len(p))
    i_min = int(sl[np.argmin(np.where(ok[sl] & (V[sl] < 1.0), p[sl], np.inf))])
    return unit, [("1 flat", 0.0, 0.0, path["X"][0]),
                  ("2 largest pressure", V[i_max], p[i_max], path["X"][i_max]),
                  ("3 transition state", lr["ts"]["V"] / Vc, 0.0, states[f"{name}_xts"]),
                  ("4 deepest suction", V[i_min], p[i_min], path["X"][i_min]),
                  ("5 open", lr["states"]["expanded"]["V"] / Vc, 0.0, states[f"{name}_xe"])]


def fig_snapshots(r, states, out: Path, name="III-C"):
    lr = r["land"][name]
    unit, snaps = snapshot_states(r, states, name)
    Xs = [upright(unit, unit.vertices(x)) for *_, x in snaps]
    allX = np.vstack(Xs)
    box = (0.5 * (allX.max(axis=0) + allX.min(axis=0)), 0.5 * (allX.max(axis=0) - allX.min(axis=0)) + 0.03)
    fig = plt.figure(figsize=(11.0, 6.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 0.95])
    for k, ((lab, v, p, _), X) in enumerate(zip(snaps, Xs)):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        draw_solid(ax, unit, X, box=box, zoom=1.25)
        ax.set_title(f"{lab}\nV/V_c = {v:.2f}, p = {1e3 * p:+.2f}e-3", fontsize=8)
    P = lr["path"]
    Vc = lr["V_c"]
    V, E, p = np.asarray(P["V"]) / Vc, np.asarray(P["E"]), np.asarray(P["p"])
    ok = np.asarray(P["ok"], bool) & (V <= 1.02)
    axE = fig.add_subplot(gs[1, :2])
    axP = fig.add_subplot(gs[1, 2:4])
    axE.plot(V[ok], 1e5 * E[ok], color="#2a78d6")
    axP.plot(V[ok], 1e3 * p[ok], color="#2a78d6")
    axP.axhline(0, color=MUTED, lw=0.8)
    for lab, v, pp, _ in snaps:
        e = float(np.interp(v, V[ok], E[ok]))
        if lab.startswith("3"):
            e = lr["ts"]["E"]
        if lab.startswith("5"):
            e = lr["states"]["expanded"]["E"]
        num = lab.split()[0]
        for axx, yy in ((axE, 1e5 * e), (axP, 1e3 * pp)):
            axx.plot([v], [yy], "o", color=INK, ms=5)
            axx.annotate(num, (v, yy), xytext=(4, 5), textcoords="offset points", fontsize=9)
    axE.set_xlabel("water volume inside, V / V_c")
    axE.set_ylabel("elastic energy (×10⁻⁵ k_s‖AB‖³)")
    axP.set_xlabel("water volume inside, V / V_c")
    axP.set_ylabel("pressure (×10⁻³ k_s)")
    for a_ in (axE, axP):
        a_.grid(True, color="#e4e3df", lw=0.6)
        a_.spines["top"].set_visible(False)
        a_.spines["right"].set_visible(False)
    axT = fig.add_subplot(gs[1, 4])
    axT.set_axis_off()
    axT.text(0.0, 1.0, "Design III-C; κ = 1e-6, ρ = 1e3,\nrest = 0; volume prescribed.\n\n"
             "1, 2, 4: minimum energy at\nthat volume (volume path);\n3: the saddle (transition state);\n"
             "5: the open stable state.\n\nOne viewpoint and one scale;\nshapes turned upright (rigid\n"
             "rotation; the model holds\nfacet 0).", fontsize=8, va="top", color=INK)
    fig.suptitle("The computed III-C unit while water is pumped in; the same states are marked on the curves",
                 fontsize=9)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.08, wspace=0.28, hspace=0.12)
    fig.savefig(out / "snapshots.png", dpi=110)
    plt.close(fig)


def make(here: Path, r=None, states=None):
    import json
    if r is None:
        r = json.loads((here / "results" / "run_default.json").read_text())
    if states is None:
        states = dict(np.load(here / "results" / "states_default.npz"))
    fig_setup(r, here)
    fig_snapshots(r, states, here)
