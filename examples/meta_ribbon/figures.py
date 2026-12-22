"""Figures of the meta-ribbon example (matplotlib; written next to this file).

    python figures.py

Every figure is drawn from the files in results/ alone: the curves from the studies' JSON files, the shapes from
results/figure_states.npz (written by studies/figure_states.py from the full states, which are not part of the
repository).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
RES = HERE / "results"

# colours (one hue per role, used the same way in every figure)
C_STABLE = "#1f5aa6"       # stable branches
C_OTHER = "#c0392b"        # the second stable branch
C_TS = "#7f7f7f"           # transition states / unstable
C_PAPER = "#e08a1e"        # values read from the paper's figures


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def figure_states():
    """The shapes drawn in setup.png, snapshots.png and demo.png (node positions, single precision)."""
    p = RES / "figure_states.npz"
    if not p.exists():
        raise SystemExit("results/figure_states.npz is missing: run studies/figure_states.py (it needs the full states "
                         "of the studies)")
    return np.load(p)


def shaded(ax, R, X, color="#1f5aa6", view=(25, -60), title=None, scale=None, centre=None, zoom=1.0):
    """The strip as a lit surface: the real triangles filled, each shaded by the angle between its normal and a light
    from the upper left (both faces lit), on equal axes; ``scale`` (half-width of the box) and ``centre`` let panels
    share one scale."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import matplotlib.colors as mc
    X = np.asarray(X)
    P = X[R.mesh.triangles[R.real]]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    light = np.array([-0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    lam = np.abs(n @ light)
    shade = 0.35 + 0.65 * lam ** 0.8
    base = np.array(mc.to_rgb(color))
    cols = np.clip(base[None, :] * shade[:, None] + 0.25 * (1 - shade[:, None]) * 0.2, 0, 1)
    ax.add_collection3d(Poly3DCollection(P, facecolors=cols, edgecolors=cols * 0.85, linewidths=0.15))
    c = X[R.centre].mean(axis=0) if centre is None else centre
    r = (np.max(np.abs(X[R.centre] - c)) * 1.08) if scale is None else scale
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.view_init(*view)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=8)


def _ring(kind, N):
    sys.path.insert(0, str(HERE))
    from ring import Ring
    return Ring(kind, N, start="flat" if kind == "creases" else "band")


def _segments(lam, E, index):
    """Split a branch into runs of equal index: [(lam_deg, E, index), ...]."""
    lam, E, index = np.rad2deg(np.asarray(lam)), np.asarray(E), np.asarray(index)
    out, start = [], 0
    for k in range(1, len(lam) + 1):
        if k == len(lam) or index[k] != index[start]:
            stop = min(k + 1, len(lam))
            out.append((lam[start:stop], E[start:stop], int(index[start])))
            start = k
    return out


def plot_branch(ax, br, color, label=None, lw=1.8):
    first = True
    for lam, E, idx in _segments(br["lam"], br["E"], br["index"]):
        ax.plot(lam, E, color=color if idx == 0 else C_TS, ls="-" if idx == 0 else "--", lw=lw if idx == 0 else 1.2,
                label=label if (first and idx == 0) else None)
        first = first and idx != 0


def paper_points(ax, key, xkey="phi", label=None, marker="o"):
    import tomllib
    e = tomllib.loads((HERE / "expected.toml").read_text())["expected"].get(key)
    if e:
        ax.plot(e[xkey], e["value"], marker, mfc="none", mec=C_PAPER, ms=6, mew=1.4, ls="none", label=label)


def interp_on(lam_from, E_from, lam_to):
    o = np.argsort(lam_from)
    return np.interp(lam_to, np.asarray(lam_from)[o], np.asarray(E_from)[o], left=np.nan, right=np.nan)


def _landscape():
    sys.path.insert(0, str(HERE))
    import run
    res = {n: run.load(n) for n in run.RESULT_NAMES}
    return run.crease_landscape(res), res


def fig_creases(name="creases_N8.png", N=8):
    """Energy against crease angle: the unfolded and folded families (stable parts), the transition states, the
    paper's readings; and the barriers both ways."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cl, res = _landscape()
    if not cl:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    ax.plot(cl["unfolded"]["phi"], cl["unfolded"]["E"], "-", color=C_STABLE, lw=2, label="unfolded ring (stable)")
    ax.plot(cl["folded"]["phi"], cl["folded"]["E"], "-", color=C_OTHER, lw=2, label="folded star (stable)")
    if "ts" in cl:
        ax.plot(cl["ts"]["phi"], cl["ts"]["E"], "--", color="k", lw=1.4, label="transition states (index 1)")
    if "fold" in cl:
        f = cl["fold"]["phi"]
        ax.annotate("", xy=(f, 2.0), xytext=(f, 45.5), arrowprops=dict(arrowstyle="->", color=C_STABLE, lw=1.2))
    fe = cl.get("folded_end")
    if "ts" in cl:
        lo = min(cl["ts"]["phi"])
        Eb = np.interp(lo, cl["folded"]["phi"], cl["folded"]["E"])
        ax.annotate("", xy=(lo, np.interp(lo, cl["unfolded"]["phi"], cl["unfolded"]["E"]) + 0.5), xytext=(lo, Eb - 1),
                    arrowprops=dict(arrowstyle="->", color=C_OTHER, lw=1.2))
    paper_points(ax, "figS4_unfolded", label="paper, Fig. S4 (read)")
    paper_points(ax, "figS4_folded")
    paper_points(ax, "figS4_unstable", marker="s")
    ax.set_xlabel("crease angle phi (deg)")
    ax.set_ylabel("energy E (l / GJ)")
    ax.set_xlim(0, 165)
    ax.set_ylim(0, 80)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.set_title(f"{N} creases: two families of stable shapes and the hill between them", fontsize=10)
    ax = axs[1]
    if "ts" in cl:
        t = np.asarray(cl["ts"]["phi"])
        ax.plot(t, cl["barrier_unfolded_to_folded"], "-", color=C_STABLE, label="unfolded -> folded")
        ax.plot(t, cl["barrier_folded_to_unfolded"], "-", color=C_OTHER, label="folded -> unfolded")
        ax.set_xlabel("crease angle phi (deg)")
        ax.set_ylabel("barrier (l / GJ)")
        ax.set_xlim(15, 125)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, frameon=False)
        ax.set_title("barriers (zero at the ends of the bistable interval)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=130)
    plt.close(fig)
    return HERE / name


def fig_kinks(name="kinks_N8.png"):
    """Energy against kink angle, 8 kinks: the dome side (sweep from the band), the saddle with its peaks at side
    midpoints (stable) and with its peaks at kinks (index 1: the transition state for rolling the saddle by one
    side), the paper's readings; right: the barrier between the two orientations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sw, kb, ks = load("sweep_kinks_N8"), load("kink_branch_N8"), load("kink_branch_N8_sides")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    if sw:
        rec = [r for r in sw["records"] if r["psi"] < np.deg2rad(45.0)]
        ax.plot([np.rad2deg(r["psi"]) for r in rec], [r["E"] for r in rec], "-", color=C_STABLE, lw=2,
                label="stable: dome (from the band)")
    st = (ks or {}).get("one_turn", {}).get("branches", {}).get("mode2")
    cont = (load("kink_branch_N8_sides_cont") or {}).get("branch")
    if st and cont:                                  # the same branch, continued from its last point
        st = {key: list(st[key]) + list(cont[key][1:]) for key in ("lam", "E", "index")}
    ts = (kb or {}).get("one_turn", {}).get("branches", {}).get("mode0")
    if st:
        for lam, E, idx in _segments(st["lam"], st["E"], st["index"]):
            ax.plot(lam, E, "-" if idx == 0 else ":", color=C_OTHER, lw=2)
        ax.plot([], [], "-", color=C_OTHER, lw=2, label="stable: saddle, peaks at side midpoints")
    if ts:
        for lam, E, idx in _segments(ts["lam"], ts["E"], ts["index"]):
            ax.plot(lam, E, "--", color=C_TS, lw=1.3)
        ax.plot([], [], "--", color=C_TS, label="saddle, peaks at kinks (index 1)")
    paper_points(ax, "figS3_kinks", xkey="psi", label="paper, Fig. S3 (read)")
    paper_points(ax, "fig2F_kinks", xkey="psi", label="paper, Fig. 2F (read)", marker="^")
    ax.set_xlabel("kink angle psi (deg)")
    ax.set_ylabel("energy E (l / GJ)")
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 20)
    ax.legend(fontsize=8, frameon=False, loc="lower center")
    ax.set_title("8 kinks: one stable family, no jump", fontsize=10)
    ax = axs[1]
    if st and ts:
        l0, E0 = np.rad2deg(np.asarray(ts["lam"])), np.asarray(ts["E"])
        l1, E1 = np.rad2deg(np.asarray(st["lam"])), np.asarray(st["E"])
        grid = np.linspace(max(l0.min(), l1.min()) + 0.5, min(l0.max(), l1.max()) - 0.5, 200)
        dE = interp_on(l0, E0, grid) - interp_on(l1, E1, grid)
        ax.plot(grid, dE, "-", color="k")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_xlabel("kink angle psi (deg)")
        ax.set_ylabel("barrier E(peaks at kinks) - E(peaks at sides)")
        ax.set_title("rolling the saddle by one side", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=130)
    plt.close(fig)
    return HERE / name


def fig_cuts(name="cuts_N8.png"):
    """The four cuts of Fig. 4: every branch found by continuation (solid: index 0; dashed: unstable), the folds
    (crosses) and the paper's readings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = (("phi60", "phi = 60 deg (Fig. 4B)", "psi", "fig4B_phi60"),
             ("phi120", "phi = 120 deg (Fig. 4C)", "psi", "fig4C_phi120"),
             ("psi60", "psi = 60 deg (Fig. 4D)", "phi", "fig4D_psi60"),
             ("psi120", "psi = 120 deg (Fig. 4E)", "phi", "fig4E_psi120"))
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (key, title, ctl, pkey) in zip(axs, specs):
        c = load(f"cut_{key}")
        if c:
            for nm, brs in c["branches"].items():
                if not (isinstance(brs, dict) and "segments" in brs):
                    continue                       # the start at psi = 0 (followed in phi), not on the cut
                for seg in brs["segments"]:
                    if "lam" in seg:
                        plot_branch(ax, seg, C_STABLE)
                        for f in seg.get("folds", []):
                            ax.plot(np.rad2deg(f["lam"]), f.get("energy", np.nan), "x", color="k", ms=6)
        if not c:
            ax.text(0.5, 0.92, "not computed (paper's readings only)", transform=ax.transAxes, ha="center",
                    fontsize=8)
        sw = load(f"cut_{key}_sweep")
        if sw:
            rec = [q for q in sw["records"] if q["converged"] and q["index"] == 0]
            ax.plot([np.rad2deg(q[ctl]) for q in rec], [q["E"] for q in rec], "-", color=C_STABLE, lw=1.8)
            lost = [q for q in sw["records"] if not (q["converged"] and q["index"] == 0)]
            if lost:
                ax.axvline(np.rad2deg(lost[0][ctl]), color="k", lw=0.8, ls=":")
        paper_points(ax, pkey, xkey=ctl, label="paper (read)")
        ax.set_xlabel(("kink angle psi" if ctl == "psi" else "crease angle phi") + " (deg)")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 160)
        top = {"phi60": 30, "phi120": 60, "psi60": 45, "psi120": 24}[key]
        ax.set_ylim(0, top)
    axs[0].set_ylabel("energy E (l / GJ)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=120)
    plt.close(fig)
    return HERE / name


def fig_switch(kind, name=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sw = load({"kinks": "switch_kinks_N8_A", "creases": "switch_creases_N8_folds"}[kind])
    if not sw:
        return None
    p = sw["path"]
    d, E, F, idx = (np.asarray(p[k]) for k in ("d", "E", "F", "index"))
    E0 = min(z["E_free"] for z in sw["zeros"] if z["index"] == 0)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].plot(d, E - E0, "-", color=C_STABLE, lw=1.2)
    for z in sw["zeros"]:
        axs[0].plot(z["d"], z["E_free"] - E0, "o" if z["index"] == 0 else "s",
                    color=C_STABLE if z["index"] == 0 else "k", ms=6)
    for e_ in sw.get("ends", []):                    # where d turns round (refined on the free ring if a minimum)
        axs[0].plot(e_["d"], e_["E_path"] - E0, "^", color="#888", ms=6)
    import tomllib
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    e = exp.get(f"fig6_{kind}_barrier")
    if e:
        axs[0].axhline(e["value"], color=C_PAPER, ls="--", lw=1.2, label="paper's barrier (Fig. 6, read)")
    ed = exp.get(f"fig6_{kind}_d")
    if ed:
        for j, v in enumerate(ed["value"]):
            for sgn in (-1, 1):
                axs[0].axvline(sgn * v, color=C_PAPER, ls=":", lw=1.0,
                               label="paper's d of the transition state and of the next copy" if j + sgn == 1 else None)
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].set_xlabel("held displacement d (l)")
    axs[0].set_ylabel("E - E(stable saddle)")
    axs[1].plot(d, F, "-", color=C_STABLE)
    axs[1].axhline(0, color="#999", lw=0.8)
    axs[1].set_xlabel("held displacement d (l)")
    axs[1].set_ylabel("force F = dE/dd (GJ / l^2)")
    what = "8 kinks, psi = 80 deg" if kind == "kinks" else "8 creases, phi = 80 deg"
    fig.suptitle(f"{what}: held path (circles: minima, squares: transition states of the free ring; triangles: d "
                 "turns round)", fontsize=9)
    fig.tight_layout()
    name = name or f"switch_{kind}_N8.png"
    fig.savefig(HERE / name, dpi=130)
    plt.close(fig)
    return HERE / name


def fig_demo(name="demo.png"):
    """The main figure of DEMO.md: the creased ring (8 creases) at four moments, and its energy against the crease
    angle with the two families of stable shapes, the transition states and the two jumps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cl, res = _landscape()
    if not cl:
        return None
    R = _ring("creases", 8)
    fs = figure_states()
    fig = plt.figure(figsize=(12, 8.4))
    # the open loop at 80 deg, the end of its family, the transition state near 80 deg, the folded star near 80 deg
    shots = [(2, C_STABLE, "open loop"), (3, C_STABLE, "end of the open family"), (4, "#555555", "transition state"),
             (5, C_OTHER, "folded star")]
    for k, (j, col, title) in enumerate(shots):
        ax = fig.add_subplot(2, 4, k + 1, projection="3d")
        shaded(ax, R, fs["creases_X"][j].astype(float), color=col, view=(28, -60), zoom=1.6,
               title=f"{title}, {fs['creases_angle'][j]:.0f} deg")
    ax = fig.add_subplot(2, 1, 2)
    ax.plot(cl["unfolded"]["phi"], cl["unfolded"]["E"], "-", color=C_STABLE, lw=2.4, label="open loop (stable)")
    ax.plot(cl["folded"]["phi"], cl["folded"]["E"], "-", color=C_OTHER, lw=2.4, label="folded star (stable)")
    if "ts" in cl:
        ax.plot(cl["ts"]["phi"], cl["ts"]["E"], "--", color="k", lw=1.6, label="top of the hill between them")
        lo, hi = min(cl["ts"]["phi"]), cl["fold"]["phi"]
        ax.axvspan(lo, hi, color="#dddddd", alpha=0.5, lw=0)
        ax.text(0.5 * (lo + hi), 76, "both shapes can rest here", ha="center", fontsize=9)
        ax.annotate("snap when the angle\nis raised", xy=(hi, 3), xytext=(hi + 4, 30), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color=C_STABLE))
        ax.annotate("snap back when the\nangle is lowered", xy=(lo, 9), xytext=(lo - 18, 45), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color=C_OTHER))
    ax.set_xlabel("crease angle (degrees)")
    ax.set_ylabel("elastic energy (l / GJ)")
    ax.set_xlim(0, 165)
    ax.set_ylim(0, 82)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=120)
    plt.close(fig)
    return HERE / name


def _draw_layout(ax, R, lay, tris, real, lw_real=0.3, lw_ghost=0.3, col_real="#1f5aa6", col_ghost="#bbbbbb",
                 fill=True):
    from matplotlib.collections import PolyCollection
    P = lay[tris][:, :, :2]
    if fill:
        ax.add_collection(PolyCollection(P[real], facecolors="#dce6f4", edgecolors=col_real, linewidths=lw_real))
        ax.add_collection(PolyCollection(P[~real], facecolors="#f2f2f2", edgecolors=col_ghost, linewidths=lw_ghost))
    else:
        ax.add_collection(PolyCollection(P[real], facecolors="#1f5aa6", edgecolors="none"))


def fig_setup(name="setup.png"):
    """The problem as it is modelled, drawn from the model's own geometry: the flat layouts that give the rest shape
    (polygon strip with kinks, annulus with creases), how the strip is closed, the mesh at its real size with the
    ghost rows, how a crease is imposed, the three point constraints, the parameters, and the held and moved points
    of the prescribed path of Fig. 6."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE))
    from ring import Ring
    Rk, Rc = Ring("kinks", 8, start="band"), Ring("creases", 8, start="flat")
    g = Rk.grid
    psi = np.deg2rad(40.0)
    lay = np.asarray(Rk._layout(psi, np))
    fig = plt.figure(figsize=(15, 10))
    # (a) the open flat layout of the kinked strip
    ax = fig.add_subplot(2, 3, 1)
    _draw_layout(ax, Rk, lay, g.tris, Rk.real, fill=False)
    c0 = lay[(g.row == g.n_w // 2)]
    u_mid = g.u[(g.row == g.n_w // 2)]
    o = np.argsort(u_mid)
    ax.plot(c0[o, 0], c0[o, 1], "-", color="#1f5aa6", lw=1.0)
    end0, end1 = c0[o][0], c0[o][-1]
    ax.annotate("", xy=end0[:2], xytext=end1[:2], arrowprops=dict(arrowstyle="<->", color="k", lw=0.8, ls="--"))
    ax.text(0.5 * (end0[0] + end1[0]), 0.5 * (end0[1] + end1[1]) - 0.02, "the two ends are glued:\nthe ring is closed",
            ha="center", va="top", fontsize=8)
    k1 = int(np.argmin(np.abs(u_mid[o] - g.M)))
    ax.plot(*c0[o][k1][:2], "o", color="k", ms=4)
    ax.annotate(f"kink psi = {np.rad2deg(psi):.0f} deg\n(turn of the strip in its plane)", xy=c0[o][k1][:2],
                xytext=(c0[o][k1][0] - 0.05, c0[o][k1][1] + 0.1), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_title("(a) kinked strip: the open flat layout that gives the rest\nshape (8 straight sides, total length l = 1; "
                 "here psi = 40 deg)", fontsize=9)
    ax.set_xlabel("x / l", fontsize=8)
    ax.tick_params(labelsize=7)
    # (b) one corner at real size, with the mesh and the ghost rows
    ax = fig.add_subplot(2, 3, 2)
    corner = lay[(g.u == g.M) & (g.row == g.n_w // 2)][0]
    sel = np.abs(g.u[g.tris].mean(axis=1) - g.M) < 6
    _draw_layout(ax, Rk, lay, g.tris[sel], Rk.real[sel], lw_real=0.6, lw_ghost=0.5)
    seam = g.seams[1]
    P = np.asarray(Rk.full(Rk.x_of(Rk.X_band)))          # not used for the drawing; the seam is drawn on the layout
    sp_ = lay[[k for k in range(len(g.u)) if abs(g.u[k] - g.M) < 1e-9]]
    sp_ = sp_[np.argsort(np.hypot(sp_[:, 0] - corner[0], sp_[:, 1] - corner[1]))]
    pts = lay[(np.abs(g.u - g.M) < 1e-9)]
    order = np.argsort(pts[:, 1] if np.ptp(pts[:, 1]) > np.ptp(pts[:, 0]) else pts[:, 0])
    ax.plot(pts[order, 0], pts[order, 1], "-", color="#c0392b", lw=1.6)
    ax.text(pts[order][-1, 0], pts[order][-1, 1], "  seam on the bisector\n  (mitred corner)", color="#c0392b",
            fontsize=7.5, va="bottom")
    ax.set_aspect("equal")
    ax.autoscale_view()
    w = Rk.w
    ax.set_title(f"(b) one corner at its real size: two rows of near-equilateral\ntriangles across the width w = l/100; "
                 f"grey: ghost rows (modulus 1e-6)", fontsize=9)
    ax.set_xlabel("x / l", fontsize=8)
    ax.tick_params(labelsize=7)
    # (c) the creased annulus: layout, crease lines, three point constraints
    ax = fig.add_subplot(2, 3, 3)
    gc = Rc.grid
    lay_c = np.asarray(Rc._layout(0.0, np))
    _draw_layout(ax, Rc, lay_c, gc.tris, Rc.real, fill=False)
    for k in range(Rc.N):
        pts = lay_c[np.abs(gc.u - k * gc.M) < 1e-9]
        ax.plot(pts[:, 0], pts[:, 1], "-", color="#c0392b", lw=2.0)
        r0 = np.hypot(*pts[0, :2])
        ang = np.arctan2(pts[0, 1], pts[0, 0])
        ax.text(1.18 * r0 * np.cos(ang), 1.18 * r0 * np.sin(ang), f"{k}", fontsize=7, ha="center", va="center",
                color="#c0392b")
    Xf = Rc.X_flat
    p_, q_, r_ = Rc.constrained
    for node, mk, lab in ((p_, "^", "fixed (x, y, z)"), (q_, "s", "y, z fixed"), (r_, "D", "z fixed")):
        ax.plot(Xf[node, 0], Xf[node, 1], mk, color="k", ms=7, mfc="#f1c40f")
        ax.annotate(lab, Xf[node, :2], textcoords="offset points", xytext=(6, -10), fontsize=7.5)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xlim(-0.24, 0.24)
    ax.set_ylim(-0.24, 0.24)
    ax.set_title("(c) creased ring: the flat annulus with 8 crease lines (red);\nheld only by three points that remove "
                 "the rigid motions", fontsize=9)
    ax.tick_params(labelsize=7)
    # (d) a crease: the hinges of the crease line, their rest angle
    ax = fig.add_subplot(2, 3, 4)
    sel = np.abs(gc.u[gc.tris].mean(axis=1) - gc.M) < 4
    _draw_layout(ax, Rc, lay_c, gc.tris[sel], Rc.real[sel], lw_real=0.6, lw_ghost=0.5)
    pts = lay_c[np.abs(gc.u - gc.M) < 1e-9]
    ax.plot(pts[:, 0], pts[:, 1], "-", color="#c0392b", lw=2.2)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_title("(d) a crease: the hinges along the crease line (red) get the rest\ndihedral angle phi, held by a stiff "
                 "penalty (100 x the hinge stiffness)", fontsize=9)
    ax.tick_params(labelsize=7)
    ins = ax.inset_axes([0.6, 0.58, 0.38, 0.38])
    ins.plot([-1, 0], [0, 0], "-", color="#1f5aa6", lw=3)
    a = np.deg2rad(40.0)
    ins.plot([0, np.cos(a)], [0, np.sin(a)], "-", color="#1f5aa6", lw=3)
    ins.plot([0], [0], "o", color="#c0392b", ms=6)
    th = np.linspace(0, a, 20)
    ins.plot(0.45 * np.cos(th), 0.45 * np.sin(th), "-", color="k", lw=0.8)
    ins.text(0.55, 0.12, "phi", fontsize=8)
    ins.text(-1.0, -0.35, "side view (not to scale)", fontsize=6.5)
    ins.set_xlim(-1.1, 1.0)
    ins.set_ylim(-0.5, 0.9)
    ins.set_aspect("equal")
    ins.axis("off")
    # (e) the held path of Fig. 6: kinked and creased ring with held (blue) and sliding (red) points
    fs = figure_states()
    for col_i, (R, fam, key, blue, red, at) in enumerate(((Rk, "kinks", "setup_kinks_X", (2, 6), (4, 0), "sides"),
                                                         (Rc, "creases", "setup_creases_X", (0, 4), (2, 6), "folds"))):
        ax = fig.add_subplot(2, 3, 5 + col_i, projection="3d")
        X = fs[key].astype(float)
        shaded(ax, R, X, color="#7fa7d6", view=(35, -60), zoom=1.5)
        from switching import fold_points, side_midpoints
        pick = (lambda ks: side_midpoints(R, ks)) if at == "sides" else (lambda ks: [fold_points(R)[k] for k in ks])
        B, Rd = pick(blue), pick(red)
        ax.scatter(X[B, 0], X[B, 1], X[B, 2], s=40, marker="s", color="#1f3fbf", depthshade=False)
        ax.scatter(X[Rd, 0], X[Rd, 1], X[Rd, 2], s=40, marker="o", color="#c0392b", depthshade=False)
        ax.plot(X[Rd, 0], X[Rd, 1], X[Rd, 2], "--", color="#c0392b", lw=1.0)
        for b in B:
            ax.quiver(X[b, 0], X[b, 1], X[b, 2], 0, 0, 0.05, color="#1f3fbf", arrow_length_ratio=0.3, lw=1.2)
        where = "side midpoints" if at == "sides" else "creases"
        what = "8 kinks, psi = 80 deg" if fam == "kinks" else "8 creases, phi = 80 deg"
        ax.set_title(f"({'e' if col_i == 0 else 'f'}) Fig. 6, {what}: blue {where} moved to height d,\nred "
                     f"{where} slide on the dashed line (stable saddle shown)", fontsize=9)
    txt = ("model: Gingold discrete shell, 2682 unknowns (node positions)\n"
           f"l = 1, w = l/100, t = w/20, Poisson's ratio 0.373, E such that GJ = 1\n"
           "narrow-strip stiffness ratios: a = EI1/GJ = 274.6 (shell, two rows: 413),\n"
           "b = EI2/GJ = 0.6866 (paper: a = 274.66, b = 0.69)\n"
           "controls: the kink angle psi (rest shape of the corners) and the crease\n"
           "angle phi (rest angle of the crease hinges): the horizontal axes of the\n"
           "energy curves; for Fig. 6 the displacement d of the blue points")
    fig.text(0.02, 0.005, txt, fontsize=8.5, family="monospace", va="bottom")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(HERE / name, dpi=100)
    plt.close(fig)
    return HERE / name


def snapshot_states():
    """The computed states shown in snapshots.png, from results/figure_states.npz: {family: [(label, angle, E, index,
    X)]} with the two rings."""
    fs = figure_states()
    out = {fam: [(str(lab), float(ang), float(E), int(idx), X.astype(float)) for lab, ang, E, idx, X in
                 zip(fs[f"{fam}_label"], fs[f"{fam}_angle"], fs[f"{fam}_E"], fs[f"{fam}_index"], fs[f"{fam}_X"])]
           for fam in ("creases", "kinks")}
    return out, _ring("creases", 8), _ring("kinks", 8)


def fig_snapshots(name="snapshots.png"):
    """Computed shapes along the crease fold (8 creases) and the kink fold (8 kinks), each as a lit surface from one
    viewpoint and from above, labelled with angle, energy and index, and marked on the energy curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    states, Rc, Rk = snapshot_states()
    cl, _ = _landscape()
    fig = plt.figure(figsize=(18, 11.5))
    gs = GridSpec(4, 10, figure=fig, width_ratios=[1] * 8 + [1.5, 1.5], hspace=0.25, wspace=0.0)
    for fam, R, row0, col in (("creases", Rc, 0, C_STABLE), ("kinks", Rk, 2, C_OTHER)):
        st = states[fam]
        scale = max(np.max(np.abs(X[R.centre] - X[R.centre].mean(axis=0))) for *_, X in st) * 1.05
        for j, (label, ang, E, idx, X) in enumerate(st):
            c = X[R.centre].mean(axis=0)
            colr = C_TS if idx > 0 else col
            ax = fig.add_subplot(gs[row0, j], projection="3d")
            shaded(ax, R, X, color=colr, view=(28, -60), scale=scale, centre=c, zoom=1.7)
            ax.set_title(f"({j + 1}) {label}\n{'phi' if fam == 'creases' else 'psi'} = {ang:.1f} deg\nE = {E:.2f}, "
                         f"index {idx}", fontsize=8, pad=-2)
            ax = fig.add_subplot(gs[row0 + 1, j], projection="3d")
            shaded(ax, R, X, color=colr, view=(90, -90), scale=scale, centre=c, zoom=1.7)
        ax = fig.add_subplot(gs[row0:row0 + 2, 8:10])
        if fam == "creases" and cl:
            ax.plot(cl["unfolded"]["phi"], cl["unfolded"]["E"], "-", color=C_STABLE, lw=2, label="open loop")
            ax.plot(cl["folded"]["phi"], cl["folded"]["E"], "-", color=C_OTHER, lw=2, label="folded star")
            ax.plot(cl["ts"]["phi"], cl["ts"]["E"], "--", color=C_TS, lw=1.4, label="transition states")
            ax.set_xlabel("crease angle phi (deg)", fontsize=8)
            ax.set_ylim(0, 80)
        elif fam == "kinks":
            kl = load("kink_branch_N8_sides")
            sw = load("sweep_kinks_N8")
            rec = [q for q in sw["records"] if q["psi"] < np.deg2rad(45.0)]
            ax.plot([np.rad2deg(q["psi"]) for q in rec], [q["E"] for q in rec], "-", color=C_STABLE, lw=2, label="dome")
            m2 = kl["one_turn"]["branches"]["mode2"]
            cont = load("kink_branch_N8_sides_cont")["branch"]
            ax.plot(np.rad2deg(list(m2["lam"]) + list(cont["lam"][1:])), list(m2["E"]) + list(cont["E"][1:]), "-",
                    color=C_OTHER, lw=2, label="saddle, peaks at sides (stable)")
            m0 = load("kink_branch_N8")["one_turn"]["branches"]["mode0"]
            ax.plot(np.rad2deg(m0["lam"]), m0["E"], "--", color=C_TS, lw=1.2, label="saddle, peaks at kinks (index 1)")
            ax.set_xlabel("kink angle psi (deg)", fontsize=8)
            ax.set_ylim(0, 20)
        for j, (label, ang, E, idx, X) in enumerate(st):
            ax.plot(ang, E, "o" if idx == 0 else "s", ms=7, mfc="white", mec="k", zorder=5)
            ax.annotate(str(j + 1), (ang, E), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlim(0, 165)
        ax.set_ylabel("E (l / GJ)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.text(0.97, 0.97, "8 creases" if fam == "creases" else "8 kinks", transform=ax.transAxes, ha="right",
                va="top", fontsize=9)
    fig.text(0.005, 0.73, "8 creases (side view, top view)", fontsize=10, rotation=90, va="center")
    fig.text(0.005, 0.27, "8 kinks (side view, top view)", fontsize=10, rotation=90, va="center")
    fig.savefig(HERE / name, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return HERE / name


def main():
    missing = []
    jobs = [(f.__name__, f) for f in (fig_setup, fig_snapshots, fig_creases, fig_demo, fig_kinks, fig_cuts)]
    jobs += [(f"fig_switch {kind}", lambda kind=kind: fig_switch(kind)) for kind in ("kinks", "creases")]
    for name, f in jobs:
        out = f()
        if out:
            print("wrote", Path(out).name)
        else:
            missing.append(name)
    if missing:
        raise SystemExit(f"not drawn (results missing): {', '.join(missing)}")


if __name__ == "__main__":
    main()
