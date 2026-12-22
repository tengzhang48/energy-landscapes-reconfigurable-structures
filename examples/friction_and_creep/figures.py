"""Figures of the friction-and-creep example.

    python examples/friction_and_creep/figures.py    # setup.png and snapshots.png only (about 15 s)
    python examples/friction_and_creep/run.py --plot # all five figures, after the full run
"""
from __future__ import annotations

import math
import tomllib

import numpy as np

import creep_truss as C
import frictional_strip as S

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def _style(plt):
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlesize": 9, "axes.titlelocation": "left"})


def _creep_stages(base):
    tr = C.Truss(base["lam"], base["beta"], base["De"])
    V0 = tr.V_after_hold(base["Xind"], base["Tind"])
    Vf = tr.V_fold()
    return tr, [("at release", V0, BLUE), ("internal variable half-way", 0.5 * (V0 + Vf), AQUA),
                ("when the well disappears", Vf, ORANGE)]


def plot_creep(r, folder, plt):
    A = r["A"]
    base = A["base"]["params"]
    tr, stages = _creep_stages(base)
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))
    # (a) the frozen landscape at release, full range
    a = ax[0, 0]
    X = np.linspace(-0.4, 2.15, 600)
    V0 = stages[0][1]
    a.plot(X, tr.energy(X, V0), color=BLUE, lw=2, label="internal variable frozen at its release value")
    a.plot(X, tr.energy(X, 0.0), color=MUTED, lw=1, ls="--", label="before the hold (unrelaxed)")
    for s in tr.stationary(V0):
        a.plot(s["X"], s["U"], "o", ms=7, mfc=BLUE if s["index"] == 0 else "white", mec=BLUE, mew=1.5)
    a.plot(base["Xind"], tr.energy(base["Xind"], V0), "o", ms=8, color=INK)
    a.annotate("released here", (base["Xind"], tr.energy(base["Xind"], V0)), (1.0, 0.75), color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    a.set_ylim(-0.05, 1.2)
    a.set_xlabel("displacement X (natural shape 0, inverted near 1.5)")
    a.set_ylabel("elastic energy U(X; V)")
    a.set_title(f"(a) Frozen landscape, lambda = {base['lam']}, hold Tind = {base['Tind']}")
    a.legend(fontsize=7, loc="upper left")
    # (b) the inverted well while the material creeps
    b = ax[0, 1]
    Xz = np.linspace(1.25, 1.62, 400)
    for label, V, col in stages:
        nat, sad, inv = tr.wells(V)
        ref = sad["U"]
        b.plot(Xz, tr.energy(Xz, V) - ref, color=col, lw=2, label=f"{label} (V = {V:.4f})")
        for s in (sad, inv):
            if s is not None:
                b.plot(s["X"], s["U"] - ref, "o", ms=7, mfc=col if s["index"] == 0 else "white", mec=col, mew=1.5)
    nat, sad, inv = tr.wells(V0)
    b.plot(base["Xind"], tr.energy(base["Xind"], V0) - sad["U"], "o", ms=8, color=INK)
    b.axhline(0, color=MUTED, lw=0.7)
    b.set_ylim(-0.0016, 0.0011)
    b.set_xlabel("displacement X")
    b.set_ylabel("energy above the transition state")
    b.set_title("(b) The inverted well fills in as V creeps")
    b.legend(fontsize=7, loc="lower left")
    # (c) regime map
    c = ax[1, 0]
    lams = np.concatenate([np.linspace(0.126, 0.245, 30), np.linspace(0.2455, 0.2557, 25)])
    full = C.boundary_full_ode(lams, 0.5, 100.0, 1.5)
    eq22 = np.array([C.tcrit_eq22(l, 0.5, 1.5) for l in lams])
    ex = np.array([C.landscape_criteria(C.Truss(l, 0.5), 1.5)["exists"] for l in lams])
    nv = np.array([C.tcrit_naive(l, 0.5) for l in lams])
    c.plot(lams, full, color=INK, lw=2, label="full dynamics, De = 100")
    c.plot(lams, eq22, color=BLUE, lw=1.6, ls="--", label="energy at release below the saddle (= Eq. 22)")
    c.plot(lams, ex, color=AQUA, lw=1.4, ls=":", label="inverted well exists at release (C.5)")
    c.plot(lams, nv, color=ORANGE, lw=1.4, ls="-.", label="effective stiffness, Eq. (6)")
    e = tomllib.loads((folder / "expected.toml").read_text())["expected"]
    pts = [e[k] for k in ("fig5a_edge_0p1507", "fig5a_edge_0p2007", "fig5a_edge_0p2400")]
    c.errorbar([p["lam"] for p in pts], [p["value"] for p in pts], yerr=[p["tol"] for p in pts], fmt="s", ms=5,
               color=MUTED, mfc="white", capsize=2, label="Gomez et al. Fig. 5a (read)")
    c.axvline(0.25, color=MUTED, lw=0.7)
    c.text(0.2505, 0.4, "relaxed truss\nmonostable", fontsize=7, color=MUTED)
    c.text(0.17, 3.2, "stays inverted\n(creeps, may snap later)", fontsize=8, color=INK)
    c.text(0.215, 0.6, "snaps at once", fontsize=8, color=INK)
    c.set_xlim(0.12, 0.26)
    c.set_ylim(0, 6)
    c.set_xlabel("lambda (stiffness of the viscoelastic element)")
    c.set_ylabel("hold time Tind needed to stay inverted")
    c.set_title("(c) Stay or snap: Xind = 1.5, beta = 1/2")
    c.legend(fontsize=7, loc="upper left")
    # (d) delay
    d = ax[1, 1]
    for Tind, col in ((5.0, AQUA), (10.0, BLUE)):
        eps = np.logspace(-6, -2.3, 16)
        tq, asym = [], []
        for ee in eps:
            t2 = C.Truss(0.25 + ee, 0.5, 100.0)
            inv = t2.wells(t2.V_after_hold(1.5, Tind))[2]
            tq.append(C.creep_time_to_fold(t2, inv["X"]) if inv is not None else np.nan)
            asym.append(C.tsnap_eq27(ee, 0.5, Tind))
        d.plot(eps, tq, color=col, lw=2, label=f"Tind = {Tind:g}: creep until the well disappears")
        d.plot(eps, asym, color=col, lw=1, ls="--", label=f"Tind = {Tind:g}: Eq. (27)")
        key = f"fig9a_tind{int(Tind)}_"
        rd = [(10 ** e[k]["log10_eps"], e[k]["value"]) for k in e if k.startswith(key)]
        full = [A["fig9"][k] for k in e if k.startswith(key)]
        d.plot([x for x, _ in rd], full, "o", ms=4, color=col, label=f"Tind = {Tind:g}: full dynamics, De = 100")
        d.plot([x for x, _ in rd], [y for _, y in rd], "s", ms=6, mfc="none", mec=MUTED, mew=0.8,
               label="Gomez et al. Fig. 9a (read)" if Tind == 10.0 else None)
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlabel("distance past the fold, lambda - 1/4")
    d.set_ylabel("time to snap after release")
    d.set_title("(d) Delay, Xind = 1.5, beta = 1/2")
    d.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    path = folder / "creep.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _shape_xy(p):
    sh = S.shape(p, 200)
    return sh[:, 1], sh[:, 2]


def plot_friction(r, folder, plt):
    B = r["B"]
    red = B["reduced"]
    eps = red["eps"]
    P = B["_reduced_p"]
    xi = np.array(red["xi"])
    order = np.argsort(xi)
    fig, ax = plt.subplots(2, 2, figsize=(10, 8.0))
    # (a) shapes
    a = ax[0, 0]
    i0 = int(np.argmin(np.abs(xi)))
    k2 = 1.5 * math.pi
    p2, xi2, _ = S.solve_free(eps, np.array([0.8 * k2, 0.0, k2 ** 2 * 1.05]), 200)
    for p, col, lab in ((P[i0], BLUE, "pinned: tip where it touched (held by friction)"),
                        (B["_free_p"], AQUA, "no friction: tip slid to x = %.3f (stable)" % red["xi0"]),
                        (p2, ORANGE, "no friction: S-shaped transition state")):
        x, y = _shape_xy(p)
        a.plot(x, y, color=col, lw=2.2, label=lab)
    a.axhline(-(1 - eps), color=INK, lw=1.2)
    a.plot([0], [0], "s", color=INK, ms=6)
    a.set_aspect("equal")
    a.set_xlim(-0.7, 0.5)
    a.set_xlabel("x / L")
    a.set_ylabel("y / L (clamp at 0, table at -(1 - eps))")
    a.set_title(f"(a) Shapes at eps = {eps}")
    a.legend(fontsize=7, loc="upper left")
    # (b) reduced energy
    b = ax[0, 1]
    E = np.array(red["E"])
    b.plot(xi[order], E[order], color=INK, lw=2)
    R = np.abs(np.array(red["fx"])) / np.array(red["fy"])
    mu = 0.25
    for lo, hi in B["held"][mu]:
        b.axvspan(lo, hi, color=BLUE, alpha=0.15, lw=0)
    b.plot(red["xi_lift"], red["E_lift"], "x", ms=8, mew=2, color=ORANGE)
    b.annotate("the tip lifts off here\n(normal force zero)", (red["xi_lift"], red["E_lift"]), (-0.47, 2.6),
               fontsize=7, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    b.plot(0.0, E[i0], "o", ms=8, color=BLUE)
    b.annotate("pinned shape: on a slope,\nheld if mu >= %.3f" % (red["fx"][i0] / red["fy"][i0]), (0.0, E[i0]),
               (-0.45, 4.2), fontsize=7, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    b.plot(red["xi0"], red["E0"], "o", ms=8, color=AQUA)
    b.annotate("minimum (index 0)", (red["xi0"], red["E0"]), (-0.5, 1.6), fontsize=7, color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    sm = B["second_mode"]
    b.plot(sm["xi"], sm["E"], "o", ms=8, mfc="white", mec=ORANGE, mew=1.5)
    b.annotate("transition state (index 1)", (sm["xi"], sm["E"]), (0.0, 5.2), fontsize=7, color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    b.set_ylim(0, 5.6)
    b.set_xlabel("tip position x_tip / L")
    b.set_ylabel("bending energy, shape relaxed (EI/L)")
    b.set_title(f"(b) Energy over the tip position (shaded: held, mu = {mu})")
    # (c) force ratio
    c = ax[1, 0]
    ok = np.array(red["fy"])[order] > 0
    c.plot(xi[order][ok], R[order][ok], color=INK, lw=2, label="|fx| / fy at the tip = |dE/dx_tip| / fy")
    c.axvline(red["xi_lift"], color=ORANGE, lw=1, ls=":", label="tip lifts off (fy = 0)")
    c.axhline(mu, color=BLUE, lw=1.2, ls="--", label=f"static friction mu = {mu}")
    c.axhline(0.8 * mu, color=AQUA, lw=1.2, ls=":", label=f"kinetic friction 0.8 mu = {0.8 * mu:g}")
    c.set_xlabel("tip position x_tip / L")
    c.set_ylabel("force ratio")
    c.set_ylim(0, 0.7)
    c.set_title("(c) Friction holds the tip where the curve is below mu")
    c.legend(fontsize=7, loc="upper right")
    # (d) phase diagram
    d = ax[1, 1]
    pin = B["pinned"]
    ee = np.array([q["eps"] for q in pin])
    rr = np.array([q["ratio"] for q in pin])
    d.plot(ee, rr, color=INK, lw=2, label="pinned shape slips here (exact elastica)")
    d.plot(ee, 0.4451 * np.sqrt(ee), color=MUTED, lw=1, ls="--", label="Eq. (3), small strain")
    d.axvline(B["eps_areal"], color=ORANGE, lw=1.2, label="tip angle 90 deg: areal contact (not modelled)")
    d.plot([B["eps_areal"], 0.7], [B["mu_c_areal"]] * 2, color=ORANGE, lw=1.2, ls=":")
    import json
    grid = json.loads((folder / "sano_fig2_grid.json").read_text())
    style = {"^": ("pinned (P)", BLUE, "^"), "s": ("completely slipped (CS)", AQUA, "s"),
             "o": ("partially slipped (PS)", ORANGE, "o")}
    seen = set()
    for m, seq in grid.items():
        for k, ch in enumerate(seq):
            if ch in style:
                lab, col, mk = style[ch]
                d.plot(0.025 * (k + 1), float(m), mk, ms=3.5, mfc="none", mec=col, mew=0.8,
                       label=(f"Sano et al. Fig. 2 (read): {lab}" if ch not in seen else None))
                seen.add(ch)
    d.set_xlim(0, 0.72)
    d.set_ylim(0, 1.02)
    d.set_xlabel("vertical strain eps = 1 - y0/L")
    d.set_ylabel("friction coefficient mu")
    d.set_title("(d) Pinned, slipped: boundaries")
    d.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2)
    fig.tight_layout()
    path = folder / "friction.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_demo(r, folder, plt):
    A, B = r["A"], r["B"]
    base = A["base"]["params"]
    tr, stages = _creep_stages(base)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    a = ax[0]
    Xz = np.linspace(1.25, 1.62, 400)
    for label, V, col in stages:
        nat, sad, inv = tr.wells(V)
        a.plot(Xz, 1e3 * (tr.energy(Xz, V) - sad["U"]), color=col, lw=2.2, label=label)
    nat, sad, inv = tr.wells(stages[0][1])
    a.plot(base["Xind"], 1e3 * (tr.energy(base["Xind"], stages[0][1]) - sad["U"]), "o", ms=9, color=INK)
    a.annotate("let go here: below the rim, so it stays", (base["Xind"], 1e3 * (tr.energy(base["Xind"],
               stages[0][1]) - sad["U"])), (1.27, 0.75), fontsize=7.5, color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    a.axhline(0, color=MUTED, lw=0.7)
    a.text(1.255, 0.08, "rim (transition state)", fontsize=7, color=MUTED)
    a.set_ylim(-1.6, 1.1)
    a.set_xlabel("how far the truss is pushed through (inverted near 1.5)")
    a.set_ylabel("stored energy (x 1000, rim at 0)")
    a.set_title(f"Creep: the dent that holds the inverted shape fills in\n(snaps after T = {A['base']['T_snap']:.1f} "
                "relaxation times)")
    a.legend(fontsize=7.5, loc="lower left")
    b = ax[1]
    red = B["reduced"]
    xi = np.array(red["xi"]); E = np.array(red["E"]); order = np.argsort(xi)
    R = np.abs(np.array(red["fx"])) / np.array(red["fy"])
    b.plot(xi[order], E[order], color=INK, lw=2.2)
    for lo, hi in B["held"][0.25]:
        b.axvspan(lo, hi, color=BLUE, alpha=0.15, lw=0)
    b.plot(red["xi_lift"], red["E_lift"], "x", ms=8, mew=2, color=ORANGE)
    b.annotate("the tip lifts off here", (red["xi_lift"], red["E_lift"]), (-0.47, 2.7), fontsize=7.5, color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    i0 = int(np.argmin(np.abs(xi)))
    b.plot(0.0, E[i0], "o", ms=9, color=BLUE)
    b.annotate("tip where it touched:\nheld by friction (mu = 0.25)", (0.0, E[i0]), (-0.62, 4.3), fontsize=7.5,
               color=INK, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    b.plot(red["xi0"], red["E0"], "o", ms=9, color=AQUA)
    b.annotate("where it slides to\nwithout friction", (red["xi0"], red["E0"]), (-0.45, 1.5), fontsize=7.5,
               color=INK, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    b.set_ylim(0, 5.6)
    b.set_xlabel("position of the tip on the table (strip lengths)")
    b.set_ylabel("bending energy")
    b.set_title(f"Friction: shaded tip positions are held at strain {red['eps']}\n(the strip is not in a valley there)")
    for p, col, pos, lab in ((B["_reduced_p"][i0], BLUE, [0.58, 0.04, 0.2, 0.5], "held"),
                             (B["_free_p"], AQUA, [0.79, 0.04, 0.2, 0.5], "slid")):
        ins = b.inset_axes(pos)
        ins.set_title(lab, fontsize=7, color=INK)
        x, y = _shape_xy(p)
        ins.plot(x, y, color=col, lw=2)
        ins.axhline(-(1 - red["eps"]), color=INK, lw=1)
        ins.plot([0], [0], "s", color=INK, ms=3)
        ins.set_aspect("equal")
        ins.set_xlim(-0.65, 0.45)
        ins.set_ylim(-0.85, 0.05)
        ins.axis("off")
    fig.tight_layout()
    path = folder / "demo.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_all(r, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    return [plot_setup(folder, plt), plot_snapshots(folder, plt), plot_creep(r, folder, plt),
            plot_friction(r, folder, plt), plot_demo(r, folder, plt)]


# ================================================================================================================
# problem setup and snapshots (setup.png, snapshots.png), drawn from the models' own geometry and computed states
# ================================================================================================================

CREEP_DEFAULT = dict(lam=0.2502, beta=0.5, De=100.0, Xind=1.5, Tind=6.0)     # the drawn case of run.py
STRIP_MU = 0.2                                                                 # snapshots of the strip (Fig. 4c value)
STRETCH = 0.4          # creep drawings: one unit alpha0 w0 drawn as 0.4 w0 (vertical direction stretched)


def _zigzag(ax, p0, p1, n=7, width=0.05, color=INK, lw=1.3, lead=0.15):
    """A spring drawn as a zigzag between p0 and p1 (equal-aspect drawing coordinates)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    t = d / L
    nrm = np.array([-t[1], t[0]])
    a, b = lead * L, (1 - lead) * L
    s = np.linspace(a, b, 2 * n + 1)
    off = np.zeros_like(s)
    off[1:-1:2], off[2:-1:2] = width, -width
    pts = [p0, p0 + a * t] + [p0 + si * t + oi * nrm for si, oi in zip(s, off)] + [p0 + b * t, p1]
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_joinstyle="miter")


def _dashpot(ax, p0, p1, width=0.07, color=INK, lw=1.3):
    """A dashpot between p0 (bottom) and p1 (top), vertical."""
    x, y0, y1 = p0[0], p0[1], p1[1]
    ym = 0.5 * (y0 + y1)
    h = 0.3 * (y1 - y0)
    ax.plot([x, x], [y0, ym - 0.2 * h], color=color, lw=lw)                       # rod to the piston
    ax.plot([x - 0.7 * width, x + 0.7 * width], [ym - 0.2 * h] * 2, color=color, lw=lw + 0.8)   # piston
    ax.plot([x - width, x - width, x + width, x + width], [ym + h, ym - h, ym - h, ym + h], color=color, lw=lw)  # cup
    ax.plot([x, x], [ym + h, y1], color=color, lw=lw)


def _pin(ax, x, y, size=0.06, color=INK):
    ax.plot([x - size, x, x + size, x - size], [y - 1.6 * size, y, y - 1.6 * size, y - 1.6 * size], color=color, lw=1.2)
    ax.plot([x - 1.6 * size, x + 1.6 * size], [y - 1.6 * size] * 2, color=color, lw=1.2)
    for k in range(5):
        xx = x - 1.5 * size + 0.75 * size * k
        ax.plot([xx, xx - 0.5 * size], [y - 1.6 * size, y - 2.3 * size], color=color, lw=0.8)
    ax.plot([x], [y], "o", ms=4, mfc="white", mec=color, mew=1.2)


def _hatch_line(ax, x0, x1, y, color=INK, below=True, step=0.05, lw=1.2):
    ax.plot([x0, x1], [y, y], color=color, lw=lw)
    sgn = -1 if below else 1
    for xx in np.arange(x0, x1, step):
        ax.plot([xx, xx - 0.6 * step], [y, y + sgn * 0.8 * step], color=color, lw=0.7)


def _truss(ax, X, color=INK, lw=1.3, element=True, ceiling=1.62, light=False, V=None):
    """The truss at displacement X (units alpha0 w0, downward), drawn with the vertical direction stretched.
    Pins at (+-1, 0); the mass at height (1 - X) STRETCH; the vertical element (E1 parallel to E2 + dashpot) above
    it, attached to a fixed support at `ceiling`."""
    ym = (1.0 - X) * STRETCH
    col = MUTED if light else color
    for sx in (-1.0, 1.0):
        _zigzag(ax, (sx, 0.0), (0.0, ym), n=6, width=0.035, color=col, lw=lw)
    if element:
        yb, yt = ym + 0.12, ceiling - 0.12
        ax.plot([0, 0], [ym, yb], color=col, lw=lw)
        ax.plot([-0.14, 0.14], [yb, yb], color=col, lw=lw)
        ax.plot([-0.14, 0.14], [yt, yt], color=col, lw=lw)
        ax.plot([0, 0], [yt, ceiling], color=col, lw=lw)
        _zigzag(ax, (-0.14, yb), (-0.14, yt), n=5, width=0.035, color=col, lw=lw)          # E1
        ymid = 0.5 * (yb + yt)
        _zigzag(ax, (0.14, yb), (0.14, ymid), n=3, width=0.035, color=col, lw=lw)          # E2
        _dashpot(ax, (0.14, ymid), (0.14, yt), width=0.045, color=col, lw=lw)              # eta
        _hatch_line(ax, -0.3, 0.32, ceiling, color=col, below=False, step=0.06)
    ax.plot([0], [ym], "o", ms=9 if not light else 7, color=col, zorder=5)


def _creep_trajectory(c=CREEP_DEFAULT, T_end=30.0):
    """The default hold-and-release, continued past the snap (no stop at the first crossing): dense solution."""
    from scipy.integrate import solve_ivp
    tr = C.Truss(c["lam"], c["beta"], c["De"])
    V0 = tr.V_after_hold(c["Xind"], c["Tind"])
    De2 = tr.De ** 2
    sol = solve_ivp(lambda t, y: [y[1], -De2 * tr.force(y[0], y[2]), y[0] - y[2]], (0.0, T_end),
                    [c["Xind"], 0.0, V0], method="DOP853", rtol=1e-10, atol=1e-10, dense_output=True)
    return tr, sol


def _creep_snapshot_times(tr, sol, c=CREEP_DEFAULT):
    """Times of the six snapshots, taken from the computed trajectory."""
    T = np.linspace(0.0, sol.t[-1], 300001)
    X, W, V = sol.sol(T)
    k = int(np.nonzero((W[:-1] < 0) & (W[1:] >= 0))[0][0])               # first turning point after release
    i_f = int(np.argmax(V <= tr.V_fold()))                              # the inverted well disappears
    i_1 = int(np.nonzero((X[:-1] > 1.0) & (X[1:] <= 1.0) & (T[:-1] > 1.0))[0][0])     # springs horizontal
    return [("A", "held inverted", -1.0), ("B", "just after release", float(T[k])), ("C", "creeping", 5.0),
            ("D", "well disappears", float(T[i_f])), ("E", "snapping", float(T[i_1])),
            ("F", "after the snap", 30.0)]


def _state_at(tr, sol, t, c=CREEP_DEFAULT):
    """(X, V) at time t; during the hold (t < 0) X = Xind and V relaxes from 0."""
    if t < 0:
        return c["Xind"], c["Xind"] * (1.0 - math.exp(-(t + c["Tind"])))
    X, W, V = sol.sol(t)
    return float(X), float(V)


def _strip_states(mu=STRIP_MU, n=200):
    """Computed shapes for the strip snapshots: pinned along the push, slip threshold, after the slide, and at the slip
    strain the frictionless shape and the S-shaped second mode. Returns (states, reduced curves, pinned branch)."""
    br = S.pinned_branch(list(np.round(np.arange(0.01, 0.1601, 0.01), 4)), n=n)
    fs = S.first_slip(mu, br, n=n)
    es = fs["eps_slip"]
    by = {round(b["eps"], 4): b for b in br}
    cf = S.cantilever_closed_form(es)
    pf, xi0, _ = S.solve_free(es, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]), n)
    p2, xi2, _ = S.frictionless_mode(es, 2, n)
    states = [
        ("a", "just touched", 0.0, None, 0.0, None),
        ("b", "pinned", 0.05, by[0.05]["p"], 0.0, by[0.05]["ratio"]),
        ("c", "pinned", 0.10, by[0.1]["p"], 0.0, by[0.1]["ratio"]),
        ("d", "slip threshold", es, fs["p_before"], 0.0, float(fs["p_before"][1] / fs["p_before"][2])),
        ("e", "after the slide", es, fs["p_stop"], fs["xi_stop"], float(abs(fs["p_stop"][1]) / fs["p_stop"][2])),
        ("f", "no friction (stable)", es, pf, xi0, 0.0),
        ("g", "no friction, S mode (saddle)", es, p2, xi2, 0.0),
    ]
    curves = {}
    for eps, p_pin in ((0.05, by[0.05]["p"]), (0.10, by[0.1]["p"]), (es, fs["p_before"])):
        cfe = S.cantilever_closed_form(eps)
        pfe, x0e, _ = S.solve_free(eps, np.array([-math.sqrt(cfe["fy"]) * cfe["alpha"] * 0.9, 0.0, cfe["fy"]]), n)
        xl, _ = S.lift_off(eps, pfe, x0e, n)
        xs_neg = [x0e * f for f in np.arange(0.05, 0.951, 0.075)]
        xs_pos = [abs(x0e) * f for f in np.arange(0.05, 0.501, 0.075)]
        xs_out = [x0e + (xl - x0e) * f for f in (0.5, 0.95)]
        pts = (S.tip_branch(eps, pfe, xs_out, n)
               + [dict(xi=x0e, E=S.end_state(pfe, n)["E"], fy=float(pfe[2]), fx=0.0)]
               + S.tip_branch(eps, p_pin, xs_neg, n)[::-1]
               + [dict(xi=0.0, E=S.end_state(p_pin, n)["E"], fy=float(p_pin[2]), fx=float(p_pin[1]))]
               + S.tip_branch(eps, p_pin, xs_pos, n))
        pts.sort(key=lambda q: q["xi"])
        curves[eps] = dict(xi=[q["xi"] for q in pts], E=[q["E"] for q in pts], xi_lift=xl)
    return states, curves, br, fs


def plot_setup(folder, plt):
    tr, sol = _creep_trajectory()
    c = CREEP_DEFAULT
    fig = plt.figure(figsize=(11.0, 6.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.12, 1.0], height_ratios=[3.0, 1.05, 1.15], hspace=0.28, wspace=0.08)
    # ---- (a) the truss as modelled
    a = fig.add_subplot(gs[0, 0])
    a.set_aspect("equal")
    a.axis("off")
    _truss(a, 2.0, light=True, element=False)
    _truss(a, 0.0)
    a.plot([-1, 1], [0, 0], color=MUTED, lw=0.6, ls=":")
    _pin(a, -1.0, 0.0)
    _pin(a, 1.0, 0.0)
    a.plot([0, 0], [-0.62, 0.42], color=MUTED, lw=0.8, ls="--")
    a.annotate("", (0.30, -0.42), (0.30, 0.34), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
    a.text(0.35, -0.05, "X", color=BLUE, fontsize=10, va="center")
    a.text(-0.09, 0.44, "m", fontsize=9, ha="right", va="bottom")
    a.text(-0.52, 0.27, "k", fontsize=9)
    a.text(0.47, 0.27, "k", fontsize=9)
    a.text(-0.21, 1.05, "E1", fontsize=8.5, ha="right")
    a.text(0.21, 0.76, "E2", fontsize=8.5)
    a.text(0.22, 1.22, "η", fontsize=10)
    a.text(-0.36, 1.66, "fixed support", fontsize=7.5, color=MUTED, va="center", ha="right")
    a.text(1.12, 0.40, "X = 0: natural shape", fontsize=8, va="center")
    a.text(1.12, 0.0, "X = 1: springs flat", fontsize=8, color=MUTED, va="center")
    a.text(1.12, -0.40, "X = 2: inverted (grey)", fontsize=8, color=MUTED, va="center")
    a.annotate("", (-1, -0.66), (1, -0.66), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8))
    a.text(0, -0.70, "2 w0", ha="center", va="top", fontsize=8, color=MUTED)
    a.annotate("", (-0.05, 0.47), (-0.40, 0.86), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    a.text(-0.42, 0.90, "indenter: pushes the mass to X = Xind,\nholds it for Tind, then lets go",
           fontsize=7.6, color=ORANGE, ha="right", va="bottom")
    a.set_xlim(-1.45, 2.35)
    a.set_ylim(-0.85, 1.75)
    a.set_title("(a) Creep: Mises truss with a viscoelastic element (Gomez et al. 2019)", fontsize=9.5, loc="left")
    # ---- notes and parameters
    n = fig.add_subplot(gs[1, 0])
    n.axis("off")
    n.text(0.0, 1.0, "Pins hold both directions; the mass moves only vertically (dashed guide).\n"
                     "Vertical element: spring E1 in parallel with spring E2 and dashpot η in series.\n"
                     "Drawn with the vertical direction stretched (one unit α0 w0 as 0.4 w0; the model\n"
                     "takes α0 ≪ 1); the length of the vertical element is not to scale.",
           fontsize=7.6, color=MUTED, va="top", transform=n.transAxes)
    a.text(2.33, 1.72, f"λ = A E1 / (k h0 α0²) = {c['lam']}\nβ = E2 / (E1 + E2) = {c['beta']}\n"
                       f"De = α0 (η/E2) / √(m/k) = {c['De']:g}\nXind = {c['Xind']},  Tind = {c['Tind']:g}\n"
                       "time T in units η/E2", fontsize=7.6, color=INK, va="top", ha="right",
           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID))
    # ---- protocol time line
    t = fig.add_subplot(gs[2, 0])
    Tl = np.linspace(0.0, 12.0, 3000)
    t.plot(Tl, sol.sol(Tl)[0], color=MUTED, lw=0.6)
    t.plot([-8.0, -c["Tind"], -c["Tind"], 0.0], [0.0, 0.0, c["Xind"], c["Xind"]], color=ORANGE, lw=1.8)
    t.axvline(0.0, color=MUTED, lw=0.7, ls=":")
    t.text(-5.8, 1.62, "held at Xind for Tind", fontsize=7.5, color=ORANGE)
    t.text(0.3, 1.62, "released at T = 0 (no force), computed", fontsize=7.5, color=INK)
    t.text(9.0, -0.55, "snap", fontsize=7.5, color=INK)
    t.set_xlim(-8, 12)
    t.set_ylim(-0.75, 2.05)
    t.set_xlabel("time T (units η/E2)")
    t.set_ylabel("X")
    t.set_title("Protocol of the default run", fontsize=8.5, loc="left")
    # ---- (b) the strip, to scale
    b = fig.add_subplot(gs[:, 1])
    b.set_aspect("equal")
    b.axis("off")
    eps, mu = 0.2, 0.25
    br = S.pinned_branch(list(np.linspace(0.01, eps, 20)), n=200)
    pin = br[-1]
    cf = S.cantilever_closed_form(eps)
    pf, xi0, _ = S.solve_free(eps, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]), 200)
    x, y = _shape_xy(pf)
    b.plot(x, y, color=AQUA, lw=1.2, ls="--")
    x, y = _shape_xy(pin["p"])
    b.plot(x, y, color=BLUE, lw=3)
    yt = -(1 - eps)
    _hatch_line(b, -0.75, 0.55, yt, step=0.04)
    b.add_patch(plt.Rectangle((-0.07, 0.0), 0.14, 0.09, fc="#d9d8d3", ec=INK, lw=1.0, hatch="///"))
    b.annotate("", (0.0, 0.10), (0.0, 0.25), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    b.text(-0.05, 0.19, "clamp pushed down: ε = 1 − y0/L imposed\n(position and angle of the end held)",
           fontsize=7.5, color=ORANGE, ha="right", va="center")
    b.annotate("", (-0.66, 0.0), (-0.66, yt), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8))
    b.text(-0.645, -0.08, "y0", fontsize=8.5, color=MUTED)
    fx, fy = pin["fx"], pin["fy"]
    sc = 0.012
    b.annotate("", (0.0, yt + sc * fy), (0.0, yt), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
    b.annotate("", (sc * fx + 0.03, yt), (0.0, yt), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    b.text(-0.03, yt + 0.12, "fy: normal force\n(contact while fy > 0)", fontsize=7.4, ha="right")
    b.text(0.10, yt - 0.055, "fx: friction force", fontsize=7.4, color=ORANGE)
    b.text(0.31, yt + 0.16, "tip held while\n|fx| ≤ µ fy", fontsize=7.8, color=INK)
    b.annotate("", (xi0, yt - 0.15), (0.0, yt - 0.15), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))
    b.plot([0, 0], [yt - 0.12, yt - 0.18], color=BLUE, lw=1)
    b.text(0.03, yt - 0.15, "tip position ξ: axis of the energy pictures\n(ξ = 0 below the clamp)", fontsize=7.3,
           color=BLUE, va="center")
    b.text(0.30, -0.30, "length L,\nbending stiffness EI;\nunits L, EI/L², EI/L", fontsize=7.8, color=INK)
    b.text(-0.63, -0.42, "no friction:\nthe tip slides\nto here", fontsize=7.2, color=AQUA)
    b.set_xlim(-0.78, 0.62)
    b.set_ylim(-1.08, 0.40)
    b.set_title("(b) Friction: strip pushed onto a table (Sano et al. 2017)", fontsize=9.5, loc="left")
    b.text(-0.78, 0.35, f"to scale, ε = {eps}: pinned shape (blue; fx/fy = {fx / fy:.3f}, held for µ = {mu})",
           fontsize=7.3, color=MUTED, va="top")
    path = folder / "setup.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_snapshots(folder, plt):
    c = CREEP_DEFAULT
    tr, sol = _creep_trajectory()
    times = _creep_snapshot_times(tr, sol)
    states, curves, br, fs = _strip_states()
    fig = plt.figure(figsize=(11, 12.2))
    outer = fig.add_gridspec(4, 1, height_ratios=[1.25, 1.45, 1.35, 1.55], hspace=0.42)
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, 6))
    # ---- creep snapshots
    g0 = outer[0].subgridspec(1, 6, wspace=0.05)
    for i, (lab, name, t) in enumerate(times):
        ax = fig.add_subplot(g0[0, i])
        ax.set_aspect("equal")
        ax.axis("off")
        X, V = _state_at(tr, sol, t)
        _truss(ax, 0.0, light=True, element=False)
        _truss(ax, X, color=cols[i], V=V)
        _pin(ax, -1.0, 0.0, size=0.05)
        _pin(ax, 1.0, 0.0, size=0.05)
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-0.6, 1.7)
        ax.set_title(f"{lab}  {name}", fontsize=8.5, color=INK)
        ax.text(0, -0.58, f"T = {t:.3g}\nX = {X:.3f}, V = {V:.3f}", ha="center", va="top", fontsize=7.5)
    # ---- creep companions: X(T), the frozen energy over the full range, and the inverted well enlarged
    g1 = outer[1].subgridspec(1, 3, wspace=0.32, width_ratios=[1.25, 1.0, 1.0])
    ax = fig.add_subplot(g1[0, 0])
    Tl = np.linspace(0.0, 30.0, 6001)
    ax.plot([-8.0, -c["Tind"], -c["Tind"], 0.0], [0.0, 0.0, c["Xind"], c["Xind"]], color=MUTED, lw=1.2)
    ax.plot(Tl, sol.sol(Tl)[0], color=MUTED, lw=0.3)
    for i, (lab, name, t) in enumerate(times):
        X, V = _state_at(tr, sol, t)
        ax.plot(t, X, "o", ms=7, color=cols[i], zorder=5)
        ax.annotate(lab, (t, X), (-4, 7) if lab in "AB" else (6, 4), textcoords="offset points", fontsize=9,
                    ha="right" if lab == "A" else "left")
    ax.text(14, 0.95, "fast oscillation after the snap\n(no external damping)", fontsize=7.2, color=MUTED)
    ax.set_xlabel("time T (units η/E2); held from −6 to 0")
    ax.set_ylabel("X")
    ax.set_title("Creep: X(T), default run", fontsize=8.5)
    ax.set_xlim(-8, 31)
    ax2 = fig.add_subplot(g1[0, 1])
    Xg = np.linspace(-0.45, 2.15, 600)
    for i, (lab, name, t) in enumerate(times):
        X, V = _state_at(tr, sol, t)
        ax2.plot(Xg, tr.energy(Xg, V), color=cols[i], lw=1.4)
        ax2.plot(X, tr.energy(X, V), "o", ms=7, color=cols[i], zorder=5)
        if lab in "EF":
            ax2.annotate(lab, (X, tr.energy(X, V)), (5, 5), textcoords="offset points", fontsize=9)
    ax2.annotate("A-D", (1.48, 0.43), (-10, 14), textcoords="offset points", fontsize=8.5, ha="right")
    ax2.set_ylim(-0.02, 1.0)
    ax2.set_xlabel("X")
    ax2.set_ylabel("U(X; V(T))")
    ax2.set_title("Frozen energy at the six times", fontsize=8.5)
    ax3 = fig.add_subplot(g1[0, 2])
    Xz = np.linspace(1.28, 1.6, 300)
    for i, (lab, name, t) in enumerate(times[:4]):
        X, V = _state_at(tr, sol, t)
        nat, sad, inv = tr.wells(V)
        ref = sad["U"] if sad is not None else tr.energy(1.41, V)
        ax3.plot(Xz, 1e3 * (tr.energy(Xz, V) - ref), color=cols[i], lw=1.4)
        ax3.plot(X, 1e3 * (tr.energy(X, V) - ref), "o", ms=6, color=cols[i], zorder=5)
        off = {"A": (6, 2), "B": (-4, -12), "C": (-12, -11), "D": (-4, 6)}[lab]
        ax3.annotate(lab, (X, 1e3 * (tr.energy(X, V) - ref)), off, textcoords="offset points", fontsize=9)
    ax3.axhline(0, color=MUTED, lw=0.6)
    ax3.set_ylim(-1.6, 1.0)
    ax3.set_xlabel("X")
    ax3.set_ylabel("U − U(rim), × 1000")
    ax3.set_title("The inverted well (A-D), rim at 0", fontsize=8.5)
    # ---- strip snapshots
    g2 = outer[2].subgridspec(1, 7, wspace=0.04)
    scol = [MUTED, BLUE, BLUE, BLUE, ORANGE, AQUA, YELLOW]
    for i, (lab, name, eps, p, xi, ratio) in enumerate(states):
        ax = fig.add_subplot(g2[0, i])
        ax.set_aspect("equal")
        ax.axis("off")
        if p is None:
            x, y = np.zeros(2), np.array([0.0, -1.0])
        else:
            x, y = _shape_xy(p)
        ax.plot(x, y, color=scol[i], lw=2.4)
        _hatch_line(ax, -0.6, 0.45, -(1 - eps), step=0.06, lw=1.0)
        ax.add_patch(plt.Rectangle((-0.06, 0.0), 0.12, 0.07, fc="#d9d8d3", ec=INK, lw=0.8))
        ax.plot([xi], [-(1 - eps)], "o", ms=4, color=scol[i])
        ax.set_xlim(-0.62, 0.47)
        ax.set_ylim(-1.15, 0.1)
        ax.set_title(f"{lab}  {name}", fontsize=7.6, color=INK)
        rtxt = "no force" if ratio is None else f"fx/fy = {ratio:.3f}"
        ax.text(-0.08, -1.08, f"ε = {eps:.3f}\nξ = {xi:+.3f}\n{rtxt}", ha="center", va="top", fontsize=7.2)
    # ---- strip companions
    g3 = outer[3].subgridspec(1, 2, wspace=0.25, width_ratios=[1.35, 1.0])
    ax = fig.add_subplot(g3[0, 0])
    es = fs["eps_slip"]
    for eps, lw, ls in ((0.05, 1.0, ":"), (0.10, 1.0, "--"), (es, 1.8, "-")):
        cv = curves[eps]
        ax.plot(cv["xi"], cv["E"], color=INK, lw=lw, ls=ls, label=f"ε = {eps:.3f}")
        e_l = np.interp(cv["xi_lift"], cv["xi"], cv["E"])
        ax.plot(cv["xi_lift"], e_l, "x", color=ORANGE, ms=6, mew=1.6)
    ax.plot([], [], "x", color=ORANGE, ms=6, mew=1.6, label="tip lifts off (fy = 0)")
    for i, (lab, name, eps, p, xi, ratio) in enumerate(states):
        if p is None:
            ax.plot(0.0, 0.0, "o", ms=7, color=scol[i])
            ax.annotate(lab, (0.0, 0.0), (5, 4), textcoords="offset points", fontsize=9)
            continue
        E = S.end_state(p, 200)["E"]
        ax.plot(xi, E, "o", ms=7, color=scol[i], zorder=5)
        off = {"e": (6, -12), "f": (-4, 8)}.get(lab, (5, 4))
        ax.annotate(lab, (xi, E), off, textcoords="offset points", fontsize=9)
    ax.set_xlabel("tip position ξ (L)")
    ax.set_ylabel("bending energy E (EI/L), shape relaxed")
    ax.set_title(f"Friction: snapshots on the energy over the tip position (µ = {STRIP_MU})", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="upper left")
    ax3 = fig.add_subplot(g3[0, 1])
    ee = [0.0] + [b["eps"] for b in br]
    rr = [0.0] + [b["ratio"] for b in br]
    ax3.plot(ee, rr, color=INK, lw=1.6, label="pinned shape: fx/fy")
    ax3.axhline(STRIP_MU, color=BLUE, ls="--", lw=1.2, label=f"µ = {STRIP_MU}")
    ax3.axhline(0.8 * STRIP_MU, color=AQUA, ls=":", lw=1.2, label=f"0.8 µ (stop of the slide)")
    for i, (lab, name, eps, p, xi, ratio) in enumerate(states[:5]):
        r_ = 0.0 if ratio is None else ratio
        ax3.plot(eps, r_, "o", ms=7, color=scol[i], zorder=5)
        ax3.annotate(lab, (eps, r_), (5, -11) if lab == "e" else (5, 4), textcoords="offset points", fontsize=9)
    ax3.set_xlabel("compression ε")
    ax3.set_ylabel("force ratio fx/fy at the tip")
    ax3.set_title("The push: pinned until fx/fy reaches µ", fontsize=8.5)
    ax3.legend(fontsize=7.5, loc="upper left")
    ax3.set_xlim(-0.005, 0.17)
    path = folder / "snapshots.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    import os
    import sys
    import time
    from pathlib import Path
    for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, "1")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    t0 = time.time()
    here = Path(__file__).resolve().parent
    for path in (plot_setup(here, plt), plot_snapshots(here, plt)):
        print(f"saved {path}")
    print(f"time {time.time() - t0:.0f} s")
    sys.exit(0)
