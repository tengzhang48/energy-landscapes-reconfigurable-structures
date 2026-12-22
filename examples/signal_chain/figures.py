"""The problem as modelled (setup.png) and computed snapshots (snapshots.png).

    python examples/signal_chain/figures.py              # both figures from the stored states (a few seconds)
    python examples/signal_chain/figures.py --compute    # recompute the stored states first (about 30 s)

Stored states (results/snapshots.json): the shapes of one tilted beam from the beam model (beam.py, stated inputs,
d = 17.5 mm) at the lower-energy stable state, the transition state of the unit and the higher-energy stable state;
the uniform chain (k = 80 N/m, 50 units) and the diode (25 soft + 25 stiff units) run with the potential read from
Fig. 3A at d = 17.5 mm and the paper's mass and damping, as in run.py and landscape.py. The energy curve of the diode
panel is the one of demo.png (results/landscape_fig3a.json).
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

STATES = HERE / "results" / "snapshots.json"
D = 17.5                                   # mm, the d of the main results
D0 = 19.0                                  # mm, undeformed (SI p. 2)
SPACING = 12.4                             # mm, read from Fig. 1A (SETUP.md); the model itself has no spacing
CHAIN_TIMES = (10.0, 70.0, 130.0, 190.0, 250.0, 310.0)      # ms, snapshots of the uniform chain

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d4"


# -- computed states ---------------------------------------------------------------------------------------
def unit_states(d=D):
    """One beam of the beam model (stated inputs) along the displacement-controlled path, as in potential.beam_curve:
    node positions at x = 0, at the transition state x_b (force zero, energy maximum) and at x_s0; the unit's V(x)."""
    from beam import TiltedBeam
    bm = TiltedBeam()
    v0 = (D0 - d) / 2.0
    z0, uB0 = bm.precompressed(v0)
    E0 = bm.energy(z0, uB0, v0)
    rng = np.random.default_rng(0)
    xs, Fs, Vs, Zs = [0.0], [-2.0 * bm.reaction(z0, uB0, v0)], [0.0], [z0.copy()]
    z, x, x_end = z0.copy(), 0.0, None
    while x_end is None or x < x_end:
        x = round(x + 0.02, 10)
        uB = uB0 - x
        z, _ = bm.relax(z + 1e-7 * rng.standard_normal(z.size), uB, v0)
        xs.append(x)
        Fs.append(-2.0 * bm.reaction(z, uB, v0))
        Vs.append(2.0 * (bm.energy(z, uB, v0) - E0))
        Zs.append(z.copy())
        if x_end is None and x > 1.0 and Fs[-2] < 0.0 <= Fs[-1]:
            x_end = x + 0.6
    xs, Fs = np.array(xs), np.array(Fs)

    def at_zero(sign):                      # sign +1: F from + to - (energy maximum); -1: from - to + (minimum)
        for i in range(1, len(xs)):
            if (sign > 0 and Fs[i - 1] > 0.0 >= Fs[i]) or (sign < 0 and xs[i] > 1.0 and Fs[i - 1] < 0.0 <= Fs[i]):
                xz = xs[i - 1] - Fs[i - 1] * (xs[i] - xs[i - 1]) / (Fs[i] - Fs[i - 1])
                zz, _ = bm.relax(Zs[i - 1], uB0 - xz, v0)
                return float(xz), zz
        raise RuntimeError("no zero of the force")

    x_b, z_b = at_zero(+1)
    x_s0, z_s0 = at_zero(-1)
    shapes = {}
    for name, xx, zz in (("x_s1", 0.0, z0), ("x_b", x_b, z_b), ("x_s0", x_s0, z_s0)):
        uB = uB0 - xx
        shapes[name] = dict(x=xx, nodes=bm.shape(zz, uB, v0).tolist(), force=float(-2.0 * bm.reaction(zz, uB, v0)),
                            V=float(2.0 * (bm.energy(zz, uB, v0) - E0)))
    undeformed = (np.outer(np.linspace(0.0, bm.L, bm.n_el + 1), bm.e0)).tolist()
    return dict(d=d, v0=v0, uB0=float(uB0), L=bm.L, t=bm.t, depth=bm.depth, E=bm.E, theta0_deg=bm.theta0_deg,
                n_el=bm.n_el, h_rigid=D0 - 2.0 * bm.L * float(np.cos(np.radians(bm.theta0_deg))),
                shapes=shapes, undeformed=undeformed, curve=dict(x=xs.tolist(), V=Vs))


def chain_states():
    """The uniform chain (k = 80 N/m, 50 units) and the diode with the potential of Fig. 3A at d = 17.5 mm."""
    import jax
    import jax.numpy as jnp
    import potential as P
    from chain import Chain, K_SOFT
    from landscape import diode_chain
    pot = P.from_fig3a(D)
    out = {"potential": {k: float(v) for k, v in pot.summary().items()}}
    ch = Chain(pot, np.full(49, K_SOFT))
    t, X, _ = ch.simulate(ch.step_state(1), np.zeros(50), 400.0, dt=0.002, save_every=500, hold=(0, ch.x_s1))
    E = np.asarray(jax.vmap(ch._energy)(jnp.asarray(X)))
    p = ch.switched_fraction(X).sum(axis=1)
    idx = [int(np.argmin(np.abs(t - tt))) for tt in CHAIN_TIMES]
    out["uniform"] = dict(t=t.tolist(), p=p.tolist(), E=(E - E[0]).tolist(),
                          snapshots=[dict(t=float(t[i]), p=float(p[i]), x=X[i].tolist(), E=float(E[i] - E[0]))
                                     for i in idx])
    ch = diode_chain(pot, "soft")
    diode = {}
    for key, left, hold, every in (("soft end", True, 0, 50), ("stiff end", False, 49, 5)):
        t, X, _ = ch.simulate(ch.step_state(1, left=left), np.zeros(50), 300.0, dt=0.002, save_every=every,
                              hold=(hold, ch.x_s1))
        p = ch.switched_fraction(X).sum(axis=1)
        if left:      # the front in the soft part, and the moment it stops (largest front position reached)
            picks = [("in the soft part", int(np.nonzero(p >= 18.0)[0][0])), ("stopped", int(np.argmax(p)))]
        else:         # the front in the stiff part, and as it passes the junction
            picks = [("in the stiff part", int(np.nonzero(p >= 18.0)[0][0])),
                     ("passing the junction", int(np.nonzero(p >= 25.5)[0][0]))]
        diode[key] = dict(t_end=float(t[-1]), p_end=float(p[-1]),
                          snapshots=[dict(label=lab, t=float(t[i]), p=float(p[i]), x=X[i].tolist()) for lab, i in picks])
    out["diode"] = diode
    out["x_s0"], out["x_s1"] = float(ch.x_s0), float(ch.x_s1)
    return out


def compute():
    t0 = time.time()
    res = dict(unit=unit_states(), **chain_states())
    STATES.parent.mkdir(exist_ok=True)
    STATES.write_text(json.dumps(res, indent=1))
    print(f"stored {STATES.name} ({time.time() - t0:.0f} s)")
    return res


# -- drawing helpers ---------------------------------------------------------------------------------------
def band(ax, P, w, **kw):
    """A beam of thickness w (data units) along the centre line P (n x 2), drawn to scale."""
    P = np.asarray(P)
    tng = np.gradient(P, axis=0)
    tng /= np.linalg.norm(tng, axis=1)[:, None]
    nrm = np.c_[-tng[:, 1], tng[:, 0]]
    poly = np.vstack([P + 0.5 * w * nrm, (P - 0.5 * w * nrm)[::-1]])
    ax.fill(poly[:, 0], poly[:, 1], **kw)


def clamp(ax, x0, x1, y, side, depth=0.9):
    """Hatched support (all degrees of freedom held) along y = const, from x0 to x1, on the given side (+1 above)."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y if side > 0 else y - depth), x1 - x0, depth, facecolor="white", edgecolor=INK,
                           hatch="////", lw=1.0, zorder=3))


def spring(ax, xa, xb, y, n=6, amp=0.6, **kw):
    s = np.linspace(0, 1, 2 * n + 1)
    lead = 0.12
    xs = [xa, xa + lead * (xb - xa)]
    ys = [y, y]
    for i, si in enumerate(s[1:-1]):
        xs.append(xa + (lead + (1 - 2 * lead) * si) * (xb - xa))
        ys.append(y + (amp if i % 2 == 0 else -amp))
    xs += [xb - lead * (xb - xa), xb]
    ys += [y, y]
    ax.plot(xs, ys, **kw)


def unit_geometry(U, shape, cx=0.0):
    """Upper beam, lower beam and mass centre of one unit for a stored shape, in the drawing frame.

    Model frame (beam.py): support end A at (0, -v0), mass end B at (L sin(theta0) + u_B, -L cos(theta0)), clamped at
    both ends. The lower beam is the mirror image about the mass's mid-height, as the model assumes (one beam, force
    doubled). Drawing frame: the supports at x = cx, the mass centre at height 0, x of the mass to the right (the
    model's horizontal axis mirrored), so that x = 0 puts the mass left of the supports and x_s0 right of them.
    """
    N = np.asarray(U["shapes"][shape]["nodes"])
    h = U["h_rigid"]
    up = np.c_[-N[:, 0] + cx, N[:, 1] - N[-1, 1] + 0.5 * h]
    low = np.c_[up[:, 0], -up[:, 1]]
    return up, low, np.array([up[-1, 0], 0.0])


MASS_W = 3.175          # mm, drawn width of the mass (the copper cylinder, SI p. 1); the model's mass has no size


def draw_unit(ax, U, shape, cx=0.0, color=BLUE, nodes=False, supports=True, mass_color="#c9c7c1", depth=0.7):
    from matplotlib.patches import Rectangle
    up, low, Bc = unit_geometry(U, shape, cx)
    for P_ in (up, low):
        band(ax, P_, U["t"], color=color, lw=0, zorder=2)
    if nodes:
        ax.plot(up[:, 0], up[:, 1], "o", ms=1.7, mfc="white", mec=INK, mew=0.45, zorder=4)
    h = U["h_rigid"]
    ax.add_patch(Rectangle((Bc[0] - MASS_W / 2, -h / 2), MASS_W, h, facecolor=mass_color, edgecolor=INK, lw=0.9,
                           zorder=3))
    if supports:
        clamp(ax, cx - 1.6, cx + 1.6, up[0, 1], +1, depth=depth)
        clamp(ax, cx - 1.6, cx + 1.6, low[0, 1], -1, depth=depth)
    return up, low, Bc


# -- setup.png ----------------------------------------------------------------------------------------------
def setup_figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import potential as P
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    U = res["unit"]
    t, h, d = U["t"], U["h_rigid"], U["d"]
    fig = plt.figure(figsize=(10.0, 11.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.45, 1.0, 0.5], width_ratios=[1.12, 1.0], hspace=0.34, wspace=0.22)

    # (a) one unit, to scale, at x = 0
    a = fig.add_subplot(gs[0, 0])
    xB_unloaded = -U["L"] * np.sin(np.radians(U["theta0_deg"]))
    for sgn in (1, -1):        # unloaded beams: straight at theta0, supports at d0/2
        a.plot([0.0, xB_unloaded], [sgn * D0 / 2, sgn * h / 2], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        a.plot([-1.6, 1.6], [sgn * D0 / 2] * 2, color=MUTED, lw=0.9, ls=(0, (2, 2)))
    up, low, Bc = draw_unit(a, U, "x_s1", nodes=True)
    xd = -8.2
    a.annotate("", xy=(xd, d / 2), xytext=(xd, -d / 2), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    a.text(xd - 0.3, 0.0, f"d =\n{d:.1f} mm", ha="right", va="center", fontsize=9)
    a.annotate("", xy=(Bc[0] + 4.1, 0.0), xytext=(Bc[0] + 1.8, 0.0),
               arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8))
    a.text(Bc[0] + 4.3, 0.0, "x", color=ORANGE, fontsize=12, va="center", style="italic")
    a.text(Bc[0], 0.0, "mass\n0.419 g", ha="center", va="center", fontsize=8)
    a.text(2.0, 5.6, f"beam: L = {U['L']:.0f} mm\nt = {t:.3f} mm (L/t = 18)\ndepth b = {U['depth']:.1f} mm\n"
           f"(out of plane)\nE = {U['E']:.1f} MPa, neo-Hookean\n{U['n_el']} elements (dots)", fontsize=8.5,
           va="center")
    a.annotate("", xy=up[14] + [0.25, 0.0], xytext=(1.9, 5.6), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a.text(2.0, -6.0, f"dashed: unloaded,\nd0 = {D0:.0f} mm, beams\nstraight, tilt "
           f"{U['theta0_deg']:.0f} deg", fontsize=8.5, color=MUTED, va="center")
    a.annotate("", xy=(0.5 * xB_unloaded, -0.5 * (D0 / 2 + h / 2)), xytext=(1.9, -6.0),
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a.text(0.0, d / 2 + 1.0, f"clamped, moved in by v0 = {U['v0']:.2f} mm", ha="center", va="bottom", fontsize=8.5)
    a.text(0.0, -d / 2 - 1.0, "clamped (mirror image)", ha="center", va="top", fontsize=8.5)
    a.text(2.0, 0.0, "beams clamped to\nthe mass; it slides\nalong x, no rotation", fontsize=8, va="center",
           color=MUTED)
    a.set_aspect("equal")
    a.set_xlim(-10.6, 10.4)
    a.set_ylim(-d / 2 - 2.9, d / 2 + 2.5)
    a.set_xlabel("mm (to scale)")
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_title("(a) One unit as modelled, at x = 0", loc="left", fontsize=10)

    # (b) on-site potential
    b = fig.add_subplot(gs[0, 1])
    pot = P.from_fig3a(D)
    s = pot.summary()
    xx = np.linspace(-0.6, 7.0, 400)
    b.plot(xx, pot.V(xx), color=INK, lw=2.0, label="paper's V, read from Fig. 3A\n(used for the chain)")
    b.plot(U["curve"]["x"], U["curve"]["V"], color=MUTED, lw=1.2, ls=(0, (4, 2)),
           label="our beam model, stated inputs\n(2.4 times weaker)")
    marks = ((s["x_s1"], 0.0, "stable\nx = 0", (0.0, -0.022), "top", "center"),
             (s["x_b"], s["V_b"], f"barrier top\nx = {s['x_b']:.2f} mm\n{s['V_b']:.3f} mJ", (0.0, 0.02), "bottom",
              "center"),
             (s["x_s0"], s["V_s0"], f"stable\nx = {s['x_s0']:.2f} mm\n{s['V_s0']:.3f} mJ", (-0.35, 0.015), "bottom",
              "right"))
    for xv, Vv, lab, (dx, dy), va, ha in marks:
        b.plot(xv, Vv, "o", ms=7, mfc="white", mec=INK, mew=1.6, zorder=4)
        b.text(xv + dx, Vv + dy, lab, ha=ha, va=va, fontsize=8.5)
    b.set_xlabel("x, displacement of the mass (mm)")
    b.set_ylabel("on-site energy V of one unit (mJ)")
    b.set_ylim(-0.10, 0.31)
    b.set_xlim(-0.9, 7.3)
    b.legend(frameon=False, fontsize=8, loc="lower right")
    b.grid(color=GRID, lw=0.6)
    b.set_title(f"(b) Energy of one unit against x, d = {D:.1f} mm", loc="left", fontsize=10)

    # (c) the chain, to scale: unit 1 held at x = 0, the others at x_s0
    c = fig.add_subplot(gs[1, :])
    n_show = 6
    x_rest = unit_geometry(U, "x_s1", 0.0)[2][0]          # mass position at x = 0, relative to its supports
    x_up = unit_geometry(U, "x_s0", 0.0)[2][0]            # mass position at x_s0
    masses = []
    for i in range(n_show):
        _, _, B_i = draw_unit(c, U, "x_s1" if i == 0 else "x_s0", cx=i * SPACING, color=BLUE if i == 0 else ORANGE)
        masses.append(B_i[0])
    for i in range(n_show - 1):
        spring(c, masses[i] + MASS_W / 2, masses[i + 1] - MASS_W / 2, 0.0, n=5, amp=0.55, color=INK, lw=1.0)
    c.plot([masses[-1] + MASS_W / 2, masses[-1] + MASS_W / 2 + 2.5], [0, 0], color=INK, lw=1.0, ls=(0, (1, 2)))
    c.text(masses[-1] + MASS_W / 2 + 2.8, 0.0, "... 50 units\n(300 at 2100 N/m)\nfree end", va="center", fontsize=8.5)
    # unit 1: moved from x_s0 to x = 0 at t = 0 and held there
    for k_, (xg, col) in enumerate(((x_up, MUTED), (SPACING + x_rest, MUTED))):
        c.add_patch(Rectangle((xg - MASS_W / 2, -h / 2), MASS_W, h, facecolor="none", edgecolor=col, lw=0.9,
                              ls=(0, (2, 2)), zorder=3))
    c.annotate("", xy=(masses[0] + MASS_W / 2 + 0.1, -1.4), xytext=(x_up + MASS_W / 2, -1.4),
               arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2))
    clamp(c, masses[0] - MASS_W / 2 - 0.8, masses[0] - MASS_W / 2, -h / 2, +1, depth=h)
    c.text(-11.0, d / 2 + 2.3, "unit 1: moved from x_s0 (dashed box)\nto x = 0 at t = 0, then held", fontsize=8.5,
           va="center", color=BLUE)
    # unit 2: its displacement x_2 from its own x = 0 (dashed box)
    c.annotate("", xy=(masses[1] - MASS_W / 2, 1.0), xytext=(SPACING + x_rest, 1.0),
               arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2))
    c.text(SPACING + x_rest, h / 2 + 0.4, "x_2 = x_s0", color=ORANGE, va="bottom", ha="center", fontsize=8.5)
    c.text(-11.0, -d / 2 - 1.4, "x_i: displacement of mass i from its lower-energy position; the springs act on "
           "x_(i+1) - x_i", fontsize=8.5, va="top")
    c.text(-11.0, -d / 2 - 3.0, "each mass: m = 0.419 g, with damping 0.08 N s/m on its velocity",
           fontsize=8.5, va="top")
    c.text(0.5 * (masses[2] + MASS_W / 2 + masses[3] - MASS_W / 2), -1.1, "k = 80 N/m\n(2100 N/m\nalso run)",
           ha="center", va="top", fontsize=8)
    c.annotate("", xy=(3.45 * SPACING, d / 2 + 2.3), xytext=(1.75 * SPACING, d / 2 + 2.3),
               arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    c.text(2.6 * SPACING, d / 2 + 2.7, "the front runs this way", ha="center", va="bottom", fontsize=8.5)
    c.text(3.65 * SPACING, d / 2 + 2.3, "landscape coordinate: p = number of switched units\n"
           "= sum over the units of (x_s0 - x_i) / x_s0", va="center", fontsize=8.5)
    c.set_aspect("equal")
    c.set_xlim(-11.5, n_show * SPACING + 10.0)
    c.set_ylim(-d / 2 - 4.6, d / 2 + 4.8)
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    c.set_xlabel("mm (to scale; the spacing, 12.4 mm read from Fig. 1A, is not in the model: it converts units/s to m/s)")
    c.set_title("(c) The chain (Eq. 3) at t = 0: blue switched, orange not yet", loc="left", fontsize=10)

    # (d) the diode, not to scale
    e = fig.add_subplot(gs[2, :])
    n = 50
    xs = np.arange(1, n + 1, dtype=float)
    for i in range(n - 1):
        e.plot([xs[i], xs[i + 1]], [0, 0], color=INK, lw=2.8 if i >= 25 else 0.9, zorder=1)
    e.scatter(xs, np.zeros(n), s=30, c="#c9c7c1", edgecolors=INK, linewidths=0.7, zorder=3, marker="s")
    e.axvline(25.5, color=MUTED, lw=1.0, ls="--")
    e.text(13.0, 0.5, "units 1-25: springs k = 80 N/m (thin)", ha="center", fontsize=8.5)
    e.text(38.0, 0.5, "units 26-50: springs k = 2100 N/m (thick)", ha="center", fontsize=8.5)
    e.text(25.5, -0.65, "junction: the spring between\nunits 25 and 26 is soft (80 N/m)", ha="center", va="top",
           fontsize=8.5)
    e.text(1.0, -0.65, "run 1: unit 1 held at x = 0\n(front from the soft end)", ha="left", va="top", fontsize=8.5,
           color=BLUE)
    e.text(50.0, -0.65, "run 2: unit 50 held at x = 0\n(front from the stiff end)", ha="right", va="top",
           fontsize=8.5, color=ORANGE)
    e.set_xlim(0.0, 51.0)
    e.set_ylim(-1.9, 1.0)
    e.set_yticks([])
    e.spines["left"].set_visible(False)
    e.set_xlabel("unit (not to scale)")
    e.set_title("(d) The diode: 25 soft and 25 stiff units, free ends; each unit as in (a)", loc="left", fontsize=10)
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


# -- snapshots.png ------------------------------------------------------------------------------------------
def _blend(sf):
    """Colour of a unit by its switched fraction: orange (not switched) to blue (switched)."""
    from matplotlib.colors import to_rgb
    o, b_ = np.array(to_rgb(ORANGE)), np.array(to_rgb(BLUE))
    w = np.clip(np.asarray(sf), 0.0, 1.0)[:, None]
    return (1 - w) * o + w * b_


def chain_row(ax, x, y, x_s0, x_s1=0.0, k_stiff=None, held=None, label_left="", label_right=""):
    """One chain state: unit i drawn at (i - 1) + x_i / a (in unit spacings), coloured by its switched fraction."""
    n = len(x)
    pos = np.arange(n) + np.asarray(x) / SPACING
    sf = (x_s0 - np.asarray(x)) / (x_s0 - x_s1)
    for i in range(n - 1):
        lw = 2.4 if (k_stiff is not None and i >= k_stiff) else 0.8
        ax.plot(pos[i:i + 2], [y, y], color=MUTED, lw=lw, zorder=1)
    ax.plot(np.arange(n), np.full(n, y - 0.27), "|", ms=6, mew=1.0, color=MUTED, zorder=1)   # x_i = 0 of each unit
    ax.scatter(pos, np.full(n, y), s=22, c=_blend(sf), edgecolors=INK, linewidths=0.4, zorder=3)
    j = np.nonzero((sf[:-1] - 0.5) * (sf[1:] - 0.5) <= 0)[0]
    if len(j):                     # the front: where the switched fraction crosses one half
        i = j[-1] if held == 0 else j[0]          # the leading edge: away from the held end
        f = (0.5 - sf[i]) / (sf[i + 1] - sf[i]) if sf[i + 1] != sf[i] else 0.0
        xf = pos[i] + f * (pos[i + 1] - pos[i])
        ax.plot(xf, y + 0.36, "v", ms=7, color=INK, zorder=4)
    if held is not None:
        ax.plot(pos[held], y, "s", ms=8.5, mfc="none", mec=INK, mew=1.2, zorder=4)
    ax.text(-1.2, y, label_left, ha="right", va="center", fontsize=8.5)
    ax.text(n + 0.4, y, label_right, ha="left", va="center", fontsize=8.5)


def snapshots_figure(res, landscape, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    U = res["unit"]
    fig = plt.figure(figsize=(10.0, 12.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1.15, 0.95], width_ratios=[1, 1, 1, 1.25], hspace=0.42,
                          wspace=0.45)

    # row 1: one unit, beam model (stated inputs), d = 17.5 mm: the three equilibria of the unit, one scale
    names = (("x_s1", "A", BLUE, "stable (lower energy)"), ("x_b", "B", INK, "transition state"),
             ("x_s0", "C", ORANGE, "stable (higher energy)"))
    for k_, (key, lab, col, what) in enumerate(names):
        ax = fig.add_subplot(gs[0, k_])
        sh = U["shapes"][key]
        draw_unit(ax, U, key, color=col)
        ax.plot([0, 0], [-U["d"] / 2, U["d"] / 2], color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=0)
        ax.set_aspect("equal")
        ax.set_xlim(-6.6, 5.6)
        ax.set_ylim(-U["d"] / 2 - 1.3, U["d"] / 2 + 1.3)
        ax.set_xticks([-5, 0, 5])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("mm")
        ax.set_title(f"{lab}: {what}\nx = {sh['x']:.2f} mm, V = {sh['V']:.3f} mJ", loc="left", fontsize=9)
    ax = fig.add_subplot(gs[0, 3])
    ax.plot(U["curve"]["x"], U["curve"]["V"], color=INK, lw=1.6)
    for key, lab, col, _ in names:
        sh = U["shapes"][key]
        ax.plot(sh["x"], sh["V"], "o", ms=8, mfc="white", mec=col, mew=2, zorder=4)
        ax.annotate(lab, (sh["x"], sh["V"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9,
                    color=col, fontweight="bold")
    ax.set_xlabel("x, displacement of the mass (mm)")
    ax.set_ylabel("energy of the unit (mJ)")
    ax.set_ylim(-0.012, 0.095)
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("beam model, energy of the unit", loc="left", fontsize=9)

    # row 2: the uniform chain, k = 80 N/m, potential of Fig. 3A
    xs0, xs1 = res["x_s0"], res["x_s1"]
    ax = fig.add_subplot(gs[1, :3])
    snaps = res["uniform"]["snapshots"]
    for r, sn in enumerate(snaps):
        chain_row(ax, sn["x"], len(snaps) - r, xs0, xs1, held=0, label_left=f"{r + 1}   t = {sn['t']:.0f} ms",
                  label_right=f"p = {sn['p']:.1f}")
    ax.set_xlim(-12.5, 55.5)
    ax.set_ylim(0.3, len(snaps) + 0.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 9, 19, 29, 39, 49])
    ax.set_xticklabels(["1", "10", "20", "30", "40", "50"])
    ax.set_xlabel("unit i, drawn at (i - 1) + x_i / a with a = 12.4 mm; ticks: x_i = 0")
    ax.set_title("Uniform chain, k = 80 N/m, unit 1 held at x = 0 (square)\nblue: switched, orange: not yet, "
                 "triangle: the front", loc="left", fontsize=9)
    ax = fig.add_subplot(gs[1, 3])
    u = res["uniform"]
    ax.plot(u["p"], u["E"], color=INK, lw=1.4)
    for r, sn in enumerate(snaps):
        ax.plot(sn["p"], sn["E"], "o", ms=7, mfc="white", mec=INK, mew=1.4, zorder=4)
        ax.annotate(str(r + 1), (sn["p"], sn["E"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("front position p (switched units)")
    ax.set_ylabel("change of stored energy (mJ)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_title(f"downhill: {res['potential']['dV']:.3f} mJ per unit", loc="left", fontsize=9)

    # row 3: the diode
    ax = fig.add_subplot(gs[2, :3])
    rows = []
    for key, held in (("soft end", 0), ("stiff end", 49)):
        for sn in res["diode"][key]["snapshots"]:
            rows.append((key, held, sn))
    letters = "abcd"
    for r, (key, held, sn) in enumerate(rows):
        chain_row(ax, sn["x"], len(rows) - r, xs0, xs1, k_stiff=25, held=held,
                  label_left=f"{letters[r]}   t = {sn['t']:.1f} ms\n{sn['label']}", label_right=f"p = {sn['p']:.1f}")
    ax.axvline(24.75, color=MUTED, lw=0.9, ls="--", zorder=0)
    ax.text(24.75, len(rows) + 0.75, "junction", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xlim(-12.5, 55.5)
    ax.set_ylim(0.3, len(rows) + 1.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 9, 19, 29, 39, 49])
    ax.set_xticklabels(["1", "10", "20", "30", "40", "50"])
    ax.set_xlabel("unit, drawn at its displacement (soft springs thin, units 1-25; stiff thick, 26-50)")
    ax.set_title("Diode: started at the soft end (a, b; unit 1 held) or at the stiff end (c, d; unit 50 held)",
                 loc="left", fontsize=9)
    ax = fig.add_subplot(gs[2, 3])
    dd = landscape["diode"]["soft"]
    for prof, col, key in ((dd["profile_fwd"], BLUE, "soft end"), (dd["profile_bwd"], ORANGE, "stiff end")):
        pp, EE = np.asarray(prof["p"]), np.asarray(prof["E"])
        ax.plot(pp - pp[0], EE - EE[0], color=col, lw=1.8)
        for r, (k2, held, sn) in enumerate(rows):
            if k2 != key:
                continue
            Ei = float(np.interp(sn["p"], pp, EE)) - EE[0]
            ax.plot(sn["p"] - pp[0], Ei, "o", ms=7, mfc="white", mec=col, mew=1.6, zorder=4)
            ax.annotate(letters[r], (sn["p"] - pp[0], Ei), xytext=(5, 5), textcoords="offset points", fontsize=9,
                        color=col, fontweight="bold")
    ax.set_xlabel("distance the front has travelled (units)")
    ax.set_ylabel("change of stored energy (mJ)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("energy along the path (as in demo.png)", loc="left", fontsize=9)
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true", help="recompute the stored states first")
    args = ap.parse_args()
    t0 = time.time()
    res = compute() if (args.compute or not STATES.exists()) else json.loads(STATES.read_text())
    setup_figure(res, HERE / "setup.png")
    landscape = json.loads((HERE / "results" / "landscape_fig3a.json").read_text())
    snapshots_figure(res, landscape, HERE / "snapshots.png")
    print(f"setup.png and snapshots.png, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
