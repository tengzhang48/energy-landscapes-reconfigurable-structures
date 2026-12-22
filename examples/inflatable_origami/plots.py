"""Figures of the inflatable-origami example (matplotlib, PNG)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

import geometry as G  # noqa: E402

# categorical slots in fixed order (one colour per design, the same in every figure)
COLOR = {"III-C": "#2a78d6", "II-B": "#eb6834", "II-B*": "#1baf7a", "I-A": "#eda100", "I-A*": "#e87ba4",
         "II-neg": "#008300", "II-B43.6": "#7a5af5"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                     "legend.frameon": False, "savefig.dpi": 150})


def read_fig2j(here: Path):
    rows = [ln.split(",") for ln in (here / "results" / "fig2j_read.csv").read_text().splitlines()
            if ln and not ln.startswith("#") and not ln.startswith("design")]
    out = {}
    for d, V, p in rows:
        out.setdefault(d, []).append((float(V), float(p)))
    return {k: np.array(v) for k, v in out.items()}


_STATES = {}


def states_of(name, lr):
    """(unit, x_flat, x_ts, x_exp) of a design from the saved configurations (results/states_*.npz)."""
    import model as M
    import run as R
    u = M.Unit(R.DESIGNS[name], kappa=lr["kappa"], rho=lr["rho"], rest=lr["rest"])
    get = lambda k: _STATES[f"{name}{k}"] if f"{name}{k}" in _STATES else None  # noqa: E731
    return u, get("_xf"), get("_xts"), get("_xe")


def draw_unit(ax, unit, x, color, title=""):
    X = unit.vertices(x)
    X = X - X.mean(axis=0)
    polys = [X[t] for t in unit.facets]
    pc = Poly3DCollection(polys, facecolor=color, edgecolor=INK, linewidth=0.5, alpha=0.55)
    ax.add_collection3d(pc)
    r = np.abs(X).max() * 0.55
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-60)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9, color=INK)


def fig_geometry(r, out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    for key, ls in (("tri1", "-"), ("tri2", "--")):
        t = r["triangles"][key]
        a, b = t["alpha"] * G.DEG, t["beta"] * G.DEG
        w = np.linspace(0, np.sin(b) * (1 - 1e-12), 2000)
        lab = f"({t['alpha']:.0f}°, {t['beta']:.0f}°)"
        axs[0].plot(w, 100 * G.incompatibility(a, b, w), ls, color=COLOR["III-C"], label=lab)
        axs[1].plot(w, 100 * G.volume(a, b, w), ls, color=COLOR["III-C"], label=lab)
    # values read from Fig. 1d
    axs[0].plot([0.7564, 0.3336], [0, 0], "o", ms=6, mfc="white", mec=INK, label="Fig. 1d, read")
    axs[0].plot([0.644], [6.95], "o", ms=6, mfc="white", mec=INK)
    axs[1].plot([0.545, 0.3773], [2.494, 1.396], "o", ms=6, mfc="white", mec=INK, label="Fig. 1d, read")
    axs[0].set_xlabel("height of vertex A, $w_A/\\|AB\\|$")
    axs[0].set_ylabel("incompatibility $\\Delta_{ABC}/\\|AB\\|$ (×10$^{-2}$)")
    axs[1].set_xlabel("height of vertex A, $w_A/\\|AB\\|$")
    axs[1].set_ylabel("volume $V_{ABC}/\\|AB\\|^3$ (×10$^{-2}$)")
    axs[0].legend(loc="upper left")
    axs[1].legend(loc="upper left")
    for name in ("III-C", "II-B", "II-B*", "I-A*"):
        d = {**G.paper_designs(), **G.boundary_designs()}[name]
        w, V, D = G.design_curve(d, 4001)
        m = w <= d.w_c * 1.0005
        axs[2].plot(V[m], 100 * D[m], color=COLOR[name], label=name)
    for V, D in ((0.1000, 2.67), (0.0840, 8.69), (0.0475, 10.00)):
        axs[2].plot([V], [D], "o", ms=6, mfc="white", mec=INK)
        axs[2].plot([V], [0], "o", ms=6, mfc="white", mec=INK)
    axs[2].plot([], [], "o", ms=6, mfc="white", mec=INK, label="Figs. S11c–S13c, read")
    axs[2].set_xlabel("volume $V/\\|AB\\|^3$")
    axs[2].set_ylabel("incompatibility $\\Delta/\\|AB\\|$ (×10$^{-2}$)")
    axs[2].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "geometry.png")
    plt.close(fig)


def fig_sample(r, out: Path, count=1500):
    import part1 as P1
    smp = P1.sample_fig2i(count)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cols = {"I": COLOR["I-A"], "II": COLOR["II-B"], "III": COLOR["III-C"]}
    for kind in ("I", "II", "III"):
        a = smp[kind]
        ax.plot(a[:, 1], a[:, 0], ".", ms=2.5, color=cols[kind], alpha=0.5, label=f"Designs {kind} ({len(a)} random)")
    D = r["designs"]
    offs = {"I-A*": (6, -10), "II-B": (-60, 12), "II-B*": (6, -12), "III-C": (6, 4)}
    for name, lab in (("I-A*", "I-A"), ("II-B", "II-B (printed angles)"), ("II-B*", "II-B*"), ("III-C", "III-C")):
        ax.plot([D[name]["log10_h"]], [D[name]["D_max"]], "o", ms=7, mfc="white", mec=INK)
        ax.annotate(lab, (D[name]["log10_h"], D[name]["D_max"]), xytext=offs[name], textcoords="offset points",
                    fontsize=8, color=INK)
    ax.axvline(0.0, color=MUTED, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(1e-4, 10)
    ax.set_xlabel("inflation constraint, log$_{10}$ h (arc length in V/‖AB‖³, Δ/‖AB‖)")
    ax.set_ylabel("Δ$_{max}$/‖AB‖")
    ax.legend(loc="upper right", fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(out / "sample_fig2i.png")
    plt.close(fig)


def fig_landscape(r, out: Path, name="III-C", meas=None):
    lr = r["land"][name]
    u, xf, xts, xe = states_of(name, lr)
    P = lr["path"]
    Vc = lr["V_c"]
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.9])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    V, E, p = np.asarray(P["V"]), np.asarray(P["E"]), np.asarray(P["p"])
    m = V <= 1.03 * Vc
    sc = 1e5
    ax1.plot(V[m] / Vc, sc * E[m], color=COLOR[name], label="minimum energy at fixed volume")
    if "mep" in lr:
        ax1.plot(np.asarray(lr["mep"]["V"]) / Vc, sc * np.asarray(lr["mep"]["E"]), ":", color=INK, lw=1.2,
                 label="minimum energy path (from the transition state)")
    st = lr["states"]
    ax1.plot([0], [sc * st["flat"]["E"]], "o", ms=7, color=INK)
    ax1.annotate("flat (stable)", (0, sc * st["flat"]["E"]), xytext=(4, 8), textcoords="offset points", fontsize=8)
    if "index" in st.get("expanded", {}):
        ax1.plot([st["expanded"]["V"] / Vc], [sc * st["expanded"]["E"]], "o", ms=7, color=INK)
        ax1.annotate("expanded (stable)", (st["expanded"]["V"] / Vc, sc * st["expanded"]["E"]), xytext=(-40, -14),
                     textcoords="offset points", fontsize=8)
    if lr["ts"].get("index") == 1:
        ax1.plot([lr["ts"]["V"] / Vc], [sc * lr["ts"]["E"]], "D", ms=6, color=INK)
        ax1.annotate("transition state\n(one unstable direction)", (lr["ts"]["V"] / Vc, sc * lr["ts"]["E"]),
                     xytext=(0.03, 0.93), textcoords="axes fraction", fontsize=8, va="top",
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax1.set_xlabel("enclosed volume, $V/V_c$")
    ax1.set_ylabel("elastic energy (×10$^{-5}$ $k_s\\|AB\\|^3$)")
    ax1.set_title(f"{name}: energy landscape along the deployment (κ = {lr['kappa']:g})", fontsize=9)
    ax1.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0.0, 0.72))
    # pressure-volume: the model and the measurement, each scaled by its lowest pressure
    pm = p[m]
    ax2.plot(V[m] / Vc, pm / abs(pm.min()) if pm.min() < 0 else pm / pm.max(), color=COLOR[name],
             label="model, volume control")
    if meas is not None and name in meas:
        a = meas[name]
        start = {"III-C": 13.0, "II-B": 20.3, "I-A": 5.2}[name]
        Vm, pmeas = a[:, 0] - start, a[:, 1]
        zc_up = [Vm[i] for i in range(1, len(pmeas)) if pmeas[i - 1] < 0 <= pmeas[i]]
        Vref = zc_up[-1] if zc_up else Vm.max()
        ax2.plot(Vm / Vref, pmeas / abs(pmeas.min()), "--", color=INK, lw=1.2, label="measured, Fig. 2j (read)")
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_xlim(-0.02, 1.1)
    ax2.set_ylim(-1.2, 1.6)
    ax2.set_xlabel("volume / volume of the expanded state")
    ax2.set_ylabel("pressure / |lowest pressure|")
    ax2.set_title("pressure while filling at a set rate (shapes compared)", fontsize=9)
    ax2.legend(loc="upper left", fontsize=7)
    # barrier under pressure
    if "barriers_under_pressure" in lr:
        bp = np.asarray(lr["barriers_under_pressure"])
        ax3.plot(1e3 * bp[:, 0], sc * bp[:, 1], "-o", ms=4, color=COLOR[name], label="flat → expanded")
        ax3.plot(1e3 * bp[:, 0], sc * bp[:, 2], "-s", ms=4, color=INK, label="expanded → flat")
        ax3.axvline(0, color=MUTED, lw=0.8)
        ax3.set_xlabel("pressure (×10$^{-3}$ $k_s$; negative = suction)")
        ax3.set_ylabel("barrier (×10$^{-5}$ $k_s\\|AB\\|^3$)")
        ax3.set_title(f"barriers under pressure (snaps open at {1e3 * lr['tilt']['p_deploy']:.2g},\n"
                      f"folds back at {1e3 * lr['tilt']['p_fold']:.2g}, ×10$^{{-3}}$ $k_s$)", fontsize=8)
        ax3.legend(fontsize=7)
    # the three shapes
    for k, (x, lab) in enumerate(((xf, "flat (stable)"), (xts, "transition state"), (xe, "expanded (stable)"))):
        ax = fig.add_subplot(gs[1, k], projection="3d")
        if x is not None:
            draw_unit(ax, u, x, COLOR[name], lab)
    fig.tight_layout()
    fig.savefig(out / f"landscape_{name.replace('*', 'star')}.png")
    plt.close(fig)


def fig_pv_designs(r, out: Path, meas=None):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, lr in r["land"].items():
        P = lr["path"]
        V, p = np.asarray(P["V"]), np.asarray(P["p"])
        m = (V <= 1.02 * lr["V_c"]) & np.asarray(P["ok"], bool)     # converged volume steps only
        axs[0].plot(V[m] / lr["V_c"], 1e3 * p[m], color=COLOR[name], label=name)
        folds = (lr.get("curve") or {}).get("folds_V") or []
        if folds:                    # the curve of equilibria turns back in volume: volume control jumps here
            f = folds[0]
            axs[0].plot([f["V"]], [1e3 * f["p"]], "x", color=COLOR[name], ms=7, mew=1.6)
    axs[0].axhline(0, color=MUTED, lw=0.8)
    axs[0].set_ylim(-15, 25)
    axs[0].set_xlabel("enclosed volume, $V/V_c$")
    axs[0].set_ylabel("pressure (×10$^{-3}$ $k_s$)")
    axs[0].set_title(f"model, volume control, κ = {next(iter(r['land'].values()))['kappa']:g}", fontsize=9)
    axs[0].legend(fontsize=7, loc="upper left")
    axs[0].text(0.98, 0.03, "× : the curve of equilibria turns back in volume", transform=axs[0].transAxes,
                ha="right", va="bottom", fontsize=7, color=MUTED)
    if meas is not None:
        starts = {"III-C": 13.0, "II-B": 20.3, "I-A": 5.2}
        for name in ("III-C", "II-B", "I-A"):
            a = meas[name]
            axs[1].plot(a[:, 0] - starts[name], a[:, 1], color=COLOR[name], label=name)
        axs[1].axhline(0, color=MUTED, lw=0.8)
        axs[1].set_xlabel("water injected (ml, from the start of each curve)")
        axs[1].set_ylabel("pressure (kPa)")
        axs[1].set_title("measured, Fig. 2j (read)", fontsize=9)
        axs[1].set_ylim(-3.5, 4.2)
        axs[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "pressure_volume.png")
    plt.close(fig)


def fig_kappa(sc, D, out: Path, rho=1e3):
    """kappa_c of every design against Delta_max, and the softening of the expanded state."""
    if not sc:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    names = [n for n in ("I-A", "I-A*", "II-B*", "II-B43.6", "II-B", "II-neg", "III-C") if f"kappa_c {n}" in sc]
    for name in names:
        kc = sc[f"kappa_c {name}"]
        rows = [tuple(row[:4]) for row in kc["rows"] if row[4]]
        if kc.get("lo") and kc.get("lam_at_lo"):
            rows.append((kc["lo"], 0.0, 0.0, kc["lam_at_lo"]))      # the last minimum found by bisection
        rows = np.array(sorted(rows))
        if len(rows):
            axs[0].plot(rows[:, 0], rows[:, 3], color=COLOR[name], label=name)
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("κ = hinge bending / hinge stretching stiffness")
    axs[0].set_ylabel("lowest Hessian eigenvalue\nat the expanded state")
    axs[0].set_title("the expanded state softens and disappears at κ$_c$", fontsize=9)
    axs[0].legend(fontsize=7)
    import run as R
    for name in names:
        kc = sc[f"kappa_c {name}"]
        Dm = D[name]["D_max"] if name in D else G.design_features(R.DESIGNS[name])["D_max"]
        if kc["lo"] and kc["hi"]:
            k = np.sqrt(kc["lo"] * kc["hi"])
            axs[1].plot([Dm], [k], "o", ms=8, color=COLOR[name])
            off = {"I-A*": (6, -12), "I-A": (6, 2), "II-B43.6": (-48, 4)}.get(name, (6, -3))
            axs[1].annotate(name, (Dm, k), xytext=off, textcoords="offset points", fontsize=8)
    lo = sc.get("kappa_c I-A", {}).get("hi")
    hi = sc.get("kappa_c II-B*", {}).get("lo")
    if lo and hi:
        axs[1].axhspan(lo, hi, color=GRID, zorder=0)
        axs[1].text(0.12, np.sqrt(lo * hi), "model agrees with the tests:\nI-A one state, II-B and III-C two",
                    fontsize=7, color=MUTED, va="center")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Δ$_{max}$/‖AB‖ (closed form)")
    axs[1].set_ylabel("κ$_c$ (two stable states below)")
    axs[1].set_title(f"bistable below κ$_c$ (ρ = {rho:g})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "kappa_critical.png")
    plt.close(fig)


def fig_inflation(sc, out: Path):
    """The curve of equilibria under pressure from the flat state, log h = 0 against log h < 0."""
    names = [n for n in ("II-B*", "II-B", "II-neg") if f"pressure_curve {n}" in sc]
    if not names:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for name in names:
        c = sc[f"pressure_curve {name}"]
        V, p, E = np.asarray(c["V"]), np.asarray(c["p"]), np.asarray(c["E"])
        lh = c["log10_h"] if abs(c["log10_h"]) >= 0.005 else 0.0
        lab = f"{name} (log$_{{10}}$ h = {lh:.2f})"
        axs[0].plot(V, 1e3 * p, color=COLOR[name], label=lab)
        axs[1].plot(V, 1e5 * E, color=COLOR[name], label=lab)
        for f in c["folds_V"]:
            axs[0].plot([f["V"]], [1e3 * f["p"]], "x", ms=8, color=INK)
            axs[1].plot([f["V"]], [1e5 * f["E"]], "x", ms=8, color=INK)
        for st in c["stationary"]:
            mk = "D" if st["index"] == 1 else "o"
            axs[1].plot([st["V"]], [1e5 * st["E"]], mk, ms=5, color=INK)
    axs[0].plot([], [], "x", ms=8, color=INK, label="volume turns back (volume control must jump)")
    axs[0].axhline(0, color=MUTED, lw=0.8)
    axs[0].set_xlim(0.6, 1.08)
    axs[0].set_ylim(-12, 8)
    axs[0].set_xlabel("enclosed volume, $V/V_c$")
    axs[0].set_ylabel("pressure (×10$^{-3}$ $k_s$)")
    axs[0].set_title("equilibria under pressure, followed from the flat state", fontsize=9)
    axs[0].legend(fontsize=7, loc="lower left")
    axs[1].set_xlim(0.6, 1.08)
    axs[1].set_ylim(0, 12)
    axs[1].set_xlabel("enclosed volume, $V/V_c$")
    axs[1].set_ylabel("elastic energy (×10$^{-5}$ $k_s\\|AB\\|^3$)")
    axs[1].set_title("energy on the same curves (◆ transition state, ● minimum)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "inflation_constraint.png")
    plt.close(fig)


def fig_demo(r, out: Path, name="III-C"):
    """One figure for DEMO.md: three shapes on the energy profile, and the pressure while filling."""
    lr = r["land"][name]
    u, xf, xts, xe = states_of(name, lr)
    P = lr["path"]
    Vc = lr["V_c"]
    V, E, p = np.asarray(P["V"]), np.asarray(P["E"]), np.asarray(P["p"])
    m = V <= 1.02 * Vc
    fig = plt.figure(figsize=(10, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.3])
    for k, (x, lab) in enumerate(((xf, "1. folded flat"), (xts, "2. the hump (transition state)"),
                                  (xe, "3. open and locked"))):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        draw_unit(ax, u, x, COLOR[name], lab)
    ax = fig.add_subplot(gs[1, :2]) if False else fig.add_subplot(gs[1, 0:2])
    ax.plot(V[m] / Vc, E[m] / lr["ts"]["E"], color=COLOR[name])
    for (vv, ee, lab) in ((0.0, lr["states"]["flat"]["E"], "1"), (lr["ts"]["V"] / Vc, lr["ts"]["E"], "2"),
                          (lr["states"]["expanded"]["V"] / Vc, lr["states"]["expanded"]["E"], "3")):
        ax.plot([vv], [ee / lr["ts"]["E"]], "o", ms=7, color=INK)
        ax.annotate(lab, (vv, ee / lr["ts"]["E"]), xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("how much water is inside (volume / volume when open)")
    ax.set_ylabel("stored elastic energy\n(/ energy at the hump)")
    ax.set_ylim(-0.05, 1.25)
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.plot(V[m] / Vc, p[m] / abs(p[m].min()), color=COLOR[name], label="model")
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.fill_between(V[m] / Vc, p[m] / abs(p[m].min()), 0, where=p[m] < 0, color=COLOR[name], alpha=0.2)
    ax2.annotate("suction region: the unit\npulls itself open", (0.9, -0.6), xytext=(0.15, -0.9), fontsize=8,
                 arrowprops=dict(arrowstyle="-", color=MUTED))
    ax2.set_xlabel("volume / volume when open")
    ax2.set_ylabel("pressure needed\n(/ largest suction)")
    ax2.set_ylim(-1.15, 1.0)
    fig.tight_layout()
    fig.savefig(out / "demo.png")
    plt.close(fig)


def fig_rest_map(rm, out: Path, kappas=((1e-6, "κ of the pictures"), (6e-8, "thin-strip estimate"))):
    """Stable states over (rest, kappa) for every design of results/rest_map.json: below both lines two states;
    between them one (on the side whose line is higher); the last panel: where the model gives the measured
    classification (I-A one state on the flat side, II-B and III-C two)."""
    import rest_map as RM
    names = [n for n in RM.NAMES if n in rm]
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    kmin, kmax = RM.K0, RM.K_MAX
    for ax, name in zip(axs.flat, names):
        rows = RM.entries(rm, name)
        r_ = np.array([e["rest"] for e in rows])
        kf = np.array([e["kappa_flat"] if e["kappa_flat"] is not None else kmax for e in rows])
        kd = np.array([e["kappa_dep"] if e["kappa_dep"] is not None else kmax for e in rows])
        two = np.minimum(kf, kd)
        ax.fill_between(r_, kmin, two, color="#2a78d6", alpha=0.18, lw=0)
        ax.fill_between(r_, two, kf, where=kf > two, color="#eda100", alpha=0.25, lw=0, interpolate=True)
        ax.fill_between(r_, two, kd, where=kd > two, color="#1baf7a", alpha=0.25, lw=0, interpolate=True)
        ax.plot(r_, kf, "o-", color="#eda100", ms=3, lw=1.2, label="flat-side minimum lost")
        ax.plot(r_, kd, "s-", color="#1baf7a", ms=3, lw=1.2, label="deployed-side minimum lost")
        for k, lab in kappas:
            ax.axhline(k, color=MUTED, lw=0.7, ls="--" if k < 1e-6 else ":")
        ax.set_yscale("log")
        ax.set_ylim(kmin, kmax)
        ax.set_title(name, fontsize=9, color=COLOR.get(name, INK))
    for ax in axs[-1]:
        ax.set_xlabel("rest (0: flat, 1: deployed)")
    for ax in axs[:, 0]:
        ax.set_ylabel("κ = k_b / (k_s ||AB||²)")
    axs.flat[0].legend(fontsize=6.5, loc="upper right")
    axs.flat[0].text(0.03, 0.04, "blue: two states\nyellow: flat side only\ngreen: deployed side only\n"
                     "dotted: κ = 1e-6, dashed: 6e-8\nlines join the computed rest values;\n"
                     "points at 1e-3: kept to the end of the scan", transform=axs.flat[0].transAxes, fontsize=6,
                     va="bottom")
    ax = axs.flat[-1]
    reg = RM.region(rm)
    for (ia, ib), rows in reg.items():
        rr = np.array([row[0] for row in rows])
        lo = np.array([row[1] for row in rows])
        hi = np.array([row[2] for row in rows])
        ok = hi > lo
        if ib == "II-B*" and ia == "I-A":
            ax.fill_between(rr, np.where(ok, lo, np.nan), np.where(ok, hi, np.nan), color="#7a5af5", alpha=0.25,
                            lw=0, label=f"{ia}, {ib}, III-C")
        ax.plot(rr[ok], hi[ok], lw=1.0, label=f"upper: {ib}" if ia == "I-A" else None,
                color=COLOR.get(ib, INK), ls="-" if ia == "I-A" else "--")
        ax.plot(rr[ok], lo[ok], lw=1.0, color=COLOR.get(ia, INK), ls="-", label=f"lower: {ia}" if ib == "II-B*" else None)
    for k, lab in kappas:
        ax.axhline(k, color=MUTED, lw=0.7, ls="--" if k < 1e-6 else ":")
    ax.set_title("measured classification (I-A one, II-B and III-C two)", fontsize=8)
    ax.legend(fontsize=6, loc="upper left")
    for ax in axs.flat[len(names):-1]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "rest_map.png")
    plt.close(fig)


def all_figures(r, here: Path, states_file=None):
    """All figures from a run's JSON (``r``) and its saved configurations (``states_file``)."""
    if states_file is not None and Path(states_file).exists():
        _STATES.update(dict(np.load(states_file)))
    meas = read_fig2j(here)
    fig_geometry(r, here)
    fig_sample(r, here)
    for name, lr in r["land"].items():
        if lr["ts"].get("index") == 1 and f"{name}_xts" in _STATES:
            fig_landscape(r, here, name, meas)
    if len(r["land"]) > 1:
        fig_pv_designs(r, here, meas)
    import json
    scp = here / "results" / "scans.json"
    if scp.exists():
        sc = json.loads(scp.read_text())
        fig_kappa(sc, r["designs"], here)
        fig_inflation(sc, here)
    if "III-C" in r["land"] and r["land"]["III-C"]["ts"].get("index") == 1 and "III-C_xts" in _STATES:
        fig_demo(r, here)
    rmp = here / "results" / "rest_map.json"
    if rmp.exists():
        fig_rest_map(json.loads(rmp.read_text()), here)
    if "III-C" in r["land"] and r["land"]["III-C"]["ts"].get("index") == 1 and "III-C_xts" in _STATES:
        import setup_figures
        setup_figures.make(here, r, dict(_STATES))


if __name__ == "__main__":
    import json
    import os
    import sys
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    if "--setup" in sys.argv:              # only setup.png and snapshots.png
        import setup_figures
        setup_figures.make(HERE)
    else:
        tag = sys.argv[1] if len(sys.argv) > 1 else "default"
        all_figures(json.loads((HERE / "results" / f"run_{tag}.json").read_text()), HERE,
                    HERE / "results" / f"states_{tag}.npz")
