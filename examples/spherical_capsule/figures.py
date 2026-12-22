"""Figures of the capsule example: setup.png, snapshots.png, branches.png, landscape.png, compare_paper.png.

    python figures.py            # the paper's case from the stored results (no new computation, about 20 s)

From run.py (``--plot``) the figures are drawn from the result just computed. Only the paper's case at N = 200 is
written into the example folder; any other run (another stiffness, another N, another --volume) writes into
results/figures_<tag>/ and never overwrites the stored figures. The minimum energy paths (left panel of
landscape.png) are those of studies/string_path.py, stored for the paper's stiffnesses at N = 200; they are drawn
only when they belong to the stiffness and N of the result, and the panel says so otherwise.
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

INK, MUTED, GRID = "#0b0b0b", "#8a8986", "#e6e5e1"
C1, C2, C3 = "#2a78d6", "#c0392b", "#1baf7a"          # branch 1 (sphere), 2 (one dimple), 3 (two dimples)
STAB = {"both": "#2a78d6", "volume": "#eb6834", "unstable": "#7a7a7a"}
CASE_COLORS = ["#c0392b", "#1f618d", "#7d3c98", "#b9770e"]
PAPER = ("0.001", "0.01")
MODES = {"0.001": dict(l=5, v=0.912748, p_over_pcb=1.007324), "0.01": dict(l=3, v=0.763452, p_over_pcb=1.030021)}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": INK})
    return plt


def load():
    r = json.loads((HERE / "results" / "run_paper_N200.json").read_text())
    st = dict(np.load(HERE / "results" / "states_paper_N200.npz"))
    return r, st


def shape(arr, N):
    return arr[: N + 1], arr[N + 1:]


def _keys(r):
    return list(r["cases"].keys())


def _thickness(EB, nu=0.5):
    return float(np.sqrt(12 * (1 - nu ** 2) * EB))           # H0/R0 from Eq. 29


# ----------------------------------------------------------------------------------------------- setup
def fig_setup(r, plt, folder):
    from reconfig.models.axisym_shell import AxisymShell
    N = r["N"]
    fig = plt.figure(figsize=(10.0, 4.8))
    ax = fig.add_axes([0.02, 0.06, 0.40, 0.86])
    th = np.linspace(0, 2 * np.pi, 400)
    shades = ["#9e9d99", "#d9d8d4", "#c8c7c2", "#b0afaa"]
    cases = sorted(((r["cases"][k]["EB"], k) for k in _keys(r)), reverse=True)
    for j, (EB, k) in enumerate(cases):
        H = _thickness(EB)
        ax.fill(np.concatenate([(1 + H / 2) * np.sin(th), (1 - H / 2) * np.sin(th[::-1])]),
                np.concatenate([1 - (1 + H / 2) * np.cos(th), 1 - (1 - H / 2) * np.cos(th[::-1])]),
                color=shades[(j + 1) % len(shades)] if len(cases) > 1 else shades[0], lw=0,
                label=f"H0/R0 = {H:.3g} (E_B~ = {EB:g})")
    ax.plot(np.sin(th), 1 - np.cos(th), color=INK, lw=1.0, label="mid-surface, rest radius R0")
    ax.axvline(0, color=MUTED, lw=0.8, ls="-.")
    ax.text(0.03, 2.33, "axis of symmetry", fontsize=7, color=MUTED)
    ax.plot([0], [0], "o", color=INK, ms=4)
    ax.plot([-0.12, 0.12], [-0.13, -0.13], color=INK, lw=1.2)
    ax.plot([-0.06, 0, 0.06, -0.06], [-0.13, 0, -0.13, -0.13], color=INK, lw=0.8)
    ax.text(0.16, -0.17, "south pole: z = 0 held\n(removes the rigid translation)", fontsize=7, va="center")
    ax.plot([0], [2], "o", color=INK, ms=4)
    ax.text(0.08, 2.08, "north pole: r = 0, free in z", fontsize=7)
    for a in np.linspace(0.35, 2 * np.pi - 0.35, 9):
        x = np.sin(a)
        ax.annotate("", xy=(0.80 * x, 1 - 0.80 * np.cos(a)), xytext=(1.18 * x, 1 - 1.18 * np.cos(a)),
                    arrowprops=dict(arrowstyle="->", color=C1, lw=0.9))
    ax.text(-1.45, -0.27, "liquid volume V prescribed;\npressure p < 0 is its Lagrange multiplier\n"
            "(or p prescribed: pressure control)", fontsize=7, color=C1, va="top")
    ax.plot([0, np.sin(1.0)], [1, 1 - np.cos(1.0)], color=INK, lw=0.7)
    ax.text(0.30, 0.78, "R0", fontsize=8)
    a = np.linspace(0, 1.0, 50)
    ax.plot(1.07 * np.sin(a), 1 - 1.07 * np.cos(a), color=C2, lw=1.4)
    ax.text(0.98, -0.02, "s0: rest arc\nlength from\nthe south pole", fontsize=7, color=C2, va="bottom")
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.6)
    ax.set_ylim(-0.66, 2.45)
    ax.axis("off")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.0))
    ax.set_title("capsule (to scale): E H0 = 1, R0 = 1, nu = 0.5", fontsize=9)
    ax2 = fig.add_axes([0.45, 0.42, 0.30, 0.34])
    s = AxisymShell(N, 1e-3)
    n = min(13, N)
    ax2.plot(s.r0[:n], s.z0[:n], "-", color=INK, lw=1.0)
    ax2.plot(-s.r0[:4], s.z0[:4], "-", color=MUTED, lw=0.8)
    ax2.plot(s.r0[:n], s.z0[:n], "o", color=INK, ms=3.5, label="nodes (r_i, z_i): K_s, K_phi here")
    mid_r, mid_z = 0.5 * (s.r0[:n - 1] + s.r0[1:n]), 0.5 * (s.z0[:n - 1] + s.z0[1:n])
    ax2.plot(mid_r, mid_z, "s", mfc="white", mec=C2, ms=3.5, label="segment midpoints: e_s, e_phi here")
    ax2.axvline(0, color=MUTED, lw=0.8, ls="-.")
    ax2.set_aspect("equal")
    lim = 1.6 * s.r0[n - 1]
    ax2.set_xlim(-0.25 * lim, lim)
    ax2.set_ylim(-0.03 * lim, 0.2 * lim)
    ax2.set_xlabel("r / R0")
    ax2.set_ylabel("z / R0")
    ax2.set_title(f"meridian near the south pole, N = {N},\nsegment length {s.l0:.4f} R0 (to scale)", fontsize=8,
                  pad=10)
    ax2.grid(True, color=GRID, lw=0.5)
    fig.text(0.45, 0.25, "grey: the meridian continues as its mirror image\nacross the axis, so the pole has no kink",
             fontsize=7, color=MUTED)
    h, lb = ax2.get_legend_handles_labels()
    fig.legend(h, lb, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.45, 0.20))
    ax3 = fig.add_axes([0.77, 0.12, 0.22, 0.76])
    ax3.axis("off")
    txt = (f"unknowns: r_i, z_i of the nodes\n(2N - 1 = {2 * N - 1} at N = {N})\n\n"
           "energy: Eq. 7 of the paper,\nstretching on segments,\nbending at nodes\n\n"
           "controls in the pictures:\n  V / V0 (fixed volume)\n  p / |p_cb| (fixed pressure)\n"
           "  arc length along the\n  minimum energy path\n\n"
           "stiffness: E_B~ = E_B/(E H0 R0^2)\n  = " + ", ".join(f"{EB:g}" for EB, _ in sorted(cases)) + "\n\n"
           "deformations: axisymmetric,\nno torsion (as in the paper)")
    ax3.text(0.0, 1.0, txt, fontsize=7.5, va="top", family="monospace")
    fig.savefig(folder / "setup.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- snapshots
def _contact_note(c):
    si = c["branches"]["b2"].get("self_intersection") or {}
    v = si.get("V_first_crossing")
    return "" if v is None else f" (contact: {v:.4f})"


def fig_snapshots(r, st, plt, folder):
    from reconfig.models.axisym_shell import AxisymShell
    key = "0.001" if "0.001" in r["cases"] else _keys(r)[0]
    c = r["cases"][key]
    EB, N = c["EB"], r["N"]
    s = AxisymShell(N, EB)
    if f"{key}_Vc_shapes" not in st:
        return
    sph, ts, dim = st[f"{key}_Vc_shapes"]
    b2s, b2i = st[f"{key}_b2_shapes"], st[f"{key}_b2_shape_idx"]
    V2 = st[f"{key}_b2_V"] / s.V0
    E2 = st[f"{key}_b2_E"]
    k_half = int(np.argmin(np.abs(V2[b2i] - 0.5 * (V2.min() + c["V_c"]))))
    vc = c["V_c"]
    Ec = st[f"{key}_Vc_E"]
    states = [
        ("1 rest, v = 1", np.concatenate([s.r0, s.z0]), C1, 1.0, 0.0),
        (f"2 sphere at v = {vc:.3f} = V_c\n(stable)", sph, C1, vc, Ec[0]),
        (f"3 transition state, v = {vc:.3f}\n(index 1)", ts, "#7a7a7a", vc, Ec[1]),
        (f"4 one dimple, v = {vc:.3f}\n(stable, same energy as 2)", dim, C2, vc, Ec[2]),
        (f"5 one dimple, v = {V2[b2i][k_half]:.2f}", b2s[k_half].astype(float), C2, V2[b2i][k_half], E2[b2i][k_half]),
        ("6 last point before contact\n" + f"v = {V2[b2i][0]:.3f}" + _contact_note(c), b2s[0].astype(float), C2,
         V2[b2i][0], E2[b2i][0]),
    ]
    fig = plt.figure(figsize=(12.0, 4.8))
    for j, (title, arr, col, v, E) in enumerate(states):
        ax = fig.add_subplot(2, 4, [1, 2, 3, 5, 6, 7][j])
        rr, zz = shape(arr, N)
        zz = zz - 0.5 * (zz.max() + zz.min())
        X = np.concatenate([rr, -rr[::-1]])
        Z = np.concatenate([zz, zz[::-1]])
        ax.fill(X, Z, color="#dbe9f7", lw=0)
        ax.plot(X, Z, "-", color=col, lw=2.2, solid_capstyle="round", alpha=0.85)
        ax.plot(X, Z, "-", color=INK, lw=0.4)
        ax.axvline(0, color=MUTED, lw=0.5, ls="-.")
        ax.set_aspect("equal")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.1, 1.1)
        ax.axis("off")
        ax.set_title(title, fontsize=8)
    ax = fig.add_subplot(1, 4, 4)
    for name, col, lab in (("b2", C2, "branch 2 (one dimple)"), ("b3", C3, "branch 3 (two dimples)")):
        ax.plot(st[f"{key}_{name}_V"] / s.V0, st[f"{key}_{name}_E"], "-", color=col, lw=1.5, label=lab)
    lam = np.linspace(0.45 ** (1 / 3), 1, 300)
    ax.plot(lam ** 3, 8 * np.pi * (lam - 1) ** 2, "-", color=C1, lw=1.5, label="branch 1 (sphere, Eq. 31)")
    for j in (0, 4, 5):
        title, arr, col, v, E = states[j]
        ax.plot([v], [E], "o", color=col, mec=INK, ms=5)
        ax.annotate(str(j + 1), (v, E), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.plot([vc], [Ec[0]], "o", color=C1, mec=INK, ms=5)
    ax.annotate("2-4 (zoom)", (vc, Ec[0]), textcoords="offset points", xytext=(-52, 8), fontsize=7)
    Emax = float(np.max(E2)) * 1.08
    ax.set_xlim(max(0.0, V2.min() - 0.05), 1.02)
    ax.set_ylim(-0.04 * Emax, Emax)
    ax.set_xlabel("volume V / V0")
    ax.set_ylabel("energy F / (E H0 R0^2)")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_title(f"E_B~ = {EB:g}, N = {N}: the states 1-6", fontsize=8)
    ins = ax.inset_axes([0.2, 0.08, 0.42, 0.34])
    for name, col in (("b2", C2), ("b3", C3)):
        ins.plot(st[f"{key}_{name}_V"] / s.V0, st[f"{key}_{name}_E"], "-", color=col, lw=1.2)
    ins.plot(lam ** 3, 8 * np.pi * (lam - 1) ** 2 * s.A0 / (4 * np.pi), "-", color=C1, lw=1.2)
    for j, dx, dy in ((1, -14, -4), (2, 4, 2), (3, 6, -9)):
        title, arr, col, v, E = states[j]
        ins.plot([v], [E], "o", color=col, mec=INK, ms=4)
        ins.annotate(str(j + 1), (v, E), textcoords="offset points", xytext=(dx, dy), fontsize=7)
    w = 0.015
    ins.set_xlim(vc - w, vc + 0.6 * w)
    lo_, hi_ = min(Ec) * 0.93, max(Ec) * 1.12
    ins.set_ylim(lo_, hi_)
    ins.tick_params(labelsize=6)
    ins.set_title("near V_c: 2 and 4 equal, 3 above", fontsize=6.5)
    fig.text(0.01, 0.01, "Cross-sections through the axis (dash-dot) of the computed shapes, at one scale; the shell "
             "line width is not to scale. States 2, 3, 4 share the volume V_c.", fontsize=7, color=MUTED)
    fig.subplots_adjust(left=0.0, right=0.99, top=0.92, bottom=0.22, wspace=0.0, hspace=0.25)
    fig.savefig(folder / "snapshots.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- branches
def _labelled_curve(V, P, X, Y, iv, v_ext=None, k_turn=None):
    """Densify a branch (cubic in the path index, 40 points per step) and give each piece its stability: the
    index under volume control from the nearest path point, the index under pressure control from it and the sign
    of dV/dp along the densified curve (index_p = index_v + 1 - [dV/dp > 0], Haynsworth), so the colour changes
    where dV/dp changes sign (the pressure extremum), not at a path point."""
    from scipy.interpolate import CubicSpline
    k = np.arange(len(V))
    t = np.linspace(0, len(V) - 1, 40 * (len(V) - 1) + 1)
    # cubic in the path index, so that a pressure extremum between two path points is placed inside the step
    Vd, Pd = CubicSpline(k, V)(t), CubicSpline(k, P)(t)
    Xd, Yd = CubicSpline(k, X)(t), CubicSpline(k, Y)(t)
    ivd = np.asarray(iv)[np.clip(np.round(t).astype(int), 0, len(V) - 1)]
    dV, dp = np.gradient(Vd), np.gradient(Pd)
    s = dV * dp                                                # sign of dV/dp
    ipd = ivd + 1 - (s > 0)
    if v_ext is not None and k_turn is not None:
        # on the lower part the pressure index changes at the located pressure extremum
        low = (t < k_turn) & (ivd == 0)
        ipd[low] = np.where(Vd[low] < v_ext, 0, 1)
    lab = np.where((ipd == 0) & (ivd == 0), "both", np.where(ivd == 0, "volume", "unstable"))
    return Xd, Yd, lab


def _draw_runs(ax, X, Y, lab):
    """One polyline per run of equal label (so that dashes stay visible where the points are dense)."""
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            ls = "-" if lab[start] != "unstable" else (0, (2.5, 2.0))
            ax.plot(X[start:i + 1], Y[start:i + 1], linestyle=ls, color=STAB[lab[start]], lw=1.8)
            start = i


def fig_branches(r, st, plt, folder):
    from reconfig.models.axisym_shell import AxisymShell
    keys = _keys(r)
    fig, axs = plt.subplots(2, len(keys), figsize=(5.0 * len(keys), 7.0), squeeze=False)
    for col, key in enumerate(keys):
        c = r["cases"][key]
        EB = c["EB"]
        s = AxisymShell(r["N"], EB)
        pc = 4 * np.sqrt(EB)
        lam = np.linspace(0.3 ** (1 / 3), 1.0, 400)
        p1 = 4 * (lam - 1) / lam ** 2
        first = c["instability"]["crossings"][0]
        vmin = float(min(st[f"{key}_b2_V"].min(), st[f"{key}_b3_V"].min()) / s.V0)
        for row, kind in enumerate(("FV", "pV")):
            ax = axs[row, col]
            stable = lam ** 3 >= first["v"]
            y1 = 8 * np.pi * (lam - 1) ** 2 if kind == "FV" else p1 / pc
            ax.plot(lam[stable] ** 3, y1[stable], "-", color=STAB["both"], lw=1.8)
            ax.plot(lam[~stable] ** 3, y1[~stable], linestyle=(0, (2.5, 2.0)), color=STAB["unstable"], lw=1.8)
            for name in ("b2", "b3"):
                V = st[f"{key}_{name}_V"] / s.V0
                P = st[f"{key}_{name}_p"]
                y = st[f"{key}_{name}_E"] if kind == "FV" else P / pc
                b = c["branches"][name]
                pe = b.get("p_extremum")
                Xd, Yd, lab = _labelled_curve(V, P, V, y, st[f"{key}_{name}_index_v"],
                                              v_ext=pe["v"] if pe else None, k_turn=b.get("k_turn"))
                _draw_runs(ax, Xd, Yd, lab)
                k = len(V) // 3
                ax.annotate({"b2": "2", "b3": "3"}[name], (V[k], y[k]), textcoords="offset points",
                            xytext=(3, 5 if kind == "FV" else -10), fontsize=9)
            ax.set_xlabel("volume V / V0")
            ax.set_ylabel("energy F / (E H0 R0^2)" if kind == "FV" else "pressure p / |p_cb|")
            ax.grid(True, color=GRID, lw=0.5)
            ymax = 1.15 * float(max(st[f"{key}_b2_E"].max(), st[f"{key}_b3_E"].max()))
            if kind == "FV":
                ax.set_ylim(0, ymax)
            else:
                ax.set_ylim(-1.3, 0.05)
            ax.set_xlim(max(0.0, vmin - 0.05), 1.0)
            ax.set_title(f"E_B~ = {EB:g}" + (f": V_c = {c['V_c']:.4f}" if kind == "FV" else ""), fontsize=9)
    for lab, colr, ls in (("stable at fixed volume and at fixed pressure", STAB["both"], "-"),
                          ("stable at fixed volume only", STAB["volume"], "-"),
                          ("unstable (index >= 1 at fixed volume)", STAB["unstable"], (0, (2.5, 2.0)))):
        axs[0, 0].plot([], [], linestyle=ls, color=colr, lw=1.8, label=lab)
    axs[0, 0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.text(0.01, 0.005, f"Index from the Hessian of F - pV (axisymmetric deformations, N = {r['N']}); the colour changes "
             "where dV/dp changes sign (located on the path).\nBranch 1 from the closed form, unstable beyond the first "
             "loss of stability of the discrete sphere.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(folder / "branches.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- landscape
def fig_landscape(r, st, plt, folder):
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.1))
    ax = axs[0]
    shades = {"0.001": [C2, "#e59866"], "0.01": ["#1f618d", "#85c1e9"]}
    drawn = 0
    for key in _keys(r):
        p = HERE / "results" / f"string_EB{key}_N{r['N']}_straight_rest.json"
        if not p.exists() or key not in shades:
            continue
        res = json.loads(p.read_text())
        for j, (kv, out) in enumerate(sorted(res.items(), key=lambda kv: -float(kv[0]))):
            cl = out["climb"]
            L = np.array(cl["arc"]) / cl["arc"][-1]
            bar = out["E_ts"] - out["E_sphere"]
            E = (np.array(cl["E_images"]) - out["E_sphere"]) / bar
            low = (out["E_dimple"] - out["E_sphere"]) / bar
            col = shades[key][j]
            note = "" if low > -3 else f"; dimple at {low:.0f} (off scale)"
            ax.plot(L, E, "o-", color=col, ms=2.5, lw=1.3,
                    label=f"E_B~ = {key}, v = {out['v']:.4f}: barrier {bar:.2e}{note}")
            ax.plot([L[cl["k"]]], [E[cl["k"]]], "*", color=col, mec=INK, ms=9)
            drawn += 1
    ax.axhline(1.0, color=MUTED, lw=0.6, ls="--")
    ax.set_ylim(-3.0, 1.6)
    ax.set_xlabel("arc length along the path (sphere 0, one dimple 1)")
    ax.set_ylabel("(F - F_sphere) / barrier")
    if drawn:
        ax.set_title("approximate minimum energy paths at fixed volume (P-metric; stored results\n"
                     "of studies/string_path.py); star: climbing image = transition state", fontsize=8)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right", handlelength=1.5)
    else:
        ax.set_title("minimum energy paths: none stored for this run", fontsize=8)
        ax.text(0.05, 0.5, "run studies/string_path.py\nfor this stiffness and N", transform=ax.transAxes, fontsize=8)
    ax.grid(True, color=GRID, lw=0.5)
    ax = axs[1]
    for j, key in enumerate(_keys(r)):
        c = r["cases"][key]
        col = CASE_COLORS[j % len(CASE_COLORS)]
        rows = [x for x in c["barrier_volume"] if "forward" in x]
        v = np.array([x["v"] for x in rows])
        ax.semilogy(v, [x["forward"] for x in rows], "o-", color=col, ms=3, lw=1.4, label=f"{key}: sphere -> dimple")
        ax.semilogy(v, [x["backward"] for x in rows], "s--", color=col, ms=3, lw=1.0, label=f"{key}: dimple -> sphere")
        ax.axvline(c["V_c"], color=col, lw=0.6, ls=":")
        if key in MODES:
            ax.axvline(MODES[key]["v"], color=col, lw=0.8, ls="-.")
        if "panel_volume" in c and c["panel_volume"].get("forward") is not None:
            pv = c["panel_volume"]
            ax.plot([pv["v"]], [pv["forward"]], "D", color=col, mec=INK, ms=6, label=f"{key}: --volume {pv['v']}")
    ax.set_xlabel("volume V / V0")
    ax.set_ylabel("barrier at fixed volume (E H0 R0^2)")
    ax.set_title("barriers in both directions\n(dotted: V_c; dash-dot: first loss of stability of the continuum sphere)",
                 fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center")
    ax.grid(True, color=GRID, lw=0.5)
    ax = axs[2]
    for j, key in enumerate(_keys(r)):
        col = CASE_COLORS[j % len(CASE_COLORS)]
        rows = [x for x in r["cases"][key]["barrier_pressure"]["rows"] if x.get("barrier") is not None]
        ax.semilogy([x["f"] for x in rows], [x["barrier"] for x in rows], "o-", color=col, ms=3, lw=1.4,
                    label=f"E_B~ = {key}, N = {r['N']}")
    ax.set_xlabel("pressure p / p_cb")
    ax.set_ylabel("barrier G(TS) - G(sphere)  (E H0 R0^2)")
    ax.set_title("barrier at fixed pressure, seen from the sphere\n(shapes without contact)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(True, color=GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(folder / "landscape.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- paper
def fig_compare(r, st, plt, folder):
    import paper
    from reconfig.models.axisym_shell import AxisymShell
    R = paper.readings()["panels"]
    panels = [("fig4_inset", "0.001", "FV"), ("fig5_main", "0.001", "pV"), ("fig7_insetB", "0.01", "FV"),
              ("fig8_inset", "0.01", "pV")]
    fig, axs = plt.subplots(1, 5, figsize=(15.0, 3.5))
    for ax, (key, ck, kind) in zip(axs, panels):
        pan = R[key]
        EB = float(ck)
        s = AxisymShell(r["N"], EB)
        pc = 4 * np.sqrt(EB)
        for cv in pan["curves"]:
            colr = {"blue": C1, "red": C2, "green": C3, "orange": "#e59866"}[cv["family"]]
            ax.plot(cv["x"], cv["y"], "-" if not cv["dashed"] else "--", color=colr, lw=3.0, alpha=0.25)
        lam = np.linspace(0.6, 1.0, 400)
        if kind == "FV":
            ax.plot(lam ** 3, 8 * np.pi * (lam - 1) ** 2, "-", color=C1, lw=0.9)
        else:
            ax.plot(lam ** 3, 4 * (lam - 1) / lam ** 2 / pc, "-", color=C1, lw=0.9)
        for name, colr in (("b2", C2), ("b3", C3)):
            x = st[f"{ck}_{name}_V"] / s.V0
            y = st[f"{ck}_{name}_E"] if kind == "FV" else st[f"{ck}_{name}_p"] / pc
            ax.plot(x, y, "-", color=colr, lw=0.9)
        x0, y0, x1, y1 = pan["frame_pt"]
        cx, cy = pan["calib_x"], pan["calib_y"]
        fx = lambda u: cx[1] + (u - cx[0]) * (cx[3] - cx[1]) / (cx[2] - cx[0])  # noqa: E731
        fy = lambda u: cy[1] + (u - cy[0]) * (cy[3] - cy[1]) / (cy[2] - cy[0])  # noqa: E731
        ax.set_xlim(fx(x0), fx(x1))
        ax.set_ylim(sorted([fy(y0), fy(y1)]))
        ax.set_xlabel("V / V0")
        ax.set_ylabel("F / (E H0 R0^2)" if kind == "FV" else "p / |p_cb|")
        ax.set_title(f"{key.replace('_', ' ')} (E_B~ = {ck})", fontsize=8)
        ax.grid(True, color=GRID, lw=0.5)
    axs[0].plot([], [], "-", color=MUTED, lw=3, alpha=0.4, label="paper (vector graphics)")
    axs[0].plot([], [], "-", color=INK, lw=0.9, label=f"this model, N = {r['N']}")
    axs[0].legend(fontsize=7, frameon=False, loc="upper right")
    ax = axs[4]
    f = HERE / "results" / "edge_curvature.json"
    if f.exists():
        d = json.loads(f.read_text())["800"]["volumes"]["0.8"]
        E = np.array([x["EB"] for x in d["rows"]])
        y = np.array([x["inv_kappa"] for x in d["rows"]])
        dots = paper.readings().get("fig11", {})
        if dots:
            ax.loglog(dots["EB"], dots["inv_kappa"], ".", color=C1, ms=3, alpha=0.4, label="paper, Fig. 11 dots")
        ax.loglog(E, y, "-", color=INK, lw=1.0, label="this model, N = 800")
        ax.loglog(E, 0.946 * E ** 0.2356, ":", color=MUTED, lw=1.0, label="paper's fit 0.946 E_B~^0.2356")
        ax.set_xlabel("E_B~")
        ax.set_ylabel("1/kappa_edge / R0")
        ax.set_title("rim radius of curvature, v = 0.8", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(True, color=GRID, lw=0.5, which="both")
    fig.tight_layout()
    fig.savefig(folder / "compare_paper.png", dpi=120)
    plt.close(fig)


def main(r=None, st=None, tag=None):
    """Draw the figures. Without arguments: the stored paper results, into the example folder. With a summary r and
    state arrays st from run.py: into the example folder only for the paper's case at N = 200, otherwise into
    results/figures_<tag>/."""
    plt = _plt()
    if r is None:
        r, st = load()
    paper_case = (tag in (None, "paper_N200") and bool(r.get("paper")) and r.get("N") == 200
                  and tuple(r["cases"].keys()) == PAPER and not any("panel_volume" in c for c in r["cases"].values()))
    folder = HERE if paper_case else HERE / "results" / f"figures_{tag or 'run'}"
    folder.mkdir(parents=True, exist_ok=True)
    fig_setup(r, plt, folder)
    fig_snapshots(r, st, plt, folder)
    fig_branches(r, st, plt, folder)
    fig_landscape(r, st, plt, folder)
    if r.get("paper") and tuple(r["cases"].keys()) == PAPER:
        fig_compare(r, st, plt, folder)
    return folder


if __name__ == "__main__":
    print(main())
