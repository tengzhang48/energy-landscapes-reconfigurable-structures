"""Figures of the probing-spherical-shell example, from the stored results (run.py --plot).

fig4_comparison.png  our eleven force curves beside the paper's FEM pixels (Fig. 4)
fig7_comparison.png  our p = 0 curve, the Reissner and Pogorelov lines, the paper's FEM pixels
fig5b_comparison.png our F_max(p) beside the paper's theta = 0 line (Fig. 5b) and the extrapolations
landscape.png        the barrier and F_max against pressure, with the fold fit and the TS snapshots
setup.png            the problem as modelled (from the model's own geometry)
snapshots.png        computed shapes: prebuckled, at F_max, at the transition state, buckled
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reconfig.models.axisym_shell_clamped import ClampedDomeShell, defect_depth  # noqa: E402
import dome  # noqa: E402
import probing  # noqa: E402
from run import buckling_pressure  # noqa: E402
import landscape as landscape_mod  # noqa: E402

RESULTS = HERE / "results"
RH = 78.0


def _paper():
    z = np.load(RESULTS / "paper_pixels.npz")
    return {k: z[k] for k in z.files}


def fig4():
    z = np.load(RESULTS / "probe_curves.npz")
    pap = _paper()
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(pap["fig4_xi"], pap["fig4_F"], s=0.6, c="gray", alpha=0.25, label="paper FEM (dash-dot, read from Fig. 4)")
    cmap = plt.get_cmap("viridis")
    for i, pb in enumerate(probing.P_BAR):
        ax.plot(z[f"xi_{pb}"], z[f"F_{pb}"], color=cmap(i / (len(probing.P_BAR) - 1)), lw=1.2,
                label=f"ours, p = {pb}" if pb in (0.0, 0.19, 0.38) else None)
    ax.set_xlabel(r"$\bar{\xi}=\sqrt{1-\nu^2}\,\xi/h$")
    ax.set_ylabel(r"$\bar{F}=FR/(2\pi D)$")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig4_comparison.png", dpi=150)
    plt.close(fig)


def fig7():
    pap = _paper()
    s = probing.make_shell(200, imperfect=False)
    h = 3 * np.sqrt(s.EB)
    Rh = 25.4 / 0.327
    cc = dome.probe_curve(s, np.zeros(s.n_free), 0.0, 4.6 * h / np.sqrt(1 - dome.NU ** 2), n=200, dxi0=0.15 * h)
    xi_h = cc["xi"] / h
    F_Eh2 = cc["F"] / h
    x = np.linspace(0.05, 5, 200)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(pap["fig7_xi"], pap["fig7_F"], s=0.6, c="gray", alpha=0.3, label="paper FEM (read from Fig. 7)")
    ax.loglog(x, 4 / np.sqrt(3 * 0.75) / Rh * x, "b--", lw=1, label="Reissner, Eq. 7")
    ax.loglog(x[x > 0.7], 3 * np.pi * 0.19 / Rh * np.sqrt(x[x > 0.7]), "m-.", lw=1, label="Pogorelov, Eq. 8")
    ax.loglog(xi_h, F_Eh2, "k-", lw=1.6, label="ours, perfect shell, p = 0")
    ax.set_xlabel(r"$\xi/h$")
    ax.set_ylabel(r"$F/(Eh^2)$")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig7_comparison.png", dpi=150)
    plt.close(fig)


def fig5b():
    z = np.load(RESULTS / "probe_curves.npz")
    rows = probing.F_max_curve({k: z[k] for k in z.files if not k.startswith("q_")})
    pap = _paper()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax.scatter(pap["fig5b_p"], pap["fig5b_F"], s=3, c="darkblue",
               label=r"paper FEM, $\theta=0$ (read from Fig. 5b)")
    ax.plot(rows[2:, 0], rows[2:, 1], "o-", c="crimson", ms=3, label=r"ours, $\theta=0$")
    m = (rows[:, 0] >= 0.08) & (rows[:, 0] < 0.36)
    c3 = np.polyfit(rows[m, 0], rows[m, 1], 3)
    xx = np.linspace(0.05, 0.5, 100)
    ax.plot(xx, np.polyval(c3, xx), "crimson", ls=":", lw=1,
            label=f"cubic extrapolation: $\\kappa$ = {np.roots(c3).real[0]:.3f}")
    ax.axvline(0.4168, c="k", ls="--", lw=0.8)
    ax.text(0.421, 3.2, "our $p_{max}$ = 0.417", fontsize=8, rotation=90)
    ax.axvline(0.42352, c="gray", ls="--", lw=0.8)
    ax.text(0.436, 3.2, "Fig. 5b guide 0.424", fontsize=8, rotation=90, color="gray")
    ax.set_xlabel(r"$\bar{p}=p/p_c$")
    ax.set_ylabel(r"$\bar{F}_{max}$")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 8.2)
    ax.legend(frameon=False, fontsize=8)
    # second panel: the collapse test; both ratios from the digitised cloud (one source)
    pm_ours, pm_paper = 0.4168, 0.43
    fd = HERE / "results" / "pmax_N400.txt"
    if fd.exists():
        pm_ours = float([l.split("=")[1] for l in fd.read_text().splitlines() if l.startswith("p_max=")][0])
    pb5, F5 = pap["fig5b_p"], pap["fig5b_F"]
    ax2.scatter(pm_paper - pb5, F5, s=4, c="darkblue", label="paper FEM (read)")
    ax2.plot(pm_ours - rows[2:, 0], rows[2:, 1], "o-", ms=3, c="crimson", label="ours")
    ax2.scatter(0.42352 - pb5, F5, s=2, color="0.6", label="paper, dashed-guide origin")
    columns = np.unique(pb5)
    medians = np.array([np.median(F5[pb5 == x]) for x in columns])

    def local_force(query):
        dx = columns - query
        use = abs(dx) < 0.017
        x = dx[use]
        y = medians[use]
        design = np.column_stack((np.ones_like(x), x, x*x))
        spatial = (1 - (abs(x)/0.017)**3)**3
        weights = spatial
        for _ in range(5):
            root = np.sqrt(weights)
            c = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
            residual = abs(y - design @ c)
            u = np.minimum(1, residual / (6 * (np.median(residual) + 1e-6)))
            weights = spatial * (1 - u*u)**2
        return c[0]

    ratios = []
    for pbq in (0.15, 0.2, 0.25, 0.3, 0.35):
        model_force = np.interp(pbq, rows[:, 0], rows[:, 1])
        gap = pm_ours - pbq
        ratios.append((pbq, local_force(pbq)/model_force, local_force(pm_paper-gap)/model_force,
                       local_force(0.42352-gap)/model_force))
    ax2.set_xlabel(r"$p_{max}-\bar{p}$ (each model's own $p_{max}$)")
    ax2.set_ylabel(r"$\bar{F}_{max}$")
    ax2.set_xlim(0.0, 0.38)
    ax2.set_ylim(0, 8.2)
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig5b_comparison.png", dpi=150)
    plt.close(fig)
    with open(HERE / "results" / "fig5b_collapse.txt", "w") as f:
        f.write("# p_bar, paper/model at equal pressure, equal gap from printed FEM 0.43, "
                "equal gap from raster guide 0.42352; centered robust local quadratic, halfwidth 0.017\n")
        for row in ratios:
            f.write(" ".join(f"{v:.4f}" for v in row) + "\n")
    print("collapse (p_bar, F_paper/F_ours at equal p_bar, at equal distance):")
    for row in ratios:
        print("   ", tuple(round(v, 3) for v in row))
    return ratios


def landscape_fig():
    rows = np.load(RESULTS / "landscape.npy")
    m = np.isfinite(rows[:, 5])
    pb, bar = rows[m, 0], rows[m, 5]
    pm = buckling_pressure(probing.make_shell(200))        # the mesh of the stored landscape
    tail = pb > pm - 0.05
    b, lA = np.polyfit(np.log(pm - pb[tail]), np.log(bar[tail]), 1)   # log-log fit, A and exponent
    A = np.exp(lA)
    fit = A * (pm - pb[tail]) ** b
    assert np.max(np.abs(fit / bar[tail] - 1.0)) < 0.05, "the drawn fit must match the tail points"
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.5, 3.6))
    a1.plot(pb, bar, "o-", ms=3, label=r"barrier $\Delta G$")
    xx = np.linspace(pb[tail].min(), pm, 60)               # the fit drawn over its range only
    a1.plot(xx, A * (pm - xx) ** b, ":",
            label=rf"fit ${A:.2e}\,(p_{{\max}}-\bar{{p}})^{{{b:.2f}}}$")
    a1.set_xlabel(r"$\bar{p}$")
    a1.set_ylabel(r"$\Delta G/(EhR^2)$")
    a1.legend(frameon=False, fontsize=8)
    a2.plot(rows[m, 0], rows[m, 6] / rows[m, 5], "o-", ms=3, c="0.6",
            label=r"stored curves (0.3 $h$ sampling)")
    if (RESULTS / "work_barrier_fine.npy").exists():
        fine = np.load(RESULTS / "work_barrier_fine.npy")
        lo_f = fine[:, 0] < 0.36
        a2.plot(fine[lo_f, 0], fine[lo_f, 1], "o", ms=6, c="crimson",
                label=r"recomputed: 0.15 $h$ ($\bar{p}\leq$ 0.34)")
        a2.plot(fine[~lo_f, 0], fine[~lo_f, 1], "o", ms=6, c="darkred",
                label=r"recomputed: 0.05 $h$ ($\bar{p}\geq$ 0.38)")
    a3.loglog(pm - pb, bar, "o-", ms=3, c="0.3")
    xx3 = np.geomspace(pm - pb[tail].min(), pm - pb[tail].max(), 40)
    a3.loglog(xx3, A * xx3 ** b, ":", c="crimson",
              label=rf"${A:.2e}\,x^{{{b:.2f}}}$")
    a3.set_xlabel(r"$p_{max}-\bar{p}$")
    a3.set_ylabel(r"$\Delta G$")
    a3.legend(frameon=False, fontsize=8)
    a3.set_title("the fit on its range", fontsize=9)
    a2.set_xlabel(r"$\bar{p}$")
    a2.set_ylabel(r"probe work / barrier")
    a2.set_ylim(0.58, 1.05)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "landscape.png", dpi=150)
    plt.close(fig)


def setup_fig():
    s = probing.make_shell(200)
    r, z = s.shape(np.zeros(s.n_free))
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(r, z, "-", c="0.3", lw=1.2)
    ax.plot(-r[::-1], z[::-1], "-", c="0.3", lw=1.2)
    ax.axhline(0, color="0.45", ls="--", lw=0.8)
    ax.plot(r[::10], z[::10], ".", ms=3, color="#367883")
    for x in (-1.02, 1.02):
        ax.plot([x], [0], "ks", ms=7)
    texts = [ax.text(-0.95, -0.10, "Clamp plane · no plate contact in model", fontsize=8)]
    texts.append(ax.annotate("clamped edge", (1.08, 0.0), fontsize=8, va="center"))
    # net external pressure: arrows point INWARD onto the outer surface, on both halves
    for beta in (25, 55, 80):                       # beta < 90 deg only: there is no shell
        for sgn in (1.0, -1.0):                      # below the equator plane
            rb, zb = sgn * np.sin(np.deg2rad(beta)), np.cos(np.deg2rad(beta))
            ax.annotate("", xy=(rb * 0.985, zb * 0.985), xytext=(rb * 1.14, zb * 1.14),
                        arrowprops=dict(arrowstyle="-|>", lw=1.0, color="crimson"))
    texts.append(ax.text(-1.22, 0.86, "live pressure $p$\n(net external, inward)", fontsize=8,
                         color="crimson", va="center"))
    texts.append(ax.annotate("", xy=(0, 1.245), xytext=(0, 1.4), arrowprops=dict(arrowstyle="-|>", lw=1.4)))
    texts.append(ax.text(0.06, 1.34, "probe: pole displacement $z_0$ imposed\n$F=-\\partial G/\\partial z_0$",
                         fontsize=8, va="center"))
    texts.append(ax.text(1.15, 0.55, "$R$ = 25.4 mm\n$h$ = 327 $\\mu$m ($R/h$ = 78)\n"
                        "$E$ = 1.26 MPa, $\\nu$ = 0.5\n$G = E + pV$", fontsize=7.5, va="center"))
    ins = ax.inset_axes([0.26, 0.27, 0.34, 0.22])   # inside the dome, below the probe label
    b = np.linspace(0, np.deg2rad(20), 200)
    wI_h = -defect_depth(b, 0.4 / 78.0, np.deg2rad(11.7)) * 78.0   # w_I/h, negative inward
    ins.plot(np.degrees(b), wI_h, c="0.3", lw=1.2)
    ins.axvline(11.7, c="crimson", lw=0.6, ls=":")
    ins.set_xlabel("$\\beta$ (deg)", fontsize=6)
    ins.set_ylabel("$w_I/h$", fontsize=6)
    ins.tick_params(labelsize=6)
    ins.set_title("defect profile, Eq. 2", fontsize=6)
    assert abs(wI_h[0] + 0.4) < 1e-12 and abs(wI_h[-1]) < 1e-12
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-1.3, 1.75)
    ax.set_ylim(-0.2, 1.55)
    fig.tight_layout()
    # no text box may overlap another or the inset (renderer extents)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    boxes = [tx.get_window_extent(ren) for tx in texts] + [ins.get_window_extent(ren)]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not boxes[i].overlaps(boxes[j]), f"setup.png: boxes {i} and {j} overlap"
    inv = ax.transData.inverted()
    (ix0, iy0), (ix1, iy1) = inv.transform(ins.get_window_extent(ren).get_points())
    for rr, zz in zip(list(r) + list(-r[::-1]), list(z) + list(z[::-1])):
        assert not (ix0 <= rr <= ix1 and iy0 <= zz <= iy1), "the inset covers the shell polyline"
    assert not (ix0 <= 1.02 <= ix1 and iy0 <= 0.0 <= iy1), "the inset covers the clamp"
    for beta in (25, 55, 80):
        assert np.cos(np.deg2rad(beta)) * 0.985 > 0, "an arrow head lies below the equator plane"
    fig.savefig(HERE / "setup.png", dpi=150)
    plt.close(fig)


def snapshots_fig():
    """Plot relaxed and constrained meridians on identical physical axes."""
    s = probing.make_shell(200)
    pc = dome.p_classic(s.EB)
    p = 0.23 * pc
    q_pre = dome.equilibrate(s, p, steps=40)
    G_pre = float(s.energy(q_pre)) + p * float(s.volume(q_pre))
    ts, cc = landscape_mod.probe_route_ts(s, q_pre, p)
    idx_ts, w_ts = dome.stability(s, ts["q"], p)
    G_ts = float(s.energy(ts["q"])) + p * float(s.volume(ts["q"]))
    q_past, _, _ = dome.newton_probed(s, ts["q"], p, s.pole_z(ts["q"]) - 0.02, gtol=dome.gtol_of(s, p))
    res_b = dome.stationary(s, q_past, p, mode="min", gtol=dome.gtol_of(s, p) * 30, trust=0.01,
                            max_iter=800)
    G_b = float(s.energy(res_b["q"])) + p * float(s.volume(res_b["q"]))
    V_b = float(s.volume(res_b["q"])) / s.V0          # in units of V0 (2 pi/3 R^3)

    def wn(q):
        r, z = s.shape(q)
        n0 = np.column_stack([np.sin(s.beta), np.cos(s.beta)])
        return (r * n0[:, 0] + z * n0[:, 1]) - 1.0

    jmax = int(np.argmax(cc["F"]))
    states = [("Prebuckled minimum", q_pre), ("Maximum probe force", cc["q"][jmax]),
              ("Zero-force saddle", ts["q"]), ("Plate-free inverted minimum", res_b["q"])]
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 3.5), sharex=True, sharey=True)
    for ax, (label, q) in zip(axes, states):
        r, z = s.shape(q)
        ax.plot(np.r_[-r[::-1], r], np.r_[z[::-1], z], color="#1c6685", lw=2)
        ax.axhline(0, color="0.45", ls="--", lw=0.9)
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), xlabel="r/R", title=label)
        ax.set_aspect("equal")
        ax.title.set_fontsize(10)
    axes[0].set_ylabel("z/R")
    fig.suptitle(r"Shell meridians at $\bar p=0.23$ · dashed line marks the experimental base plane")
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.24, top=0.78, wspace=0.14)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    st = fig._suptitle.get_window_extent(ren)
    for ax in fig.axes:
        assert not st.overlaps(ax.title.get_window_extent(ren)), "suptitle hits a panel title"
        lb = ax.xaxis.label.get_window_extent(ren)
        assert lb.y0 >= 2, "an xlabel is cut off at the bottom"
    fig.savefig(HERE / "snapshots.png", dpi=150)
    plt.close(fig)
    assert idx_ts == 1 and res_b["index"] == 0
    assert G_b < G_pre - 1e-5 and V_b < 0, "the inverted state has negative volume"
    assert ts["xi"] > cc["xi"][jmax]
    return dict(idx_ts=idx_ts, G_ts=G_ts, G_pre=G_pre, G_b=G_b, V_b=V_b,
                xi_ts_h=ts["xi"] / (3 * np.sqrt(s.EB)), xi_max_h=cc["xi"][jmax] / (3 * np.sqrt(s.EB)),
                wn_inverted_pole=float(wn(res_b["q"])[0]), idx_b=res_b["index"])


def fig8_comparison():
    """r_z against sqrt(Rh): Eq. 9, the paper's FEM points coloured by the xi/h read from their
    colour through the figure's colour bars, and ours at fixed xi/h (labelled)."""
    pap = _paper()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
    xx = np.linspace(0, 3.3, 50)
    from reconfig.models.axisym_shell_clamped import ClampedDomeShell
    ours = {0.5: ([], []), 1.0: ([], []), 2.0: ([], []), 3.0: ([], [])}
    distances = {}
    for Rh in [64.0, 78.0, 88.0, 100.0, 121.0]:
        EB = 1.0 / (Rh ** 2 * 9)
        s = ClampedDomeShell(400, EB)
        h = 3 * np.sqrt(EB)
        for xh in [0.5, 1.0, 2.0, 3.0]:
            qn, F, _ = dome.newton_probed(s, np.zeros(s.n_free), 0.0, float(s.z0[0]) - xh * h,
                                          gtol=dome.gtol_of(s, 0.1))
            if qn is None:
                continue
            r, z = s.shape(qn)
            w = np.hypot(r, z) - 1.0
            kk = np.nonzero((w[1:-1] < 0) & (w[2:] >= 0))[0]
            k = int(kk[0] + 2) if len(kk) else len(w) - 1
            if not len(kk):
                raise ValueError("Missing interior zero of the radial displacement")
            if Rh == 78:
                distances[xh] = [25.4*np.interp(0., w[k-1:k+1], qrad[k-1:k+1])
                                 for qrad in (s.r0, r, s.s0)]
            rz = np.interp(0.0, [w[k - 1], w[k]], [s.s0[k - 1], s.s0[k]])
            ours[xh][0].append(25.4 / np.sqrt(Rh))
            ours[xh][1].append(rz * 25.4)
    table = []
    for ax, (key, title, sel) in zip(axes, [("a", "linear regime", [0.5]), ("b", "nonlinear regime", [1.0, 2.0, 3.0])]):
        ax.plot(xx, 2.252 * xx, "m-", lw=1, label="Reissner, Eq. 9")
        sc = ax.scatter(pap[f"fig8{key}_map_x"], pap[f"fig8{key}_map_y"], s=2, c=pap[f"fig8{key}_map_xih"],
                        cmap="jet", vmin=0, vmax=7, alpha=0.6, label="paper FEM (read, colour = xi/h)")
        for mk, xh in zip(("o", "s", "^", "D"), sel):
            ax.plot(ours[xh][0], ours[xh][1], marker=mk, color="0.25", ls="-", ms=4, lw=1.2,
                    label=f"ours, xi/h = {xh:g}")
            # the paper's points at R/h = 78 (sqrt(Rh) = 2.876 mm) and the same xi/h
            m = (np.abs(pap[f"fig8{key}_map_x"] - 2.876) < 0.12) & (np.abs(pap[f"fig8{key}_map_xih"] - xh) < (0.25 if key == "a" else 0.45))
            if m.sum() > 5:
                rzp = float(np.median(pap[f"fig8{key}_map_y"][m]))
                o = np.argsort(ours[xh][0])
                rzo = float(np.interp(2.876, np.array(ours[xh][0])[o], np.array(ours[xh][1])[o]))
                low, high = np.percentile(pap[f"fig8{key}_map_y"][m], [10, 90])
                table.append((xh, rzp, low, high, *distances[xh], rzo/rzp))
        ax.set_xlabel(r"$\sqrt{Rh}$ (mm)")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 3.4)
        ax.set_ylim(-1, 9)
        if key == "b":
            ax.legend(frameon=False, fontsize=7, loc="upper left")
    axes[0].set_ylabel(r"$r_z$ (mm)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.colorbar(sc, ax=axes[1], label=r"$\xi/h$ (paper's colour bar)")
    fig.tight_layout()
    fig.savefig(HERE / "fig8_comparison.png", dpi=150)
    plt.close(fig)
    print("R/h=78 comparison (xi/h, paper r_z mm, ours r_z mm, ratio):")
    for row in sorted(table):
        print("   ", row)
    with open(HERE / "results" / "fig8_rh78.txt", "w") as f:
        f.write("# xi/h, paper r_z (mm, colour-mapped read at sqrt(Rh)=2.876+-0.12), "
                "paper p10, paper p90, model horizontal reference r0, horizontal deformed r, reference arc s0 (mm), s0/paper\n")
        for row in sorted(table):
            f.write(" ".join(f"{v:.3f}" for v in row) + "\n")
    return table


def make_all():
    fig4()
    fig7()
    fig5b()
    landscape_fig()
    setup_fig()
    info = snapshots_fig()
    print("snapshots self-test:", info)
    fig8_comparison()
    print("figures written to", HERE)


if __name__ == "__main__":
    make_all()
