"""The energy landscape behind the published numbers (the authors' mesh).

    python examples/buckled_beam/landscape.py            # all four parts
    python examples/buckled_beam/landscape.py --parts a d

a. The stationary points at 1 % compression (S1, S2, the two mirror transition
   states T and T', the symmetric point Sigma, the nearly straight beam) with
   their indices, and the paths between the stable shapes through each saddle
   (sliding downhill from it along each unstable direction).
b. The barrier against the compressive strain: the stationary points followed
   from 1 % down to just above buckling and up to 5 % (Newton continuation).
c. The barriers and the stable shapes against the rotation of the right end at
   1 %: followed until one stable shape disappears; the rotation where it does
   is located by bisection.
d. The centre indentation of the paper: the transverse position of node 56 (the
   mid-plane node at x = +0.505 mm, the paper's y_c) prescribed, its axial
   position free, from S2 to past S1; energy and force against y_c, beside the
   minimum-energy path. Where the force returns to zero the indented state is
   compared with the transition states.

Numbers go to results/landscape_<part>.json, figures to landscape_<part>.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import beam as bm  # noqa: E402
import run as R  # noqa: E402
import jax.numpy as jnp  # noqa: E402

# categorical slots (validated palette, fixed order) and inks
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, MUTED = "#0b0b0b", "#52514e"


def log(m):
    print(m, flush=True)


def save(name, data):
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"landscape_{name}.json").write_text(json.dumps(data, indent=1, default=float))


def style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


_REFS = {}


def flat_states(c):
    if "flat" in _REFS:
        return dict(_REFS["flat"])
    refs = None
    path = HERE / "runs" / "states_authors.npz"
    if path.exists():
        d = np.load(path)
        refs = {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith("flat__")}
    if not refs or "Sigma" not in refs:
        states = {}
        R.run_case("flat", out_states=states)
        refs = {k.split("/", 1)[1]: v for k, v in states.items() if k.startswith("flat/")}
    _REFS["flat"] = dict(refs)
    return refs


def profile(c, x):
    """Mid-plane (y = 0 row) of the deformed beam: x and y of its nodes, left to right."""
    X = c.X(x)
    mid = np.where(np.abs(c.beam.mesh.X0[:, 1]) < 1e-9)[0]
    mid = mid[np.argsort(c.beam.mesh.X0[mid, 0])]
    return X[mid, 0], X[mid, 1]


def mep_band(c, x_saddle, n_images=17):
    """The minimum-energy path through an index-1 saddle, as the paper computes it: slide downhill from
    the saddle both ways, resample the joined path into a band, relax it with the climbing-image
    elastic band. Returns (images, energies, NebResult)."""
    import reconfig.jax as rj
    from reconfig.path import resample
    _, _, V = c.index(x_saddle, k=1)
    d = c.descend(x_saddle, V[:, 0])
    chain = np.vstack([d[+1]["end"][None], d[+1]["points"][::-1], np.asarray(x_saddle)[None],
                       d[-1]["points"], d[-1]["end"][None]])
    band = resample(chain, n_images)
    r = rj.neb(c.E, jnp.asarray(band), k=1e-5, ftol=1e-7, max_iter=200_000)
    return r.images, r.energies, r


# ---------------------------------------------------------------------------
def part_a():
    c = bm.Case(**R.CASES["flat"])
    refs = flat_states(c)
    # the nearly straight compressed beam: Newton from the uniformly compressed beam
    xz, _, _ = c.newton_damped(c.x_straight)
    refs["Z"] = xz
    names = dict(S1="S1", S2="S2", T="T", T_mirror="T'", Sigma="Sigma", Z="straight")
    pts, paths = {}, {}
    minima = [c.state("S1", refs["S1"]), c.state("S2", refs["S2"])]
    for key, label in names.items():
        st = c.state(label, refs[key], k=5)
        pts[label] = st.summary()
        log(f"  {label:8s}: E = {st.energy:.10f} mJ, y_c = {st.y_c:+.4f} mm, index {st.index}, "
            f"lowest eigenvalues {np.round(st.eigs[:4], 9)}")
        if st.index == 0:
            continue
        _, w, V = c.index(refs[key], k=st.index)
        for m in range(st.index):
            d = c.descend(refs[key], V[:, m], max_step=0.01, chunk=20, max_chunks=20000)
            for sgn in (+1, -1):
                end = d[sgn]["end"]
                dist = [np.linalg.norm(end - s.x) for s in minima]
                j = int(np.argmin(dist))
                reached = minima[j].name if dist[j] < 1e-3 * bm.L else c.state("?", end).summary()
                pts_, en_ = d[sgn]["points"], d[sgn]["energies"]
                keep = np.unique(np.concatenate([np.linspace(0, len(pts_) - 1, min(len(pts_), 400)).astype(int),
                                                 [len(pts_) - 1]]))          # at most about 400 points per path
                ys = [c.y_c(pts_[j]) for j in keep]
                paths[f"{label} mode {m + 1} {'+' if sgn > 0 else '-'}"] = dict(
                    y_c=[st.y_c] + ys, energy=[st.energy] + [float(en_[j]) for j in keep],
                    reached=reached, eigenvalue=float(w[m]))
                log(f"    slide from {label} along mode {m + 1} ({'+' if sgn > 0 else '-'}, eigenvalue {w[m]:.3e}): "
                    f"reaches {reached if isinstance(reached, str) else 'E = %.8f, index %d' % (reached['energy'], reached['index'])}")
    bands = {}
    for key, label in (("T", "T"), ("T_mirror", "T'")):
        imgs, en, r = mep_band(c, refs[key])
        bands[label] = dict(y_c=[c.y_c(x) for x in imgs], energy=[float(e) for e in en], converged=r.converged,
                            iterations=r.iterations, climbing=r.climbing, max_force=r.max_force,
                            top_energy=float(np.max(en)), top_distance_to_saddle=float(np.linalg.norm(
                                imgs[int(np.argmax(en))] - refs[key])))
        log(f"  band through {label}: {r.message}, {r.iterations} iterations; top image E = {np.max(en):.10f} mJ, "
            f"{bands[label]['top_distance_to_saddle']:.2e} mm from the Newton-refined saddle")
    save("a", dict(points=pts, paths=paths, bands=bands))
    plot_a(c, refs, pts, paths, bands)


def plot_a(c, refs, pts, paths, bands=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    sty = {"T": (C1, "-"), "T'": (C2, "--"), "Sigma": (C3, ":")}
    for name, p in paths.items():
        src = name.split(" mode")[0]
        if src != "Sigma":                     # T and T': the relaxed band below
            continue
        col, ls = sty[src]
        ax[0].plot(p["y_c"], p["energy"], ls, color=col, lw=1.4,
                   label="downhill from Sigma (symmetric mode)" if name == "Sigma mode 2 +" else None)
    for label, b in (bands or {}).items():
        col, ls = sty[label]
        ax[0].plot(b["y_c"], b["energy"], ls, color=col, lw=1.8, marker="o", ms=3,
                   label=f"minimum-energy path through {label} (band, 17 images)")
    for label, p in pts.items():
        ax[0].plot(p["y_c"], p["energy"], "o", color=INK, ms=6)
        off = (-38, 6) if label == "T'" else (5, 5)
        ax[0].annotate(f"{label} ({p['index']})", (p["y_c"], p["energy"]), xytext=off,
                       textcoords="offset points", color=MUTED, fontsize=8)
    ax[0].set(xlabel=r"$y_c$ (mm), transverse position of the beam centre", ylabel="energy (mJ)",
              title="a  stationary points (index) and the paths through them")
    ax[0].legend(frameon=False, fontsize=8, loc="lower center")
    cols = [MUTED, MUTED, C1, C2, C3, C4]
    lss = ["-", "-", "-", "--", ":", "-."]
    for (key, label), col, ls in zip([("S1", "S1"), ("S2", "S2"), ("T", "T"), ("T_mirror", "T'"),
                                      ("Sigma", "Sigma"), ("Z", "straight")], cols, lss):
        xs, ys = profile(c, refs[key])
        ax[1].plot(xs, ys, ls, color=col, lw=1.6, label=f"{label}, E = {pts[label]['energy']:.5f} mJ")
    ax[1].set(xlabel="x (mm)", ylabel="mid-plane y (mm)", title="b  mid-plane of each stationary point")
    ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="lower center")
    for a in ax:
        style(a)
    fig.tight_layout()
    fig.savefig(HERE / "landscape_a.png", dpi=140)


# ---------------------------------------------------------------------------
def follow_branch(c, x, strains):
    """Newton continuation of a stationary point of ``c`` (at c.strain) through ``strains``.

    At each new strain the previous configuration is stretched affinely along the beam
    to the new end positions, then damped Newton steps find the stationary point."""
    out, e_prev = [], c.strain
    for e in strains:
        v = c.with_loading(strain=e)
        X = c.with_loading(strain=e_prev).X(x)
        X[:, 0] = -bm.L / 2 + (X[:, 0] + bm.L / 2) * (1 - e) / (1 - e_prev)
        try:
            x, g, n = v.newton_damped(v.beam.x_of(X))
        except RuntimeError:
            out.append(dict(strain=e, lost=True))
            break
        st = v.state("b", x, k=3)
        out.append(dict(strain=e, energy=st.energy, index=st.index, y_c=st.y_c, eigs=st.eigs[:3]))
        e_prev = e
    return out


def part_b():
    c = bm.Case(**R.CASES["flat"])
    refs = flat_states(c)
    xz, _, _ = c.newton_damped(c.x_straight)
    refs["Z"] = xz
    up = list(np.round(np.arange(0.0105, 0.05001, 0.0005), 6))
    down = list(np.round(np.arange(0.0095, 0.00195, -0.0005), 6)) + [0.0019, 0.00185, 0.0018, 0.00175, 0.0017]
    res = {}
    for key, label in [("S1", "S"), ("T", "T"), ("T_mirror", "T'"), ("Sigma", "Sigma"), ("Z", "straight")]:
        s0 = c.state(label, refs[key], k=3)
        branch = [dict(strain=c.strain, energy=s0.energy, index=s0.index, y_c=s0.y_c, eigs=s0.eigs[:3])]
        for seq in (up, down):
            branch += follow_branch(c, refs[key], seq)
        branch = sorted([b for b in branch if not b.get("lost")], key=lambda b: b["strain"])
        res[label] = branch
        log(f"  {label}: followed over strains {branch[0]['strain']:.4f} to {branch[-1]['strain']:.4f}; indices "
            f"{sorted(set(b['index'] for b in branch))}")
    save("b", res)
    plot_b(res)


def plot_b(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = {b["strain"]: b["energy"] for b in res["S"]}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for (label, col, ls) in [("T", C1, "-"), ("T'", C2, "--"), ("Sigma", C3, ":"), ("straight", C4, "-.")]:
        br = [b for b in res[label] if b["strain"] in S]
        e = np.array([b["strain"] for b in br]) * 100
        bar = np.array([b["energy"] - S[b["strain"]] for b in br])
        idx = [b["index"] for b in br]
        ax[0].plot(e, bar, ls, color=col, lw=1.8, label=f"{label} (index {min(idx)}-{max(idx)})"
                   if min(idx) != max(idx) else f"{label} (index {idx[0]})")
        ax[1].plot(e, [b["y_c"] for b in br], ls, color=col, lw=1.8, label=label)
    ax[0].set(xlabel="compressive strain (%)", ylabel="energy above the stable shape (mJ)",
              title="a  barriers against the compression")
    ax[1].set(xlabel="compressive strain (%)", ylabel=r"$y_c$ (mm)", title="b  centre position of each stationary point")
    ax[0].axvline(1.0, color=MUTED, lw=0.6)
    ax[0].annotate("paper's case", (1.0, ax[0].get_ylim()[1] * 0.92), xytext=(4, 0), textcoords="offset points",
                   color=MUTED, fontsize=8)
    for a in ax:
        style(a)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "landscape_b.png", dpi=140)


# ---------------------------------------------------------------------------
def part_c(step=0.5, phi_max=40.0):
    import reconfig.jax as rj
    c = bm.Case(**R.CASES["flat"])
    refs = flat_states(c)
    res = {}
    phis = list(np.round(np.arange(step, phi_max + 1e-9, step), 6))
    for key, label in [("S1", "S1"), ("S2", "S2"), ("T", "T"), ("T_mirror", "T'")]:
        out, x = [], refs[key]
        s0 = c.state(label, x)
        out.append(dict(phi=0.0, energy=s0.energy, index=s0.index, y_c=s0.y_c, eig=s0.eigs[0]))
        for p in phis:
            v = c.with_loading(phi_right=p)
            try:
                x, g, n = v.newton_damped(x)
            except RuntimeError as ex:
                out.append(dict(phi=p, lost=str(ex)))
                break
            st = v.state(label, x, k=2)
            out.append(dict(phi=p, energy=st.energy, index=st.index, y_c=st.y_c, eig=st.eigs[0]))
            if label.startswith("S") and st.index != 0:
                break
        res[label] = out
        last = [o for o in out if "energy" in o][-1]
        log(f"  {label}: followed to phi = {last['phi']} deg (index {last['index']}, lowest eigenvalue {last['eig']:.3e})")
    # where S2 disappears: S2 merges with T (fold). Bisection on the existence of a stable S2:
    # relax from the last S2; it either stays near it or falls to S1.
    s2 = [o for o in res["S2"] if "energy" in o and o["index"] == 0]
    lo = s2[-1]["phi"]
    hi = lo + step
    x = refs["S2"]
    for o in s2[1:]:
        x, _, _ = c.with_loading(phi_right=o["phi"]).newton_damped(x, max_steps=200)
    x_lo = x
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        v = c.with_loading(phi_right=mid)
        # descent only (L-BFGS): near the fold Newton converges slowly; the question is only
        # whether a stable S2 is still there (the state stays) or not (it falls to S1)
        rr = rj.minimize(v.energy, jnp.asarray(x_lo), args=(v.xcj,), gtol=bm.GTOL_LBFGS, max_step=0.05,
                         max_iter=400_000)
        xr = np.asarray(rr.x)
        stays = np.linalg.norm(xr - x_lo) < 5.0 and v.y_c(xr) < 0
        if stays:
            lo, x_lo = mid, xr
        else:
            hi = mid
    v = c.with_loading(phi_right=lo)
    try:
        x_lo, _, _ = v.newton_damped(x_lo, gtol=1e-10, max_steps=200)
    except RuntimeError as ex:
        log(f"  (S2 near the fold not refined by Newton: {ex})")
    s_lo = v.state("S2", x_lo, k=2)
    # approach the fold in shrinking steps: S2 by descent (L-BFGS), T and T' by damped Newton
    # from their previous positions; the barrier out of S2 and the distance S2-T should fall
    # to zero (as (phi_c - phi)^(3/2) and ^(1/2) at a saddle-node fold)
    phic = 0.5 * (lo + hi)
    approach = []
    xs2 = refs["S2"]
    xt = refs["T"]
    xtm = refs["T_mirror"]
    grid = [p for p in np.arange(step, 8.0 + 1e-9, step)]
    for p in grid:                                           # back to 8 degrees on the coarse grid
        v = c.with_loading(phi_right=p)
        xs2, _ = v.relax(xs2)
        xt, _, _ = v.newton_damped(xt, max_steps=200)
        xtm, _, _ = v.newton_damped(xtm, max_steps=200)
    for d in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001):
        p = phic - d
        if p <= 8.0 + 1e-9:
            continue
        v = c.with_loading(phi_right=p)
        rr = rj.minimize(v.energy, jnp.asarray(xs2), args=(v.xcj,), gtol=bm.GTOL_LBFGS, max_step=0.05,
                         max_iter=400_000)
        xs2 = np.asarray(rr.x)
        rec = dict(phi=float(p), phi_c_minus_phi=float(d), E_S2=v.energy_of(xs2), S2_grad=v.grad_max(xs2))
        try:
            xt, g, n = v.newton_damped(xt, gtol=1e-10, max_steps=200)
            st = v.state("T", xt, k=2)
            rec.update(E_T=st.energy, T_index=st.index, T_eig=st.eigs[0], barrier_S2=st.energy - rec["E_S2"],
                       distance_S2_T=float(np.linalg.norm(xt - xs2)))
        except RuntimeError as ex:
            rec.update(T_lost=str(ex))
        try:
            xtm, g, n = v.newton_damped(xtm, gtol=1e-10, max_steps=200)
            stm = v.state("T'", xtm, k=2)
            rec.update(E_Tm=stm.energy, Tm_index=stm.index, Tm_eig=stm.eigs[0])
        except RuntimeError as ex:
            rec.update(Tm_lost=str(ex))
        approach.append(rec)
        log(f"  phi_c - phi = {d:g}: barrier out of S2 {rec.get('barrier_S2', float('nan')):.4e} mJ, "
            f"|S2 - T| {rec.get('distance_S2_T', float('nan')):.4f} mm, T index {rec.get('T_index')}, "
            f"T' {rec.get('E_Tm', float('nan')):.8f} (index {rec.get('Tm_index')})")
    res["fold"] = dict(phi_low=lo, phi_high=hi, S2_lowest_eigenvalue_at_phi_low=s_lo.eigs[0], approach=approach)
    res["fold"].update(fold_fit(approach))
    f = res["fold"]
    if "barrier_exponent" in f:
        log(f"  near the fold, fitted with the fold angle free: barrier ~ (phi_c - phi)^{f['barrier_exponent']:.3f} "
            f"(phi_c {f['barrier_phi_c']:.5f}), |S2 - T| ~ (phi_c - phi)^{f['distance_exponent']:.3f} "
            f"(phi_c {f['distance_phi_c']:.5f}); saddle-node: 1.5 and 0.5. Bisection: {lo:.5f}-{hi:.5f}")
    save("c", res)
    plot_c(res)


def fold_fit(approach):
    """y = A (phi_c - phi)^p for the barrier out of S2 and the distance S2-T, with phi_c, p and A all
    fitted (least squares in log y). The approach points sit at a bisection estimate minus delta; fixing
    phi_c at that estimate biases p when the estimate is off by a fraction of the smallest delta."""
    from scipy.optimize import minimize_scalar
    ok = [a for a in approach if "barrier_S2" in a and a["barrier_S2"] > 0]
    if len(ok) < 4:
        return {}
    phi = np.array([a["phi"] for a in ok])
    out = {}
    for key, name in (("barrier_S2", "barrier"), ("distance_S2_T", "distance")):
        y = np.log([a[key] for a in ok])

        def resid(pc):
            c = np.polyfit(np.log(pc - phi), y, 1)
            return float(np.sum((np.polyval(c, np.log(pc - phi)) - y) ** 2))

        r = minimize_scalar(resid, bounds=(phi.max() + 1e-7, phi.max() + 0.1), method="bounded",
                            options=dict(xatol=1e-9))
        pc = float(r.x)
        c = np.polyfit(np.log(pc - phi), y, 1)
        out[f"{name}_phi_c"] = pc
        out[f"{name}_exponent"] = float(c[0])
        out[f"{name}_fit_rms_log"] = float(np.sqrt(r.fun / len(phi)))
    return out


def plot_c(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for (label, col, ls) in [("S1", MUTED, "-"), ("S2", C5, "-"), ("T", C1, "-"), ("T'", C2, "--")]:
        o = [p for p in res[label] if "energy" in p]
        ax[0].plot([p["phi"] for p in o], [p["energy"] for p in o], ls, color=col, lw=1.8, label=label)
    E = {lab: {p["phi"]: p["energy"] for p in res[lab] if "energy" in p} for lab in ("S1", "S2", "T", "T'")}
    for (a, b, col, ls, lab) in [("T", "S2", C1, "-", "out of S2 over T"), ("T", "S1", C1, "--", "out of S1 over T"),
                                 ("T'", "S2", C2, "-.", "out of S2 over T'")]:
        ph = sorted(set(E[a]) & set(E[b]))
        ax[1].plot(ph, [E[a][p] - E[b][p] for p in ph], ls, color=col, lw=1.8, label=lab)
    f = res["fold"]
    ap = [a for a in f["approach"] if "barrier_S2" in a]
    ax[1].plot([a["phi"] for a in ap], [a["barrier_S2"] for a in ap], "o", color=C1, ms=4)
    pc = f.get("barrier_phi_c", 0.5 * (f["phi_low"] + f["phi_high"]))
    ax[1].plot([pc], [0.0], "o", color=INK, ms=6)
    ax[1].annotate(f"S2 disappears at {pc:.3f} deg (fit)", (pc, 0.0), xytext=(-170, 14),
                   textcoords="offset points", color=MUTED, fontsize=8)
    ax[0].set(xlabel="clockwise rotation of the right end (deg)", ylabel="energy (mJ)",
              title="a  stationary points at 1 % compression")
    ax[1].set(xlabel="clockwise rotation of the right end (deg)", ylabel="barrier (mJ)", title="b  barriers")
    for a in ax:
        style(a)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "landscape_c.png", dpi=140)


# ---------------------------------------------------------------------------
def part_d(dy=0.025):
    import reconfig.jax as rj
    c = bm.Case(**R.CASES["flat"])
    refs = flat_states(c)
    n = c.n_c
    S2 = refs["S2"]
    y0 = c.y_c(S2)
    ci = bm.Case(**R.CASES["flat"], hold=[(n, 1)], hold_values=[y0])
    k_hold = list(ci.beam.fixed_idx).index(2 * n + 1)

    def xc_at(y):
        xc = ci.xc.copy()
        xc[k_hold] = y
        return xc

    def to_ci(x):
        return ci.beam.x_of(c.X(x))

    E_args = ci.beam._E_args
    i_y = list(c.beam.free_idx).index(2 * n + 1)
    full_grad = c.beam._g_args
    ys = y0 + dy * np.arange(int(round((6.4 - y0) / dy)) + 1)
    x = to_ci(S2)
    rec = []
    t0 = time.time()
    for y in ys:
        xc = jnp.asarray(xc_at(y))
        r = rj.minimize(ci.energy, jnp.asarray(x), args=(xc,), gtol=bm.GTOL_LBFGS, max_step=0.05, max_iter=200_000)
        x = np.asarray(r.x)
        # indenter force: dE/dy_c, the force that holds the node (from the gradient of the free problem)
        X = ci.beam.X_of(x, np.asarray(xc))
        gfull = np.asarray(full_grad(jnp.asarray(c.beam.x_of(X)), c.xcj))
        Fy = float(gfull[i_y])
        rec.append(dict(y_c=float(y), energy=float(E_args(jnp.asarray(x), xc)), force=Fy, converged=r.converged,
                        x=c.beam.x_of(X)))
    log(f"  indentation: {len(ys)} steps of {dy} mm in {time.time() - t0:.0f} s")
    # zero crossings of the indenter force between the stable shapes
    F = np.array([r["force"] for r in rec])
    cross = [i for i in range(1, len(F) - 1) if F[i - 1] * F[i] < 0 and abs(rec[i]["y_c"]) < 3.0]
    res = dict(steps=[{k: v for k, v in r.items() if k != "x"} for r in rec], crossings=[])
    for i in cross:
        # the state at the force zero: interpolate y, solve, then compare with T, T' and Sigma
        ya, yb = rec[i - 1]["y_c"], rec[i]["y_c"]
        y = ya - F[i - 1] * (yb - ya) / (F[i] - F[i - 1])
        xr = np.asarray(rj.minimize(ci.energy, jnp.asarray(to_ci(rec[i]["x"])), args=(jnp.asarray(xc_at(y)),),
                                    gtol=bm.GTOL_LBFGS, max_step=0.05, max_iter=200_000).x)
        xf = c.beam.x_of(ci.beam.X_of(xr, xc_at(y)))
        d = {k: float(np.linalg.norm(xf - refs[k])) for k in ("T", "T_mirror", "Sigma")}
        res["crossings"].append(dict(y_c=float(y), energy=c.energy_of(xf), free_grad_max=c.grad_max(xf),
                                     distance=d, E_T=c.energy_of(refs["T"]), E_T_mirror=c.energy_of(refs["T_mirror"])))
        log(f"  force zero at y_c = {y:+.5f} mm: E = {c.energy_of(xf):.10f} mJ, free |g| {c.grad_max(xf):.1e}; "
            f"distance to T {d['T']:.2e}, to T' {d['T_mirror']:.2e}, to Sigma {d['Sigma']:.2e} mm")
    # is T a stable state of the indented beam (held at y_c(T))? index with the held coordinate removed
    for key in ("T", "T_mirror"):
        y = c.y_c(refs[key])
        idx, w, _ = _held_index(ci, xc_at, to_ci, refs[key], y)
        res[f"held_index_{key}"] = dict(y_c=y, index=int(idx), lowest=[float(v) for v in w])
        log(f"  {key} with y_c held at {y:+.5f}: index {idx} (lowest eigenvalues {np.round(w, 9)})")
    # the minimum-energy path through T against y_c (the relaxed band, as in part a)
    imgs, en, rb = mep_band(c, refs["T"])
    res["mep_T"] = [dict(y_c=[c.y_c(x) for x in imgs], energy=[float(e) for e in en], converged=rb.converged)]
    # the indentation energy against the band at the band's own y_c (interpolated along the indentation)
    yi = np.array([s_["y_c"] for s_ in rec])
    Ei = np.array([s_["energy"] for s_ in rec])
    order = np.argsort(yi)
    diff = [float(np.interp(c.y_c(x), yi[order], Ei[order]) - e) for x, e in zip(imgs, en)]
    res["indentation_minus_mep_at_band_images"] = diff
    log(f"  indentation energy minus band energy at the band's y_c: largest {max(diff):.3e} mJ, smallest {min(diff):.3e} mJ")
    save("d", res)
    plot_d(c, refs, res)


def _held_index(ci, xc_at, to_ci, x, y):
    v = ci.with_loading()
    v._set_xc(xc_at(y))
    idx, w, V = v.index(to_ci(x), k=2)
    return idx, w, V


def plot_d(c, refs, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = res["steps"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].plot([s["y_c"] for s in st], [s["energy"] for s in st], "--", color=C2, lw=1.8,
               label="indentation (node 56 held)")
    for k, m in enumerate(res["mep_T"]):
        ax[0].plot(m["y_c"], m["energy"], "-", color=C1, lw=1.8, marker="o", ms=3,
                   label="minimum-energy path through T (band)" if k == 0 else None)
    for key, lab in (("S1", "S1"), ("S2", "S2"), ("T", "T"), ("T_mirror", "T'")):
        ax[0].plot(c.y_c(refs[key]), c.energy_of(refs[key]), "o", color=INK, ms=6)
        off = (-14, 6) if lab == "T'" else (5, 5)
        ax[0].annotate(lab, (c.y_c(refs[key]), c.energy_of(refs[key])), xytext=off, textcoords="offset points",
                       color=MUTED, fontsize=8)
    ax[1].plot([s["y_c"] for s in st], [s["force"] for s in st], "-", color=C2, lw=1.8)
    ax[1].axhline(0, color=MUTED, lw=0.6)
    for cr in res["crossings"]:
        ax[1].plot(cr["y_c"], 0, "o", color=INK, ms=6)
    ax[0].set(xlabel=r"$y_c$ (mm)", ylabel="energy (mJ)", title="a  indentation against the minimum-energy path")
    ax[1].set(xlabel=r"$y_c$ (mm)", ylabel="dE/dy_c, force holding node 56 (N per mm depth)",
              title="b  force on the held node")
    ax[0].legend(frameon=False, fontsize=8)
    for a in ax:
        style(a)
    fig.tight_layout()
    fig.savefig(HERE / "landscape_d.png", dpi=140)


def replot(parts):
    """Redraw figures from results/landscape_<part>.json (no computation)."""
    c = bm.Case(**R.CASES["flat"])
    refs = flat_states(c)
    for p in parts:
        res = json.loads((HERE / "results" / f"landscape_{p}.json").read_text())
        if p == "a":
            xz, _, _ = c.newton_damped(c.x_straight)
            refs["Z"] = xz
            plot_a(c, refs, res["points"], res["paths"], res.get("bands"))
        elif p == "b":
            plot_b(res)
        elif p == "c":
            res["fold"] = {k: v for k, v in res["fold"].items() if k not in ("barrier_exponent", "distance_exponent")}
            res["fold"].update(fold_fit(res["fold"]["approach"]))          # the fit, from the saved points
            save("c", res)
            plot_c(res)
        elif p == "d":
            plot_d(c, refs, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="*", default=["a", "b", "c", "d"])
    ap.add_argument("--replot", action="store_true",
                    help="redraw figures from the saved results (part c: also refit the fold from the saved points)")
    a = ap.parse_args()
    if a.replot:
        replot(a.parts)
        return
    for p in a.parts:
        t0 = time.time()
        log(f"[part {p}]")
        dict(a=part_a, b=part_b, c=part_c, d=part_d)[p]()
        log(f"[part {p}] {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
