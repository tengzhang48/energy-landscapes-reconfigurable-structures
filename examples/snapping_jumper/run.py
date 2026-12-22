"""Snapping jumper: a slowly filled cap snaps at constant volume (Gorissen et al., Sci. Robot. 2020).

Part 1. The pressure-volume path of three single caps (thin clamped, thick clamped, thick roller; Fig. 1 of the
paper), followed by arc length; the limit point in volume, the isochoric point, the released energy Delta E
(two ways: the area -int p dV along the path, and the drop of elastic energy) and the pole travel Delta y_pole.

Part 2. The landscape at fixed volume behind the snap of the thick roller cap: the index of every point of the
path under pressure control and under volume control; at fixed volume, the two stable shapes, the transition
state between them and the barriers; the energy against the prescribed mean displacement of the pole region (the
outer face within 20 degrees of the pole); where the energy goes.

Checks (PASS or FAIL, each with its tolerance and reason) are like-for-like only: the model against a closed form,
internal consistency, the stability facts, and regression values of this code. Every comparison with a number of
the paper is reported as a difference, without PASS or FAIL: the paper does not give its mesh or define its
clamped base (SETUP.md).

    python run.py                    # the paper's three caps and the landscape of the roller cap
    python run.py --plot             # also writes the figures
    python run.py --eta 7 --plot     # one roller cap of another thickness (eta = R/t)
    python run.py --base clamped     # the thick cap with a clamped base
    python run.py --volume 0.75      # the landscape at another amount of liquid (Delta V / R^3)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from reconfig.checks import PRINTED, compare, difference

from caps import CAPS, PAPER_CAPS, build_cap, cap_path, snap_summary
from landscape import (barrier_table, critical_mode, energy_vs_patch, pole_patch_weights, pole_y,
                       states_at_volume)
from reconfig.volume_control import constrained_index_dense, constrained_newton, residual_tolerance

COLORS = {"both": "#2a78d6", "volume": "#eb6834", "unstable": "#1baf7a", "ink": "#0b0b0b", "muted": "#8a8986"}


def _cap_run(name, eta, theta, base, nt, ring, indices):
    t0 = time.time()
    mesh, s = build_cap(eta, theta, base, ring=ring, nt=nt)
    v_stop = 1.05 if base == "roller" else (0.2 if eta < 20 else 0.08)
    path = cap_path(s, eta, v_stop=v_stop, indices=indices)
    out = dict(name=name, eta=eta, theta=theta, base=base, ring=ring, nt=nt, n_free=s.n_free, n_grad=path.n_grad,
               n_hess=path.n_hess)
    try:
        summ, ev = snap_summary(s, mesh, path)
        out.update(summ, snaps=True)
    except ValueError as e:
        k = int(np.argmax(path.p))
        snaps = False if "no limit point" in str(e) and path.curve.converged else None
        out.update(snaps=snaps, message=f"{e} (continuation: {path.curve.message})", p_max=float(path.p[k]),
                   V_at_p_max=float(path.V[k]))
        ev = None
    if indices:
        out["indices"] = _index_segments(path)
    out["seconds"] = time.time() - t0
    return out, dict(mesh=mesh, solid=s, path=path, events=ev)


def _index_segments(path):
    """Stretches of the path with constant (index under pressure control, index under volume control)."""
    seg = []
    for k in range(len(path.p)):
        key = (int(path.index_p[k]), int(path.index_v[k]))
        if not seg or tuple(seg[-1]["index"]) != key:
            seg.append(dict(index=list(key), k0=k, k1=k, V0=float(path.V[k]), V1=float(path.V[k]),
                            p0=float(path.p[k]), p1=float(path.p[k])))
        else:
            seg[-1].update(k1=k, V1=float(path.V[k]), p1=float(path.p[k]))
    return seg


def run(*, eta=None, theta=60.0, base=None, nt=4, ring=True, volume=0.70, paper=True):
    """The paper's three caps (paper=True) or one cap; the landscape of the roller cap (or of the one cap)."""
    t0 = time.time()
    r = dict(nt=nt, ring=ring, volume=volume, caps={}, paper=paper)
    cases = dict(CAPS) if paper else {"custom": (eta, theta, base)}
    store = {}
    for name, (e, th, b) in cases.items():
        out, d = _cap_run(name, e, th, b, nt, ring, indices=True)
        r["caps"][name] = out
        store[name] = d
    main = "thick_roller" if paper else "custom"
    d = store[main]
    s, mesh, path, ev = d["solid"], d["mesh"], d["path"], d["events"]
    r["main"] = main
    if s.n_free < 1500 and path.index_p is not None:
        r["dense_check"] = _dense_index_check(s, path, every=10)
    if ev is not None:
        VL, VM = ev["L"]["V"], ev["M"]["V"]
        r["three_halves"] = _three_halves_fit(s, path, ev)
        r["barriers"] = barrier_table(s, mesh, path, ev, n=8, dense=(s.n_free < 1500))
        if VM < volume < VL:
            A, S, B = states_at_volume(s, path, volume, dense=(s.n_free < 1500))
            r["fixed_volume"] = dict(V0=volume, E=[A["E"], S["E"], B["E"]], p=[A["p"], S["p"], B["p"]],
                                     index_v=[A["index_v"], S["index_v"], B["index_v"]],
                                     index_p=[A["index_p"], S["index_p"], B["index_p"]],
                                     index_v_dense=[x.get("index_v_dense") for x in (A, S, B)],
                                     y=[pole_y(s, mesh, x["q"]) for x in (A, S, B)],
                                     residual=[A["residual"], S["residual"], B["residual"]])
            d["states"] = (A, S, B)
            # the energy at fixed volume against the prescribed mean vertical displacement of the pole region (a
            # distributed coordinate: holding the pole node alone folds on finer meshes, studies/probe_mesh.py)
            c = pole_patch_weights(s, mesh)
            prof = energy_vs_patch(s, mesh, path, volume, q_start=A["q"], p_start=A["p"], direction=-1.0,
                                   stop_at=float(c @ np.asarray(B["q"])) - 0.02)
            r["probe"] = _probe_summary(s, path, volume, prof, A, S, B, lambda q: float(c @ np.asarray(q)))
        # a volume just below the limit point (the closest that the path points resolve): barrier nearly zero,
        # drop nearly Delta E; at a stationary point at fixed volume dE/dV = p, so the drop differs from Delta E by
        # about (p_A - p_B) (V_L - V)
        for f in (1e-3, 1e-2, 3e-2, 1e-1):
            Vn = VL - f * (VL - VM)
            st = states_at_volume(s, path, Vn)
            if len(st) == 3:
                A1, S1, B1 = st
                r["near_limit"] = dict(V0=Vn, fraction=f, barrier=S1["E"] - A1["E"], drop=A1["E"] - B1["E"],
                                       dE=ev["L"]["E"] - ev["I"]["E"], dp=A1["p"] - B1["p"], delta=VL - Vn)
                break
        # energy bookkeeping and the critical mode at the limit point
        kL = ev["kL"]
        W = float(np.trapezoid(np.concatenate([path.p[: kL + 1], [ev["L"]["p"]]]),
                               np.concatenate([path.V[: kL + 1], [ev["L"]["V"]]])))
        r["energy"] = dict(E_L=ev["L"]["E"], fluid_work_to_L=W, E_I=ev["I"]["E"],
                           released_fraction=(ev["L"]["E"] - ev["I"]["E"]) / ev["L"]["E"], regions=_regions(s, mesh, ev))
        if s.n_free < 1500:
            lam, v, w4 = critical_mode(s, ev["L"]["q"], ev["L"]["p"])
            r["critical_mode"] = dict(eigenvalues=w4.tolist(), **_mode_profile(s, mesh, v))
    r["seconds"] = time.time() - t0
    r["_store"] = store
    return r


def _probe_summary(s, path, V0, prof, A, S, B, coord):
    """The curve of the probe (pole region held, volume held): where the prescribed displacement turns back (folds),
    its zeros of the force on the held region refined by Newton's method with the region free, its highest point."""
    y, E, f = prof["y"], prof["E"] - A["E"], prof["f"]
    dy = np.diff(y)
    folds = [k for k in range(1, len(dy)) if dy[k - 1] * dy[k] < 0]
    gtol = residual_tolerance(s, float(path.scale[-1]))
    zeros = []
    for k in range(1, len(f) - 1):
        if f[k] * f[k + 1] < 0:
            t = f[k] / (f[k] - f[k + 1])
            q0 = (1 - t) * prof["Q"][k] + t * prof["Q"][k + 1]
            p0 = (1 - t) * prof["p"][k] + t * prof["p"][k + 1]
            try:
                q, p, _, it, _ = constrained_newton(s, q0, p0, V0, gtol=gtol, max_iter=60)
                zeros.append(dict(E=float(s.energy(q)) - A["E"], y=coord(q)))
            except RuntimeError as err:
                zeros.append(dict(error=str(err)))
    km = int(np.argmax(E))
    nb = [E[j] for j in (km - 1, km + 1) if 0 <= j < len(E)]
    refs = [dict(E=S["E"] - A["E"], y=coord(S["q"])), dict(E=B["E"] - A["E"], y=coord(B["q"]))]
    return dict(points=len(y), folds=[dict(y=float(y[k]), E=float(E[k])) for k in folds], zeros=zeros, refs=refs,
                max_minus_EA=float(E[km]), y_at_max=float(y[km]), max_at_fold=bool(km in folds),
                drop_to_neighbours=float(E[km] - min(nb)) if nb else 0.0, barrier=S["E"] - A["E"], y_S=refs[0]["y"])


def _dense_index_check(s, path, every=10):
    """Indices at every ``every``-th path point from dense eigenvalues, against the sparse inertia and the
    Haynsworth count used along the path."""
    ks = list(range(0, len(path.p), every))
    bad = []
    for k in ks:
        H = s.hessian(path.q[k], path.p[k])
        b = np.asarray(s.grad_volume(path.q[k]))
        n_p = int(np.sum(np.linalg.eigvalsh(H.toarray()) < 0))
        n_v, _ = constrained_index_dense(H, b)
        if n_p != path.index_p[k] or n_v != path.index_v[k]:
            bad.append(k)
    return dict(points=len(ks), mismatches=bad)


def _three_halves_fit(s, path, ev, fractions=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2), wide=(1e-3, 0.1, 0.2, 0.4)):
    """Least-squares exponent of the barrier out of the upper shape against delta = V_L - V, over volumes
    delta = f (V_L - V_M) for the fractions given (and over a wider set, for comparison)."""
    VL, VM = ev["L"]["V"], ev["M"]["V"]

    def fit(fs):
        pts = []
        for f in fs:
            st = states_at_volume(s, path, VL - f * (VL - VM))
            if len(st) == 3:
                pts.append((f * (VL - VM), st[1]["E"] - st[0]["E"]))
        if len(pts) < 3:
            return None
        x, y = np.log([a for a, _ in pts]), np.log([b for _, b in pts])
        slope = float(np.polyfit(x, y, 1)[0])
        return dict(exponent=slope, delta_min=float(min(a for a, _ in pts)), delta_max=float(max(a for a, _ in pts)),
                    points=len(pts), barriers=[float(b) for _, b in pts])

    return dict(near=fit(fractions), wide=fit(wide), V_L=VL, V_M=VM)


def _regions(s, mesh, ev):
    X = np.asarray(mesh.X)
    c = X[mesh.quads].mean(axis=1)
    phi = np.degrees(np.arctan2(c[:, 0], c[:, 1]))
    ring = c[:, 1] < mesh.info["y_base"] - 1e-12
    th = mesh.info["theta"]
    eL, eI = s.element_energies(ev["L"]["q"]), s.element_energies(ev["I"]["q"])
    out = {}
    for lab, sel in (("pole third", (~ring) & (phi < th / 3)), ("middle third", (~ring) & (phi >= th / 3) & (phi < 2 * th / 3)),
                     ("base third", (~ring) & (phi >= 2 * th / 3)), ("ring", ring)):
        out[lab] = dict(E_L=float(eL[sel].sum()), E_I=float(eI[sel].sum()))
    return out


def _mode_profile(s, mesh, v):
    X = np.asarray(mesh.X)
    surf = mesh.surfaces["outer"]
    u = np.zeros(2 * mesh.n_nodes)
    u[s.free] = v
    mag = np.linalg.norm(u.reshape(-1, 2)[surf], axis=1)
    phis = np.degrees(np.arctan2(X[surf, 0], X[surf, 1]))
    j = int(np.argmax(mag))
    return dict(peak_polar_angle=float(phis[j]), base_over_peak=float(mag[-1] / mag[j]),
                profile=(mag / mag[j]).tolist(), polar_angle=phis.tolist())


# ----------------------------------------------------------------------------------------------- checks
def check(r):
    """Like-for-like checks: (name, passed, detail)."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []
    for name, c in r["caps"].items():
        if not c.get("snaps"):
            if r["paper"] and name == "thick_clamped" and r["ring"]:
                out.append((f"{name}: snaps at constant volume", False, c.get("message", "")))
            continue
        out.append(compare(f"{name}: Delta E as area -int p dV against the drop of elastic energy", c["dE_area"],
                           c["dE_drop"], 1e-4, "cubic Hermite quadrature along the path points (fourth order in the "
                           "step); the two routes agree to the corrector tolerance when the path is resolved",
                           "computed here; dE_el = p dV along an equilibrium path", relative=True))
    if r["paper"] and r["nt"] == 4 and r["ring"]:
        for name in r["caps"]:
            c = r["caps"][name]
            for q, key in (("dE", "dE_drop"), ("dy", None)):
                spec = exp.get(f"regression_{name}_{q}")
                if spec is None or not c.get("snaps"):
                    continue
                got = c[key] if key else c["dy"]["pole_outer"]
                out.append(compare(f"{name}: {q} against this code's regression value (nt 4)", got, spec["value"],
                                   spec["tol"], spec["basis"], spec["source"], relative=True))
    main = r["caps"][r["main"]]
    if "indices" in main and main.get("snaps"):
        seg = main["indices"]
        vol_only = [s_ for s_ in seg if s_["index"] == [1, 0] and s_["V1"] <= main["L"]["V"] + 1e-9]
        out.append(("stretch stable under volume control only, between the pressure maximum and the limit point",
                    bool(vol_only), "; ".join(f"index (p, V) = (1, 0) for dV/R^3 {s_['V0']:.3f} to {s_['V1']:.3f}"
                                              for s_ in vol_only) or "none found"))
        first = seg[0]
        out.append(("start of the path stable under both controls", first["index"] == [0, 0],
                    f"index {first['index']} up to dV/R^3 {first['V1']:.3f}"))
    fv = r.get("fixed_volume")
    if fv:
        ok = fv["index_v"] == [0, 1, 0]
        out.append((f"at dV/R^3 = {fv['V0']}: two stable shapes and one transition state (index on the constraint)",
                    ok, f"indices {fv['index_v']} (sparse inertia), {fv['index_v_dense']} (dense eigenvalues)"))
    nl = r.get("near_limit")
    if nl:
        tol = 2.0 * abs(nl["dp"]) * nl["delta"]
        out.append(compare(f"drop between the two stable shapes at {100 * nl['fraction']:g} % of (V_L - V_M) below the "
                           "limit volume against Delta E", nl["drop"], nl["dE"], tol,
                           f"twice the first-order change (p_A - p_B)(V_L - V) = {abs(nl['dp']) * nl['delta']:.2e} "
                           "(dE/dV = p at a stationary point at fixed volume)", "Delta E = E(L) - E(I), computed here"))
        out.append(("barrier just below the limit volume is small compared with Delta E",
                    nl["barrier"] < 0.05 * nl["dE"],
                    f"barrier {nl['barrier']:.3e} < 0.05 x Delta E = {0.05 * nl['dE']:.3e} at "
                    f"{100 * nl['fraction']:g} % of (V_L - V_M) below V_L"))
    en = r.get("energy")
    if en:
        out.append(compare("stored energy at the limit point against the work of the fluid up to it", en["fluid_work_to_L"],
                           en["E_L"], 0.002, "trapezoid rule on the path points up to the limit point",
                           "E(L), computed here", relative=True))
    pr = r.get("probe")
    if pr:
        fl = pr["folds"]
        out.append(("energy against the prescribed mean displacement of the pole region is single-valued from A to B",
                    not fl, f"{len(fl)} folds (the prescribed displacement turns back) along the {pr['points']} points"
                    + (" at " + ", ".join(f"{a['y']:.4f}" for a in fl) if fl else "")))
        z, refs = pr["zeros"], pr["refs"]
        ok = len(z) == 2 and all("E" in a for a in z)
        if ok:
            dE = max(abs(a["E"] - b["E"]) for a, b in zip(z, refs))
            dyp = max(abs(a["y"] - b["y"]) for a, b in zip(z, refs))
            tolE = 1e-6 * pr["barrier"]
            ok = dE <= tolE and dyp <= 1e-6
            detail = (f"2 zeros along the curve; refined with the region free: largest energy difference {dE:.1e} "
                      f"mu R^3 (tolerance {tolE:.1e}, 1e-6 of the barrier), largest difference of the coordinate "
                      f"{dyp:.1e} R (tolerance 1e-6 R): both routes solve the same equations to the Newton tolerance")
        else:
            detail = f"zeros found after A: {z} (expected: S, then B)"
        out.append(("the zeros of the force on the held region are the transition state and the inverted shape of the "
                    "pressure-volume path", ok, detail))
        out.append(compare("highest energy along that curve against the energy of the transition state (both minus E_A)",
                           pr["max_minus_EA"], pr["barrier"], max(pr["drop_to_neighbours"], 1e-12),
                           "sampling: for a smooth maximum the true top lies within the energy drop from the highest "
                           "sampled point to its lower neighbour", "transition state from the path"))
    dc = r.get("dense_check")
    if dc:
        out.append(("indices along the path (sparse inertia, Haynsworth count) against dense eigenvalues",
                    not dc["mismatches"], f"{dc['points']} points (every tenth), mismatches at {dc['mismatches']}"))
    th = r.get("three_halves")
    if th and th["near"]:
        n_ = th["near"]
        out.append(compare(f"exponent of the barrier against V_L - V (least squares, {n_['points']} volumes, V_L - V "
                           f"from {n_['delta_min']:.2e} to {n_['delta_max']:.2e})", n_["exponent"], 1.5, 0.02,
                           "the normal form of a fold gives 3/2 as V -> V_L; the next term, of relative size "
                           "(V_L - V)/(V_L - V_M) <= 0.05 here, shifts the fitted exponent by about 1 %",
                           "saddle-node normal form"))
    return out


FINE_MESHES = {"thick_clamped": [(24, 1.0), (16, 0.5), (8, 0.25)], "thin_clamped": [(12, 1.0), (8, 0.5)],
               "thick_roller": [(16, 1.0), (8, 0.5), (16, 0.5)]}


def converged_runs(name):
    """The convergence-study runs of a cap on its finest meshes in each direction (studies/convergence.py; the
    first-choice support, with ring, kappa/mu = 1e4)."""
    runs = []
    for f in sorted((HERE / "results").glob("convergence_*.json")):
        runs += json.loads(f.read_text())["runs"]
    base = CAPS[name][2]
    out = []
    for nt, a in FINE_MESHES[name]:
        for rr in runs:
            if (rr["name"] == name and rr["nt"] == nt and abs(rr["aspect"] - a) < 1e-12 and rr["base"] == base
                    and rr["ring"] and abs(rr["kappa"] - 1e4) < 1):
                out.append(rr)
                break
    return out


def differences(r):
    """Comparisons with the paper's numbers on converged meshes (studies/convergence.py), one line per fine mesh,
    reported without PASS or FAIL: the comparison is not like for like (expected.toml, differs)."""
    if not (r["paper"] and r["ring"]):
        return []
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []
    getters = {"dE": lambda c: c["dE_drop"], "dy": lambda c: c["dy"]["pole_outer"]}
    for name in ("thin_clamped", "thick_clamped", "thick_roller"):
        runs = converged_runs(name)
        if not runs:
            out.append((f"{name}: comparison with the paper", "results/convergence_*.json missing: run "
                        "studies/convergence.py"))
            continue
        for q in ("dE", "dy"):
            spec = exp[f"paper_{name}_{q}"]
            for c in runs:
                out.append(difference(f"{name}: {q} (nt {c['nt']}, aspect {c['aspect']:g}) against the paper",
                                      getters[q](c), spec["value"], spec["differs"], spec["source"]))
    figs = (("fig1_thin_VL", "thin_clamped", lambda c: c["L"]["V"]), ("fig1_thin_pL", "thin_clamped", lambda c: c["L"]["p"]),
            ("fig1_thin_pI", "thin_clamped", lambda c: c["I"]["p"]), ("fig1_roller_VL", "thick_roller", lambda c: c["L"]["V"]),
            ("fig1_roller_pL", "thick_roller", lambda c: c["L"]["p"]), ("fig1_roller_pI", "thick_roller", lambda c: c["I"]["p"]),
            ("fig1_roller_pmax", "thick_roller", lambda c: c["p_max"]),
            ("fig1_thick_clamped_pmax", "thick_clamped", lambda c: c["p_max"]))
    for key, name, get in figs:
        spec = exp[key]
        for c in converged_runs(name):
            out.append(difference(f"{spec['meaning']} (nt {c['nt']}, aspect {c['aspect']:g}) against {spec['source']} "
                                  "(read)", get(c), spec["value"], spec["differs"], spec["source"]))
    return out


# ----------------------------------------------------------------------------------------------- figures
def plot(r, folder=HERE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": COLORS["ink"]})
    store = r["_store"]
    names = list(r["caps"])
    fig, axs = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.2), squeeze=False)
    for ax, name in zip(axs[0], names):
        d = store[name]
        path, ev = d["path"], d["events"]
        c = r["caps"][name]
        if path.index_p is not None:
            lab = np.where((path.index_p == 0) & (path.index_v == 0), 0, np.where(path.index_v == 0, 1, 2))
            for k in range(len(path.p) - 1):
                col = (COLORS["both"], COLORS["volume"], COLORS["unstable"])[lab[k]]
                ls = ("-", "-", ":")[lab[k]]
                ax.plot(path.V[k:k + 2], path.p[k:k + 2], ls, color=col, lw=2)
            for i, (txt, col) in enumerate((("stable at fixed pressure and at fixed volume", COLORS["both"]),
                                            ("stable only at fixed volume", COLORS["volume"]),
                                            ("unstable", COLORS["unstable"]))):
                ax.plot([], [], ("-", "-", ":")[i], color=col, lw=2, label=txt)
        else:
            ax.plot(path.V, path.p, "-", color=COLORS["both"], lw=2)
        if ev is not None:
            ax.plot([ev["L"]["V"]], [ev["L"]["p"]], "o", color=COLORS["ink"], ms=6, label="limit point L")
            ax.plot([ev["I"]["V"]], [ev["I"]["p"]], "o", mfc="white", mec=COLORS["ink"], ms=6,
                    label="isochoric point I")
            ax.plot([ev["L"]["V"], ev["I"]["V"]], [ev["L"]["p"], ev["I"]["p"]], "-", color=COLORS["muted"], lw=1)
        ax.set_xlabel("volume of liquid  $\\Delta V / R^3$")
        ax.set_ylabel("pressure  $p / \\mu$")
        ax.set_title(f"{name.replace('_', ' ')}: eta = {c['eta']:g}, {c['base']}", fontsize=9)
        ax.grid(True, color="#e6e5e1", lw=0.6)
        ax.axhline(0, color=COLORS["muted"], lw=0.6)
        if name == r["main"]:
            ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(folder / "pressure_volume.png", dpi=130)
    plt.close(fig)
    # landscape figure: energy against the mean displacement of the pole region at several fixed volumes (main cap)
    d = store[r["main"]]
    s, mesh, path, ev = d["solid"], d["mesh"], d["path"], d["events"]
    if ev is None:
        _plot_single_well(plt, s, mesh, path, folder)
        return
    VL, VM = ev["L"]["V"], ev["M"]["V"]
    vols = [VM + f * (VL - VM) for f in (0.25, 0.55, 0.85)] + [VL + 0.03]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    shades = ["#9ec5f2", "#5f9fe6", "#2a78d6", "#0f3f80"]
    c = pole_patch_weights(s, mesh)
    yc = lambda q: float(c @ np.asarray(q))  # noqa: E731
    yA_ref = yc(ev["L"]["q"])
    any_folds = False
    for V0, col in zip(vols, shades):
        st = states_at_volume(s, path, V0)
        if not st:
            continue
        start = st[0]
        y_end = yc(st[-1]["q"]) - 0.06
        prof = energy_vs_patch(s, mesh, path, V0, q_start=start["q"], p_start=start["p"], direction=-1.0,
                               stop_at=y_end)
        ys, Es = prof["y"], prof["E"]
        if len(st) == 1:          # only the inverted shape is left: trace upwards from it as well
            up = energy_vs_patch(s, mesh, path, V0, q_start=start["q"], p_start=start["p"], direction=1.0,
                                 stop_at=yA_ref + 0.08)
            ys, Es = np.concatenate([up["y"][::-1], ys]), np.concatenate([up["E"][::-1], Es])
        E0 = st[-1]["E"]
        ax.plot(ys, (Es - E0) * 1e4, "-", color=col, lw=2, label=f"$\\Delta V/R^3$ = {V0:.3f}"
                + (" (past the limit point)" if len(st) == 1 else ""))
        dys = np.diff(ys)
        folds = [k for k in range(1, len(dys)) if dys[k - 1] * dys[k] < 0]
        if folds:               # the prescribed displacement turns back: the curve is drawn as it is, folds marked
            ax.plot(ys[folds], (Es[folds] - E0) * 1e4, "x", color=COLORS["ink"], ms=6)
            any_folds = True
        for x in st:
            mk = "o" if x["index_v"] == 0 else "^"
            ax.plot([yc(x["q"])], [(x["E"] - E0) * 1e4], mk, color=col, mec=COLORS["ink"], ms=6)
    ax.set_xlabel("mean vertical displacement of the pole region (outer face within 20$^\\circ$) / R  (prescribed)")
    ax.set_ylabel("energy at fixed volume (1e-4 $\\mu R^3$)")
    ax.set_title("energy at a fixed amount of liquid (circles: stable shapes, triangles: transition states"
                 + (", x: folds)" if any_folds else ")"), fontsize=8)
    ax.grid(True, color="#e6e5e1", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    rows = [b for b in r["barriers"] if b.get("n_states") == 3]
    ax2.plot([b["V0"] for b in rows], [b["barrier_A_to_B"] * 1e4 for b in rows], "o-", color=COLORS["both"], lw=2,
             ms=4, label="barrier out of the upper shape")
    ax2.plot([b["V0"] for b in rows], [b["barrier_B_to_A"] * 1e4 for b in rows], "s--", color=COLORS["volume"], lw=2,
             ms=4, label="barrier out of the inverted shape")
    ax2.axvline(VL, color=COLORS["ink"], lw=1)
    ax2.text(VL, ax2.get_ylim()[1] * 0.5, "limit point ", fontsize=7, va="center", ha="right")
    ax2.set_xlabel("volume of liquid  $\\Delta V / R^3$")
    ax2.set_ylabel("barrier  $/\\,10^{-4} \\mu R^3$")
    ax2.grid(True, color="#e6e5e1", lw=0.6)
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "landscape.png", dpi=130)
    plt.close(fig)
    # shapes of the stationary points at the chosen volume and at L, I
    if "states" in d:
        A, S, B = d["states"]
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        X = np.asarray(mesh.X)
        surf_o, surf_i = mesh.surfaces["outer"], mesh.surfaces["inner"]
        for q, col, ls, lab in ((np.zeros(s.n_free), COLORS["muted"], ":", "rest"),
                                (A["q"], COLORS["both"], "-", "stable shape A"),
                                (S["q"], COLORS["unstable"], "--", "transition state S"),
                                (B["q"], COLORS["volume"], "-", "inverted shape B")):
            u = np.zeros(2 * mesh.n_nodes)
            u[s.free] = q
            x = X + u.reshape(-1, 2)
            for side in (1, -1):
                ax.plot(side * x[surf_o, 0], x[surf_o, 1], ls, color=col, lw=1.8, label=lab if side == 1 else None)
                ax.plot(side * x[surf_i, 0], x[surf_i, 1], ls, color=col, lw=0.8)
        ax.set_aspect("equal")
        ax.set_title(f"stationary shapes at fixed volume $\\Delta V/R^3$ = {r['volume']}", fontsize=9)
        ax.axis("off")
        ax.legend(fontsize=7, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.25))
        fig.tight_layout()
        fig.savefig(folder / "shapes.png", dpi=130)
        plt.close(fig)


def _plot_single_well(plt, s, mesh, path, folder):
    """No limit point in volume: at every fixed volume there is one shape; the energy against the mean displacement
    of the pole region has a single well (drawn at four volumes along the path)."""
    Vmax = float(np.max(path.V))
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    shades = ["#9ec5f2", "#5f9fe6", "#2a78d6", "#0f3f80"]
    for f, col in zip((0.2, 0.4, 0.6, 0.8), shades):
        V0 = f * Vmax
        st = states_at_volume(s, path, V0)
        if len(st) != 1:
            continue
        x = st[0]
        c = pole_patch_weights(s, mesh)
        y0 = float(c @ np.asarray(x["q"]))
        dn = energy_vs_patch(s, mesh, path, V0, q_start=x["q"], p_start=x["p"], direction=-1.0, stop_at=y0 - 0.12)
        up = energy_vs_patch(s, mesh, path, V0, q_start=x["q"], p_start=x["p"], direction=1.0, stop_at=y0 + 0.12)
        ys = np.concatenate([up["y"][::-1], dn["y"]])
        Es = np.concatenate([up["E"][::-1], dn["E"]])
        ax.plot(ys, (Es - x["E"]) * 1e4, "-", color=col, lw=2, label=f"$\\Delta V/R^3$ = {V0:.3f}")
        ax.plot([y0], [0.0], "o", color=col, mec=COLORS["ink"], ms=6)
    ax.set_xlabel("mean vertical displacement of the pole region (outer face within 20$^\\circ$) / R  (prescribed)")
    ax.set_ylabel("energy at fixed volume (1e-4 $\\mu R^3$)")
    ax.set_title("one shape at every amount of liquid: a single valley, no barrier, no snap", fontsize=8)
    ax.grid(True, color="#e6e5e1", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "landscape.png", dpi=130)
    plt.close(fig)


def summary(r):
    out = {k: v for k, v in r.items() if k != "_store"}
    return out


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(f"{float(obj):.10g}")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json(obj.tolist())
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--eta", type=float, help="one roller cap with this R/t (default: the paper's three caps)")
    ap.add_argument("--theta", type=float, default=60.0, help="polar angle in degrees (with --eta or --base)")
    ap.add_argument("--base", choices=["roller", "clamped"], help="base of the single cap (with or without --eta)")
    ap.add_argument("--volume", type=float, default=0.70, help="fixed volume Delta V/R^3 for the landscape")
    ap.add_argument("--nt", type=int, default=4, help="elements through the thickness (even)")
    ap.add_argument("--no-ring", action="store_true", help="caps without the ring at the base")
    a = ap.parse_args()
    paper = a.eta is None and a.base is None and a.theta == 60.0
    r = run(eta=a.eta if a.eta is not None else 8.5, theta=a.theta, base=a.base or "roller", nt=a.nt,
            ring=not a.no_ring, volume=a.volume, paper=paper)
    for name, c in r["caps"].items():
        if c.get("snaps"):
            print(f"{name:14s} eta {c['eta']:g} {c['base']:7s}: Delta E = {c['dE_drop']:.4e} mu R^3 (area {c['dE_area']:.4e}), "
                  f"Delta y_pole = {c['dy']['pole_outer']:.4f} R (mid {c['dy']['pole_mid']:.4f}, inner {c['dy']['pole_inner']:.4f}); "
                  f"L at dV/R^3 {c['L']['V']:.4f}, p/mu {c['L']['p']:.5f}; I p/mu {c['I']['p']:.5f}")
        else:
            print(f"{name:14s} eta {c['eta']:g} {c['base']:7s}: no limit point in volume (no snap); "
                  f"largest pressure {c['p_max']:.5f} mu at dV/R^3 {c['V_at_p_max']:.4f}")
    main = r["caps"][r["main"]]
    for sgm in main.get("indices", []):
        print(f"  index (pressure control, volume control) = ({sgm['index'][0]}, {sgm['index'][1]}) "
              f"for dV/R^3 {sgm['V0']:.3f} to {sgm['V1']:.3f}")
    fv = r.get("fixed_volume")
    if fv:
        print(f"  at dV/R^3 = {fv['V0']}: E(A, S, B) - E(A) = 0, {fv['E'][1] - fv['E'][0]:.4e}, {fv['E'][2] - fv['E'][0]:.4e}; "
              f"indices on the constraint {fv['index_v']}; pole y {np.round(fv['y'], 4).tolist()}")
    print(f"run time {r['seconds']:.1f} s")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    diffs = differences(r)
    if diffs:
        print("differences from the paper, reported without PASS or FAIL (not like for like):")
        for name, detail in diffs:
            print(f"  {name}: {detail}")
    (HERE / "results").mkdir(exist_ok=True)
    tag = "paper" if paper else f"eta{a.eta if a.eta is not None else 8.5:g}_{a.base or 'roller'}_theta{a.theta:g}"
    tag += "" if a.nt == 4 else f"_nt{a.nt}"
    tag += "_noring" if a.no_ring else ""
    (HERE / "results" / f"run_{tag}.json").write_text(json.dumps(_json(summary(r)), indent=1))
    if a.plot:
        plot(r)
    failed = [name for name, ok, _ in results if not ok]
    print(f"checks: {len(results)}, failed: {len(failed)}")
    for name in failed:
        print(f"  failed: {name}")
    sys.exit(1 if failed else 0)
