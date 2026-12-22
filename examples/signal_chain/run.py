"""The signal chain of Raney et al. (2016): the published result, with checks.

    python examples/signal_chain/run.py                 # beam checks, potentials, fronts, diode (about 3 min)
    python examples/signal_chain/run.py --plot          # also potentials.png and fronts.png
    python examples/signal_chain/run.py --set k=500     # one front with another spring stiffness (N/m)
    python examples/signal_chain/run.py --set d=18.0    # ... another end-to-end distance (mm; Fig. 3A has 17.0-18.5)
    python examples/signal_chain/run.py --set gamma=0.04  # ... another damping (N s/m)

Raney, Nadkarni, Daraio, Kochmann, Lewis, Bertoldi, PNAS 113, 9722 (2016), Eq. 3 and Supporting Information.

Steps:
0. SETUP.md: every input with its page, and the inputs the paper does not state.
1. verify_beam.py: the beam elements against Euler buckling loads and the cantilever elastica.
2. The on-site potential V(x; d) of our beam model (depth 5.4 mm) beside the paper's Figs. 3A and S3B.
3. Fronts of Eq. 3 with the paper's m, gamma, k: speed, width, E/v = DeltaV/(2 gamma), with two potentials: the
   paper's V read from Fig. 3A (like for like with the authors' simulations, within the reading of V), and our
   beam V (differences only, because the beam depth is not stated).
4. The diode: 25 soft + 25 stiff units, a front started at either end.

Comparisons with the authors' simulated numbers made with the paper's V go through reconfig.checks.compare
(PASS/FAIL within the stated tolerance); all others through reconfig.checks.difference (no verdict).
Units: mm, ms, g, N, mJ; speeds in units per second (the paper's m/s need the unit spacing, which it does not state).
Writes results/run.json (results/run_<key><value>.json with --set).
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import potential as P  # noqa: E402
import verify_beam  # noqa: E402
from chain import (GAMMA, K_SOFT, K_STIFF, Chain, crossing_times, front_speed, kinetic_per_mass,  # noqa: E402
                   max_velocity_speed, pulse_width)
from reconfig.checks import compare, difference  # noqa: E402

SPACING = 12.4                  # mm, read from Fig. 1A (SETUP.md); used only to give speeds in m/s
BEAM_D = (16.7, 17.0, 17.5, 18.0, 18.5, 18.6, 19.0)
FIG3A_D = (17.0, 17.5, 18.0, 18.5)


def beam_features(d, **kw):
    """Features of the beam model's own curve (not of the polynomial): positions of the corner, zeros, extremes."""
    x, V, F, lam = P.beam_curve(d, **kw)
    i0 = int(np.argmin(np.abs(x)))
    zc = [x[i] - F[i] * (x[i + 1] - x[i]) / (F[i + 1] - F[i]) for i in range(i0, len(x) - 1) if F[i] > 0 >= F[i + 1]]
    zu = [x[i] - F[i] * (x[i + 1] - x[i]) / (F[i + 1] - F[i]) for i in range(i0, len(x) - 1)
          if F[i] < 0 <= F[i + 1] and x[i] > 1.0]
    xb, xs0 = zc[0], zu[0]
    first = (x >= 0) & (x <= xb)                     # the first hump of the force, before the unstable state
    j1 = int(np.nonzero(first)[0][np.argmax(F[first])])
    sel = (x > xb) & (x < xs0)
    return dict(x_b=float(xb), x_s0=float(xs0), V_b=float(np.interp(xb, x, V)), V_s0=float(np.interp(xs0, x, V)),
                F_max=float(F[j1]), x_F_max=float(x[j1]), F_min=float(np.min(F[sel])),
                x_F_min=float(x[sel][np.argmin(F[sel])]), lowest_eig=float(np.min(lam)), x=x, V=V, F=F)


def front(pot, k, n, units, t_end, gamma=GAMMA):
    """A front started by holding unit 1 at x = 0 (SETUP.md): speed, width and the E/v relation."""
    ch = Chain(pot, np.full(n - 1, k), gamma=gamma)
    t, X, Vv = ch.simulate(ch.step_state(1), np.zeros(n), t_end, dt=0.002, save_every=25, hold=(0, ch.x_s1))
    tc = crossing_times(ch, t, X)
    if not np.isfinite(tc[units[-1]]):
        return dict(propagates=False, switched=int(np.sum(ch.switched_fraction(X[-1]) > 0.5)))
    v, rms = front_speed(ch, t, X, units)
    tw = (tc[units[0]], tc[units[-1]])
    w, wmin, wmax = pulse_width(ch, t, X, tw)
    Ek = kinetic_per_mass(Vv)
    sel = (t >= tw[0]) & (t <= tw[1])
    return dict(propagates=True, speed=1000 * v, speed_fit_rms_ms=rms,
                speed_max_velocity=1000 * max_velocity_speed(t, Vv, units, tw),
                width=w, width_min=wmin, width_max=wmax, E_over_v=float(np.mean(Ek[sel])) / v,
                dV_over_2gamma=ch.dV / (2 * ch.gamma), K=ch.m * float(np.mean(Ek[sel])), dV=ch.dV)


def diode_runs(pot, interface="soft", t_end=1500.0, gamma=GAMMA):
    k = np.array([K_SOFT] * 24 + [K_SOFT if interface == "soft" else K_STIFF] + [K_STIFF] * 24)
    ch = Chain(pot, k, gamma=gamma)
    out = {}
    for start, left, hold in (("soft end", True, (0, None)), ("stiff end", False, (49, None))):
        x0 = ch.step_state(1, left=left)
        t, X, Vv = ch.simulate(x0, np.zeros(50), t_end, dt=0.002, save_every=100, hold=(hold[0], ch.x_s1))
        s = ch.switched_fraction(X[-1])
        out[start] = dict(switched=int(np.sum(s > 0.5)), kinetic_end=float(ch.m * kinetic_per_mass(Vv)[-1]),
                          frozen_units=[int(i) + 1 for i in np.nonzero((s > 0.1) & (s < 0.9))[0]])
    return out


def run(overrides=None):
    t0 = time.time()
    o = overrides or {}
    r = dict(overrides=o, notes=[])
    if o:                                   # one front with a changed parameter (README: things to try)
        d = o.get("d", 17.5)
        k = o.get("k", 1000 * K_SOFT) / 1000.0          # N/m on the command line, N/mm in the model
        gamma = o.get("gamma", GAMMA)
        pot = P.get("fig3a" if f"{d:.1f}" in ("17.0", "17.5", "18.0", "18.5") else "beam", d)
        n = 300 if k > 0.5 else (150 if gamma < 0.05 else 60)   # long enough for the steady front (E/v law)
        units = np.arange(int(0.5 * n), int(0.83 * n))
        r["front"] = front(pot, k, n, units, 4000.0 if k < 0.05 else 900.0, gamma=gamma)
        r["potential"] = pot.summary()
        r["source"] = pot.label
        r["k"] = k
        # the static prediction: is there a pinned front (an energy minimum with a front) at this k?
        from statics import kind, newton
        chs = Chain(pot, np.full(29, k))
        xs, ok = newton(chs, chs.step_state(15))
        sw = chs.switched_fraction(xs).sum() if ok else np.nan
        r["pinned"] = bool(ok and kind(chs, xs)[1] == 0 and abs(sw - 15) < 1.0)
        r["diode"] = diode_runs(pot, gamma=gamma) if "k" not in o else None
        r["seconds"] = time.time() - t0
        return r
    r["verify_beam"] = verify_beam.check(verify_beam.run())
    r["beam"] = {d: beam_features(d) for d in BEAM_D}
    r["beam_variants"] = {name: beam_features(17.5, **kw) for name, kw in
                          (("linear stretching", dict(axial="linear")), ("80 elements", dict(n_el=80)),
                           ("theta0 14 deg", dict(theta0_deg=14.0)), ("theta0 16 deg", dict(theta0_deg=16.0)),
                           ("depth 10.8 mm", dict(depth=10.8)))}
    r["beam_plane_strain"] = {d: beam_features(d, strain="plane-strain") for d in FIG3A_D}
    r["fig3a"] = {d: P.from_fig3a(d).summary() for d in FIG3A_D}
    r["beam_poly"] = {d: P.from_beam(d).summary() for d in (17.5, 18.6)}
    fr = {}
    for src, d in (("fig3a", 17.5), ("fig3a", 18.5), ("beam", 17.5), ("beam", 18.6)):
        pot = P.get(src, d)
        fr[(src, d, "k80")] = front(pot, K_SOFT, 50, np.arange(15, 41), 1200.0 if src == "beam" else 600.0)
        fr[(src, d, "k2100")] = front(pot, K_STIFF, 300, np.arange(150, 251), 600.0 if src == "beam" else 450.0)
    r["fronts"] = fr
    # the 0.1 mm step in d (Fig. 3A has no 18.6 mm curve): its size with the beam V
    r["beam_18p5_k80"] = front(P.get("beam", 18.5), K_SOFT, 50, np.arange(15, 41), 1200.0)
    # parts of the tolerance of the like-for-like speed: gamma printed with one digit, the reading of V
    from potential import Potential
    pot = P.from_fig3a(17.5)
    c = np.asarray(pot.coef)
    variants = {"gamma 0.075": (pot, 0.075), "gamma 0.085": (pot, 0.085),
                "V x 1.03": (Potential(tuple(1.03 * c), pot.lo, pot.hi, "V x 1.03"), GAMMA),
                "x x 1.03": (Potential(tuple(np.poly1d(c)(np.poly1d([1.0 / 1.03, 0.0])).coeffs), 1.03 * pot.lo,
                                       1.03 * pot.hi, "x x 1.03"), GAMMA)}
    r["speed_parts"] = {name: front(pp, K_SOFT, 50, np.arange(15, 41), 600.0, gamma=g)["speed"]
                        for name, (pp, g) in variants.items()}
    r["diode"] = {(src, iface): diode_runs(P.get(src, 17.5), iface) for src in ("fig3a", "beam")
                  for iface in ("soft", "stiff")}
    from statics import e_tot
    r["E_tot"] = {src: {N: e_tot(P.get(src, 17.5), N) for N in (3, 4, 5, 16, 17, 20, 25)} for src in ("fig3a", "beam")}
    r["E_tot_by_d"] = {d: {N: e_tot(P.from_fig3a(d), N) for N in (3, 17)} for d in FIG3A_D}
    r["seconds"] = time.time() - t0
    return r


def _exp():
    return tomllib.loads((HERE / "expected.toml").read_text())


def check(r):
    """List of (name, passed, detail): model checks and like-for-like comparisons with stated tolerances."""
    if r["overrides"]:
        f = r["front"]
        out = [("the dynamics agree with the static landscape: a front runs exactly when no pinned front exists",
                f["propagates"] != r["pinned"],
                f"front {'runs' if f['propagates'] else 'does not run'} (dynamics); a pinned front "
                f"{'exists' if r['pinned'] else 'does not exist'} at k = {1000 * r['k']:g} N/m (Newton from a step "
                f"state, Hessian index)")]
        if f["propagates"]:
            out.append(compare("E/v against DeltaV/(2 gamma)", f["E_over_v"], f["dV_over_2gamma"], 1e-3,
                               "steady pulse, time step 2 us", "p. 9726", relative=True, unit="mm^2/ms"))
        return out
    out = list(r["verify_beam"])
    e = _exp()["expected"]
    # the beam model's states
    for d, b in r["beam"].items():
        out.append((f"beam model, d = {d} mm: two stable states, every point of the displacement-controlled path stable",
                    b["lowest_eig"] > 0 and b["x_s0"] > b["x_b"] > 0,
                    f"x^s1 = 0, unstable state at {b['x_b']:.3f} mm, x^s0 = {b['x_s0']:.3f} mm; lowest Hessian eigenvalue "
                    f"of the beam along the path {b['lowest_eig']:.1e} N/mm (positive)"))
    v = r["beam_variants"]
    base = r["beam"][17.5]
    out.append(compare("beam V_b at d = 17.5 mm: neo-Hookean against linear stretching (the paper's two descriptions)",
                       base["V_b"], v["linear stretching"]["V_b"], 0.01, "axial strains below about 1 %; a difference "
                       "above 1 % would make the choice matter", "SI p. 2 and p. 9724", relative=True, unit="mJ"))
    out.append(compare("beam V_b at d = 17.5 mm: 40 against 80 elements", base["V_b"], v["80 elements"]["V_b"], 0.01,
                       "mesh convergence; 1 % is below the reading accuracy of the figures compared with",
                       "this model", relative=True, unit="mJ"))
    out.append(compare("beam V_b scales with the depth: depth 10.8 mm against twice 5.4 mm",
                       v["depth 10.8 mm"]["V_b"], 2 * base["V_b"], 1e-6, "E b multiplies both EA and EI, so V is "
                       "proportional to b; the remainder is the solver tolerance", "this model", relative=True,
                       unit="mJ"))
    # fronts with the paper's V: like for like with the authors' simulations
    f = r["fronts"][("fig3a", 17.5, "k80")]
    s = e["speed_sim_17p5_k80"]
    sp = r["speed_parts"]
    v0 = f["speed"]
    parts = {"gamma 0.075-0.085": max(abs(sp["gamma 0.075"] / v0 - 1), abs(sp["gamma 0.085"] / v0 - 1)),
             "V x 1.03": abs(sp["V x 1.03"] / v0 - 1), "x x 1.03": abs(sp["x x 1.03"] / v0 - 1), "slope read": 0.005}
    tol = sum(parts.values())
    basis = ("sum of: " + ", ".join(f"{name} {100 * v:.1f} %" for name, v in parts.items())
             + " (speeds at gamma 0.075 and 0.085: " + f"{sp['gamma 0.075']:.1f} and {sp['gamma 0.085']:.1f} units/s)")
    out.append(compare("front speed, V of Fig. 3A, d = 17.5 mm, k = 80 N/m, against the slope of Fig. S4B (read)",
                       v0, s["value"], tol, basis, s["source"], relative=True, unit="units/s"))
    out.append(compare("tolerance of the speed check, recomputed from its parts, against the value in expected.toml",
                       tol, s["tol"], 0.005, "the parts come from runs of this script; 0.5 percentage points",
                       "expected.toml", unit="(fraction)", percent=False))
    s = e["width_sim_17p5_k80"]
    out.append(compare("pulse width, V of Fig. 3A, d = 17.5 mm, k = 80 N/m, against Fig. 3C (read)", f["width"],
                       s["value"], s["tol"], s["basis"], s["source"], unit="units"))
    s = e["etot_soft"]
    out.append(compare("E_tot (Eq. 4) with V of Fig. 3A and N = 4, the width the text pairs with it, against the "
                       "printed 0.2-0.3 mJ", r["E_tot"]["fig3a"][4], s["value"], s["tol"], s["basis"], s["source"],
                       unit="mJ"))
    s = e["etot_stiff"]
    out.append(compare("E_tot (Eq. 4) with V of Fig. 3A and N = 20 (k = 2100 N/m) against the printed 1 mJ",
                       r["E_tot"]["fig3a"][20], s["value"], s["tol"], s["basis"], s["source"], unit="mJ"))
    # the E/v relation and the two speed measures, in every run
    for key, fr in r["fronts"].items():
        name = f"{key[0]} V, d = {key[1]} mm, k = {key[2][1:]} N/m"
        if not fr["propagates"]:
            out.append((f"{name}: the front propagates", False, f"{fr['switched']} units switched"))
            continue
        out.append(compare(f"{name}: E/v against DeltaV/(2 gamma)", fr["E_over_v"], fr["dV_over_2gamma"], 1e-3,
                           "steady pulse; time step 2 us; 1e-3 is the averaging over the window", "p. 9726",
                           relative=True, unit="mm^2/ms"))
        out.append(compare(f"{name}: speed from the point of largest velocity against the crossing times",
                           fr["speed_max_velocity"], fr["speed"], 0.02, "both measure the same steady front; the "
                           "largest-velocity point is located to a fraction of a unit at each saved time",
                           "p. 9725 (definition)", relative=True, unit="units/s"))
    # the diode
    for (src, iface), dd in r["diode"].items():
        a, b = dd["soft end"], dd["stiff end"]
        out.append((f"diode ({src} V, interface spring {iface}): started at the soft end the front stops at the "
                    "interface (Fig. 4B)", a["switched"] < 26 and a["kinetic_end"] < 1e-12,
                    f"{a['switched']} of 50 units switched; units still between 10 and 90 %: {a['frozen_units']}; "
                    f"kinetic energy at 1.5 s {a['kinetic_end']:.1e} mJ"))
        out.append((f"diode ({src} V, interface spring {iface}): started at the stiff end the front runs through "
                    "(Fig. 4C)", b["switched"] == 50, f"{b['switched']} of 50 units switched"))
    return out


def differences(r):
    """Comparisons that are not like for like: (name, detail), without PASS or FAIL."""
    if r["overrides"]:
        return []
    e = _exp()["expected"]
    out = []
    # the beam model against the paper's potential and force curves
    for d in FIG3A_D:
        b = r["beam"][d]
        for q, unit in (("V_b", "mJ"), ("V_s0", "mJ"), ("x_b", "mm"), ("x_s0", "mm")):
            s = e[f"fig3a_{q}_{str(d).replace('.', 'p')}"]
            out.append(difference(f"beam model {q}, d = {d} mm, against Fig. 3A (read)", b[q], s["value"],
                                  s["differs"], s["source"], unit=unit, percent=unit == "mJ"))
    b = r["beam"][17.5]
    for q, key, unit in (("F_max", "s3b_F_max", "N"), ("x_F_max", "s3b_x_F_max", "mm"), ("F_min", "s3b_F_min", "N"),
                         ("x_F_min", "s3b_x_F_min", "mm"), ("x_b", "s3b_x_b", "mm"), ("x_s0", "s3b_x_s0", "mm")):
        s = e[key]
        out.append(difference(f"beam model {q}, d = 17.5 mm, against Fig. S3B (read)", b[q], s["value"], s["differs"],
                              s["source"], unit=unit, percent=unit == "N"))
    # speeds and widths that need the unit spacing, another d, or an experiment
    fr = r["fronts"]
    for key, src_key, scale, unit in (
            ("speed_exp_17p5_k80", ("fig3a", 17.5, "k80"), SPACING / 1000, "m/s"),
            ("speed_exp_18p6_k80", ("fig3a", 18.5, "k80"), SPACING / 1000, "m/s"),
            ("speed_exp_18p6_k2100", ("fig3a", 18.5, "k2100"), SPACING / 1000, "m/s"),
            ("speed_sim_18p6_k80", ("fig3a", 18.5, "k80"), 1.0, "units/s"),
            ("speed_map_17p5_k2100", ("fig3a", 17.5, "k2100"), SPACING / 1000, "m/s"),
            ("speed_map_mirrored_17p5_k2100", ("fig3a", 17.5, "k2100"), SPACING / 1000, "m/s"),
            ("speed_exp_map_18p6_k2100", ("fig3a", 18.5, "k2100"), 1.0, "units/s"),
            ("width_exp_k80", ("fig3a", 18.5, "k80"), None, "units"),
            ("width_exp_k2100", ("fig3a", 18.5, "k2100"), None, "units"),
            ("width_text_k2100", ("fig3a", 17.5, "k2100"), None, "units")):
        s = e[key]
        f = fr[src_key]
        got = f["width"] if scale is None else f["speed"] * scale
        out.append(difference(f"{key}: {src_key[0]} V, d = {src_key[1]} mm, {src_key[2][1:]} N/m", got, s["value"],
                              s["differs"], s["source"], unit=unit))
    for key in ("speed_exp_17p5_k80", "speed_exp_18p6_k80", "speed_exp_18p6_k2100"):
        s = e[key]
        src_key = {"speed_exp_17p5_k80": ("beam", 17.5, "k80"), "speed_exp_18p6_k80": ("beam", 18.6, "k80"),
                   "speed_exp_18p6_k2100": ("beam", 18.6, "k2100")}[key]
        out.append(difference(f"{key}: beam V, d = {src_key[1]} mm, {src_key[2][1:]} N/m",
                              fr[src_key]["speed"] * SPACING / 1000, s["value"],
                              "our beam V (depth 5.4 mm, not stated); experiment; unit spacing read from Fig. 1A",
                              s["source"], unit="m/s"))
    f2 = r["fronts"][("fig3a", 17.5, "k2100")]
    for key in ("width_sim_17p5_k2100", "width_sim_17p5_k2100_second_reading"):
        s = e[key]
        out.append(difference(f"pulse width, V of Fig. 3A, d = 17.5 mm, k = 2100 N/m, 300 units, against {s['source']}",
                              f2["width"], s["value"], s["differs"], s["source"], unit="units"))
    s = e["etot_soft_N3"]
    out.append(difference("E_tot (Eq. 4), V of Fig. 3A, N = 3 (our width 3.19) against the printed 0.2-0.3 mJ",
                          r["E_tot"]["fig3a"][3], s["value"], s["differs"], s["source"], unit="mJ"))
    for d in FIG3A_D:
        tag = str(d).replace(".", "p")
        for N, kk in ((3, "k80"), (17, "k2100")):
            for axis in ("printed", "mirrored"):
                s = e[f"etot_map_{axis}_{tag}_{kk}"]
                out.append(difference(f"E_tot (Eq. 4), V of Fig. 3A, N = {N}, d = {d} mm, against Fig. 3D read at the "
                                      f"{axis} d axis", r["E_tot_by_d"][d][N], s["value"], s["differs"], s["source"],
                                      unit="mJ"))
    b5, b6 = r["beam_18p5_k80"]["speed"], r["fronts"][("beam", 18.6, "k80")]["speed"]
    out.append(("the 0.1 mm step from 18.5 to 18.6 mm, beam V, k = 80 N/m",
                f"{b5:.1f} -> {b6:.1f} units/s ({100 * (b6 / b5 - 1):+.1f} %); the paper's V gives "
                f"{r['fronts'][('fig3a', 18.5, 'k80')]['speed']:.1f} units/s at 18.5 mm against 364.6 units/s in Fig. 2E "
                "(18.6 mm): the step accounts for about 7-10 % of a factor of 2"))
    for d in FIG3A_D:
        b = r["beam_plane_strain"][d]
        for q in ("V_b", "V_s0"):
            s = e[f"fig3a_{q}_{str(d).replace('.', 'p')}"]
            out.append(difference(f"beam model in plane strain, {q}, d = {d} mm, against Fig. 3A (read)", b[q], s["value"],
                                  "plane strain (4E/3); depth not stated (5.4 mm used); tilt read; v0(d) deduced",
                                  s["source"], unit="mJ"))
    return out


def summary(r):
    def clean(o):
        if isinstance(o, dict):
            return {(", ".join(map(str, k)) if isinstance(k, tuple) else str(k)): clean(v) for k, v in o.items()
                    if k not in ("x", "V", "F")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 10)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    return clean(r)


def plot(r, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, aqua, ink, muted = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
    plt.rcParams.update({"axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    data = json.loads((HERE / "fig3a_potentials.json").read_text())["curves"]
    a = ax[0]
    xs = np.linspace(-0.8, 7.2, 400)
    for d, col in ((17.0, orange), (17.5, blue), (18.5, aqua)):
        pot = P.from_fig3a(d)
        sel = (xs > pot.lo) & (xs < pot.hi)
        a.plot(xs[sel], pot.v(xs[sel]), color=col, lw=2, label=f"Fig. 3A, d = {d} mm (read)")
        b = r["beam"][d] if d in r["beam"] else None
        if b is not None:
            a.plot(b["x"], b["V"], color=col, lw=1, ls="--")
    a.set_ylim(-0.02, 0.3)
    a.set_xlabel("displacement x (mm)")
    a.set_ylabel("on-site potential V (mJ)")
    a.set_title("(a) V: paper (solid) and our beam, depth 5.4 mm (dashed)", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=7)
    b = ax[1]
    bb = r["beam"][17.5]
    b.plot(bb["x"], bb["F"], color=blue, lw=2, label="our beam model, depth 5.4 mm")
    b.plot(bb["x"], bb["F"] * 0.0904 / bb["F_max"], color=blue, lw=1, ls=":",
           label=f"the same x {0.0904 / bb['F_max']:.2f} (shape only; not used)")
    s3b = json.loads((HERE / "results" / "s3b_digitized.json").read_text()) if (HERE / "results" / "s3b_digitized.json").exists() else None
    if s3b:
        b.plot(s3b["x"], s3b["F"], color=orange, lw=2, label="Fig. S3B, numerical (read)")
    b.set_xlim(-0.5, 7)
    b.set_ylim(-0.08, 0.12)
    b.axhline(0, color=muted, lw=0.6)
    b.set_xlabel("displacement x (mm)")
    b.set_ylabel("force on the mass (N)")
    b.set_title("(b) Force of one unit, d = 17.5 mm", loc="left", fontsize=9)
    b.legend(frameon=False, fontsize=7)
    c = ax[2]
    pot = P.from_fig3a(17.5)
    ch = Chain(pot, np.full(49, K_SOFT))
    t, X, _ = ch.simulate(ch.step_state(1), np.zeros(50), 450.0, dt=0.002, save_every=250, hold=(0, ch.x_s1))
    im = c.imshow(ch.switched_fraction(X), aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                  extent=[0.5, 50.5, t[0], t[-1]])
    c.grid(False)
    c.set_xlabel("unit")
    c.set_ylabel("time (ms)")
    c.set_title("(c) A front, V of Fig. 3A, d = 17.5 mm, k = 80 N/m", loc="left", fontsize=9)
    fig.colorbar(im, ax=c, label="fraction switched")
    fig.tight_layout()
    fig.savefig(folder / "potentials.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="k (N/m), d (mm) or gamma (N s/m): one front with a changed parameter")
    args = ap.parse_args()
    sets = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.set}
    r = run(sets)
    if sets:
        f = r["front"]
        print(f"{r['source']}: DeltaV = {r['potential']['dV']:.4f} mJ, barrier from x^s0 {r['potential']['barrier_from_s0']:.4f} mJ")
        if f["propagates"]:
            print(f"front: {f['speed']:.1f} units/s ({f['speed'] * SPACING / 1000:.2f} m/s with a = {SPACING} mm), "
                  f"width {f['width']:.2f} units, kinetic energy {f['K']:.4f} mJ")
        else:
            print(f"no front: {f['switched']} unit(s) switched after 4 s; the springs are too weak to pull the next "
                  f"unit over its own barrier (a pinned front is an energy minimum: {r['pinned']})")
        if r.get("diode"):
            dd = r["diode"]
            print(f"diode: started at the soft end {dd['soft end']['switched']} of 50 switched; "
                  f"at the stiff end {dd['stiff end']['switched']} of 50")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    diffs = differences(r)
    if diffs:
        print("differences from the paper, reported without PASS or FAIL (not like for like):")
        for name, detail in diffs:
            print(f"  {name}: {detail}")
    print(f"run time {r['seconds']:.0f} s")
    tag = "run" + "".join(f"_{k}{v:g}" for k, v in sets.items())
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(summary(r), indent=1))
    if args.plot and not sets:
        plot(r, HERE)
        print(f"saved {HERE / 'potentials.png'}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
