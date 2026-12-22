"""The beam inputs the paper does not give: sensitivity, estimates from the paper's text and photographs, results.

    python examples/signal_chain/beam_inputs.py --sensitivity   # one input at a time (about 3 min)
    python examples/signal_chain/beam_inputs.py --range         # the potential at the corners of the ranges (about 5 min)
    python examples/signal_chain/beam_inputs.py --implied       # the thickness calibrated on Fig. 3A (about 2 min)
    python examples/signal_chain/beam_inputs.py --chain         # the chain at the ends of t and the calibrated t (4 min)
    python examples/signal_chain/beam_inputs.py --chain "implied t, plane stress,implied t, plane strain"
    python examples/signal_chain/beam_inputs.py --report        # tables and difference lines from the stored results

The beam model (beam.py) needs inputs that the paper prints only partly: the tilt of the undeformed beam (drawn in
Fig. S3A), the out-of-plane depth (not stated), the beam thickness and length as printed (L = 7 mm and L/t = 18 are
stated as design values, p. 9723), the undeformed end-to-end distance d0 from which v0 = (d0 - d)/2 is measured
(19.0 mm, SI p. 2), and plane stress or plane strain (not stated). This script

1. varies one input at a time about the stated values and reports how the barrier V_b, the energy V_s0 of the
   higher stable state and their positions respond (log-derivatives for the energies, shifts for the positions);
2. evaluates the potential at the corners of the estimated ranges (ESTIMATES, from photo_estimates.py; the evidence
   is in SETUP.md, "Estimated inputs") and says whether the paper's potential (Fig. 3A, Fig. S3B) lies inside;
3. finds the one thickness at which the beam model, every other input at its stated value, reproduces the barrier of
   Fig. 3A at d = 17.5 mm, in plane stress and in plane strain ("calibrated on Fig. 3A"); the barrier at the other d,
   the higher stable state and the positions are then comparisons of shape;
4. runs the chain (d = 17.5 mm) with the beam potential at the two ends of the thickness range and at the calibrated
   thickness: pinning threshold k_c, start barriers at 80 and 2100 N/m, junction barrier, speed and width at 80 N/m.

The photograph bounds the thickness from above only, so there is no best estimate of it. Every comparison here uses
estimated or calibrated inputs, so it is a difference, never a PASS or FAIL. Writes results/beam_inputs_<step>.json.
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

from run import beam_features  # noqa: E402
import photo_estimates  # noqa: E402

BASE = dict(theta0_deg=15.0, depth=5.4, t=7.0 / 18.0, L=7.0, d0=19.0, strain="plane-stress")

# one-at-a-time steps for the sensitivity (not estimates)
STEPS = {"theta0_deg": (13.0, 17.0), "depth": (4.86, 5.94), "t": (0.35, 0.428), "L": (6.3, 7.7), "d0": (18.8, 19.2),
         "strain": ("plane-strain",)}

FIG3A = {17.0: dict(V_b=0.2176, V_s0=0.0981, x_b=3.54, x_s0=6.52), 17.5: dict(V_b=0.1722, V_s0=0.082, x_b=3.46, x_s0=5.95),
         18.0: dict(V_b=0.1268, V_s0=0.0701, x_b=2.94, x_s0=5.1), 18.5: dict(V_b=0.0808, V_s0=0.0554, x_b=2.38, x_s0=3.97)}
S3B = dict(F_max=0.0904, x_F_max=0.32, F_min=-0.0618, x_F_min=5.36, x_b=3.43, x_s0=6.06)    # d = 17.5 mm (read)

KEYS = ("V_b", "V_s0", "x_b", "x_s0", "F_max", "F_min")


def feats(d, **over):
    kw = dict(BASE, **over)
    f = beam_features(d, **kw)
    return {k: float(f[k]) for k in KEYS}


def sensitivity(ds=(17.5, 18.5)):
    out = {}
    for d in ds:
        base = feats(d)
        rows = {"base": base}
        for name, vals in STEPS.items():
            for v in vals:
                f = feats(d, **{name: v})
                rows[f"{name}={v}"] = f
                if name == "strain":
                    dl = None
                else:
                    dl = np.log(v / BASE[name])
                msg = []
                for k in ("V_b", "V_s0"):
                    r = f[k] / base[k]
                    msg.append(f"{k} x{r:.3f}" + ("" if dl is None else f" (d ln/d ln {np.log(r) / dl:+.2f})"))
                for k in ("x_b", "x_s0"):
                    msg.append(f"{k} {f[k] - base[k]:+.3f} mm")
                print(f"d = {d}: {name} = {v}: " + ", ".join(msg), flush=True)
        out[d] = rows
    return out


ESTIMATES = photo_estimates.load_estimates()
READINGS = photo_estimates.readings(photo_estimates.load_summary())
INPUTS = ("t", "depth", "theta0_deg", "L", "d0", "strain")
D_FIG3A = (17.0, 17.5, 18.0, 18.5)
CAL_D = 17.5                         # the calibration uses the barrier of Fig. 3A at this d only
CALIBRATED = "calibrated on Fig. 3A"
RANGE_SETTINGS = ("stated", "t=low", "t=high", "weakest V", "strongest V", "t low, the others raising V",
                  "positions low, t low", "positions low, t high", "positions high, t low", "positions high, t high")


def implied():
    f = HERE / "results" / "beam_inputs_implied.json"
    return json.loads(f.read_text()) if f.exists() else {}


def setting(which):
    """Inputs of a named setting. 'stated': the paper's values (t = L/18, theta0 15 deg, b 5.4 mm, L 7 mm, d0 19 mm,
    plane stress, as the paper describes its one-dimensional law); 't=low', 't=high': the ends of the thickness range,
    plane strain, the rest stated; corners of the ranges; 'implied t (plane stress)', 'implied t (plane strain)': the
    thickness calibrated on Fig. 3A, the rest stated."""
    lo = {k: ESTIMATES[k][0] for k in INPUTS}
    hi = {k: ESTIMATES[k][2] for k in INPUTS}
    strain = ESTIMATES["strain"][1]
    if which == "stated":
        return dict(BASE)
    if which in ("t=low", "t=high"):
        return dict(BASE, t=(lo if which == "t=low" else hi)["t"], strain=strain)
    if which.startswith("implied t"):
        st = "plane-stress" if "plane stress" in which else "plane-strain"
        return dict(BASE, t=implied()[st]["t"], strain=st)
    if which == "weakest V":         # every input at the end of its range that lowers V
        return dict(t=lo["t"], depth=lo["depth"], theta0_deg=lo["theta0_deg"], L=hi["L"], d0=lo["d0"],
                    strain=lo["strain"])
    if which == "strongest V":
        return dict(t=hi["t"], depth=hi["depth"], theta0_deg=hi["theta0_deg"], L=lo["L"], d0=hi["d0"],
                    strain=hi["strain"])
    if which == "t low, the others raising V":   # the design thickness with every other input at its strong end
        return dict(t=lo["t"], depth=hi["depth"], theta0_deg=hi["theta0_deg"], L=lo["L"], d0=hi["d0"],
                    strain=hi["strain"])
    if which.startswith("positions "):  # theta0, L, d0 at the ends that move the stationary points down or up
        pos, tend = which[len("positions "):].split(", t ")
        P_, T_ = (lo if pos == "low" else hi), (lo if tend == "low" else hi)
        return dict(BASE, t=T_["t"], strain=strain, theta0_deg=P_["theta0_deg"], L=P_["L"], d0=P_["d0"])
    raise KeyError(which)


def potential_range(res=None):
    """The beam potential's features at the corners of the ranges, at the d of Fig. 3A (force features at 17.5 mm
    for Fig. S3B). Settings already in ``res`` are kept, settings no longer used are dropped."""
    res = {} if res is None else {k: v for k, v in res.items() if k in RANGE_SETTINGS}
    for name in RANGE_SETTINGS:
        if name in res:
            continue
        kw = setting(name)
        res[name] = {"inputs": kw}
        for d in D_FIG3A:
            res[name][str(d)] = feats(d, **kw)
        print(name, {d: round(res[name][str(d)]["V_b"], 4) for d in D_FIG3A}, flush=True)
    return res


def implied_thickness(strain, d=CAL_D, rtol=1e-4):
    """The thickness at which the beam model (every other input stated) gives the barrier of Fig. 3A at d: secant
    iteration on log V_b against log t, started from the stated thickness. Calibrated on Fig. 3A."""
    target = FIG3A[d]["V_b"]
    t_a = BASE["t"]
    v_a = feats(d, t=t_a, strain=strain)["V_b"]
    hist = [(t_a, v_a)]
    t_b = t_a * (target / v_a) ** (1 / 2.93)      # first step with the log-derivative of the sensitivity run
    for _ in range(8):
        v_b = feats(d, t=t_b, strain=strain)["V_b"]
        hist.append((t_b, v_b))
        if abs(v_b / target - 1) < rtol:
            break
        (t1, v1), (t2, v2) = hist[-2], hist[-1]
        t_b = t2 * (target / v2) ** (np.log(t2 / t1) / np.log(v2 / v1))
    return t_b, hist


def implied_runs():
    out = {}
    for strain in ("plane-stress", "plane-strain"):
        t, hist = implied_thickness(strain)
        out[strain] = dict(t=float(t), iterations=[[float(a), float(b)] for a, b in hist], target=FIG3A[CAL_D]["V_b"],
                           calibrated_on=f"V_b of Fig. 3A at d = {CAL_D} mm", features={})
        for d in D_FIG3A:
            out[strain]["features"][str(d)] = feats(d, t=t, strain=strain)
        print(strain, f"t = {t:.4f} mm ({CALIBRATED})", {d: round(out[strain]["features"][str(d)]["V_b"], 4)
                                                         for d in D_FIG3A}, flush=True)
    return out


def range_report(res):
    """The paper's values against ours over the corners of the ranges: inside or not (no best value: the photograph
    does not fix the thickness)."""
    rows = []
    names = list(res)
    for d in D_FIG3A:
        for q in ("V_b", "V_s0", "x_b", "x_s0"):
            vals = [res[n][str(d)][q] for n in names]
            rows.append(dict(d=d, q=q, paper=FIG3A[d][q], lo=min(vals), hi=max(vals),
                             inside=bool(min(vals) <= FIG3A[d][q] <= max(vals)), source="Fig. 3A (read)"))
    for q in ("F_max", "F_min", "x_b", "x_s0"):
        vals = [res[n]["17.5"][q] for n in names]
        rows.append(dict(d=17.5, q=q, paper=S3B[q], lo=min(vals), hi=max(vals),
                         inside=bool(min(vals) <= S3B[q] <= max(vals)), source="Fig. S3B numerical (read)"))
    return rows


def shape_report(imp, rng):
    """Comparisons of shape with the thickness calibrated on Fig. 3A (V_b at 17.5 mm), as difference lines."""
    from reconfig.checks import difference
    lines = []
    for strain, r in imp.items():
        label = f"implied t = {r['t']:.3f} mm, {strain} ({CALIBRATED})"
        for d in D_FIG3A:
            f = r["features"][str(d)]
            for q in ("V_b", "V_s0", "x_b", "x_s0"):
                if q == "V_b" and d == CAL_D:
                    continue                    # the calibration quantity is not used as a comparison
                unit = "mJ" if q.startswith("V") else "mm"
                lines.append(difference(f"beam V, {label}, d = {d} mm, {q}", f[q], FIG3A[d][q],
                                        f"thickness {CALIBRATED} (V_b at {CAL_D} mm); a comparison of shape",
                                        "Fig. 3A (read)", unit=unit, percent=q.startswith("V")))
        f = r["features"]["17.5"]
        for q in ("F_max", "F_min", "x_b", "x_s0"):
            unit = "N" if q.startswith("F") else "mm"
            lines.append(difference(f"beam V, {label}, d = 17.5 mm, {q}", f[q], S3B[q],
                                    f"thickness {CALIBRATED} (V_b at {CAL_D} mm); a comparison of shape",
                                    "Fig. S3B numerical (read)", unit=unit, percent=q.startswith("F")))
    ratios = {}
    for name, feats_by_d in [("stated inputs", {d: rng["stated"][str(d)] for d in D_FIG3A})] + [
            (f"implied t, {st} ({CALIBRATED})", {d: r["features"][str(d)] for d in D_FIG3A}) for st, r in imp.items()]:
        ratios[name] = {d: dict(V_b=FIG3A[d]["V_b"] / feats_by_d[d]["V_b"], V_s0=FIG3A[d]["V_s0"] / feats_by_d[d]["V_s0"])
                        for d in D_FIG3A}
    return lines, ratios


def start_barrier(pot, k, n):
    """Barrier for starting a front at the free left end: the continuum guess refined by Newton (landscape.py).

    Where Newton from that guess does not end at an index-1 saddle (with a strong V against k the critical nucleus
    spans about two units and the continuum guess is too far off), the single-ended climb of methods.py is used:
    reconfig.jax.climb from the all-unswitched state displaced along its softest mode (which sits at the free ends),
    then Newton. The result is accepted only if it is an index-1 saddle at the left end.
    """
    import landscape as LS
    import statics as S
    import reconfig.jax as rj
    from chain import Chain
    from reconfig import refine_saddle
    ch, nu = LS.end_nucleation(pot, k, n)
    flat = np.full(n, ch.x_s0)
    E_flat = ch.E(flat)
    if nu["converged"] and nu["kind"][1] == 1:
        return float(nu["barrier"]), "continuum guess + Newton"
    w, vecs = np.linalg.eigh(ch.hess(flat))
    tau = vecs[:, 0] if abs(vecs[0, 0]) >= abs(vecs[-1, 0]) else vecs[::-1, 0]   # the left-end copy of the mode
    tau = tau * np.sign(-tau[0])                                                  # unit 1 moves towards x_s1
    res, lam, v = rj.climb(ch._energy, flat + 0.05 * tau, tau0=tau, gtol=1e-6, max_iter=20000, update_every=100)
    x, ok = refine_saddle(ch.landscape(), np.asarray(res.x), 1e-9)
    kd = S.kind(ch, x)
    at_left = abs(x[0] - ch.x_s0) > abs(x[-1] - ch.x_s0)
    if not (ok and kd[1] == 1 and at_left):
        return None, f"not found (climb + Newton: converged {ok}, index {kd[1]}, at the left end {at_left})"
    return float(ch.E(x) - E_flat), (f"climb along the softest mode + Newton (Newton from the continuum guess ended "
                                     f"at an index-{nu['kind'][1]} point, p = {nu['p']:.1f})")


def chain_quantities(pot, label):
    """k_c, start barriers at 80 and 2100 N/m, the junction barrier and arrival energy, speed and width at 80 N/m."""
    import landscape as LS
    import statics as S
    import diode_energy
    from run import front
    from chain import K_SOFT, K_STIFF
    t0 = time.time()
    out = {"label": label, "potential": {k: float(v) for k, v in pot.summary().items()}}
    _, k_lo, k_hi = LS.pinned_threshold(pot)
    out["k_c"] = 1000 * 0.5 * (k_lo + k_hi)
    for label_k, k, n in (("k80", K_SOFT, 40), ("k2100", K_STIFF, 120)):
        out[f"start_barrier_{label_k}"], out[f"start_method_{label_k}"] = start_barrier(pot, k, n)
    ch_d = LS.diode_chain(pot, "soft")
    st = S.stationary_on_profile(ch_d, S.profile(ch_d, ch_d.step_state(20), np.arange(20.0, 38.0 + 1e-9, 0.05)))
    fz = [s_ for s_ in st if s_["index"] == 0]
    sd = [s_ for s_ in st if s_["index"] == 1]
    if fz and sd:
        out["junction_barrier"] = float(sd[0]["energy"] - fz[0]["energy"])
        arr = diode_energy.run_one(LS.GAMMA_PAPER, pot, fz[0]["energy"], sd[0]["energy"], fz[0]["x"])
        a22 = arr["arrival"].get(22.0)
        out["arrival_H_minus_frozen_p22"] = None if a22 is None else a22["H_minus_frozen"]
        out["junction_crossed"] = arr["crossed"]
        out["final_p"] = arr["final_p"]
    else:
        out["junction_barrier"] = None
    fr = front(pot, K_SOFT, 50, np.arange(15, 41), 1200.0)
    out["front_k80"] = {k: fr.get(k) for k in ("propagates", "speed", "width", "E_over_v", "dV_over_2gamma")}
    out["seconds"] = time.time() - t0
    print(label, json.dumps({k: v for k, v in out.items() if k != "potential"}), flush=True)
    return out


def chain_runs(which):
    import potential as P
    res = {}
    for name in which:
        kw = setting(name)
        x, V, F, lam = P.beam_curve(17.5, **kw)
        pot = P.from_curve(x, F, f"beam model, d = 17.5 mm, {name}")
        res[name] = dict(inputs=kw, **chain_quantities(pot, name))
    return res


def _load(name):
    f = HERE / "results" / name
    return json.loads(f.read_text()) if f.exists() else None


CHAIN_COLUMNS = (("t=low", "t = 0.389 mm (design), plane strain"), ("t=high", "t = 0.69 mm (upper bound), plane strain"),
                 ("implied t (plane stress)", "implied t, plane stress (" + CALIBRATED + ")"),
                 ("implied t (plane strain)", "implied t, plane strain (" + CALIBRATED + ")"))


def report():
    """Tables and difference lines from the stored results (run --range, --implied and --chain first)."""
    from reconfig.checks import difference
    print("Estimates (low, best, high); the thickness has no best value (the photograph bounds it from above only):")
    for k, v in ESTIMATES.items():
        print(f"   {k}: {v}")
    r = READINGS
    print(f"Thickness readings, reported, not estimates (min, median, max): twice the ridge-to-sharp-edge distance "
          f"{', '.join(f'{v:.3f}' for v in r['t_sharp_edge_mm'])} mm; full width at half maximum "
          f"{', '.join(f'{v:.3f}' for v in r['t_fwhm_mm'])} mm; blur {r['blur_mm']:.2f} mm; {r['px_per_mm']:.2f} px/mm; "
          f"design L/18 = {7 / 18:.3f} mm = {7 / 18 * r['px_per_mm']:.1f} px")
    rng = _load("beam_inputs_range.json")
    if rng:
        print(f"\nBeam potential over the corners of the estimated ranges ({len(rng)} settings: "
              + "; ".join(rng) + "):")
        print("   d | quantity | paper (source) | ours over the range | paper's value")
        for q in range_report(rng):
            print(f"   {q['d']} | {q['q']} | {q['paper']:.4f} ({q['source']}) | {q['lo']:.4f} to {q['hi']:.4f} | "
                  f"{'inside' if q['inside'] else 'outside'}")
        tl = rng.get("t low, the others raising V")
        if tl:
            print("   t = 0.389 mm with every other input at the end that raises V: " + ", ".join(
                f"d = {d}: V_b {tl[str(d)]['V_b']:.4f} mJ (Fig. 3A {FIG3A[d]['V_b']:.4f}, "
                f"{100 * (tl[str(d)]['V_b'] / FIG3A[d]['V_b'] - 1):+.1f} %)" for d in D_FIG3A))
    imp = implied()
    if imp and rng:
        lines, ratios = shape_report(imp, rng)
        print(f"\nImplied thickness ({CALIBRATED}: V_b = {FIG3A[CAL_D]['V_b']} mJ at d = {CAL_D} mm, every other input "
              f"stated):")
        for st, v in imp.items():
            inside = ESTIMATES["t"][0] <= v["t"] <= ESTIMATES["t"][2]
            print(f"   {st}: t = {v['t']:.4f} mm ({v['t'] / (7 / 18):.3f} x L/18); iterations (t, V_b): "
                  + ", ".join(f"({a:.4f}, {b:.5f})" for a, b in v["iterations"])
                  + f"; inside the range {ESTIMATES['t'][0]}-{ESTIMATES['t'][2]} mm: {inside}")
        print("\nShape: Fig. 3A / beam model, at the four d (V_b; V_s0):")
        for name, rr in ratios.items():
            vb = [rr[d]["V_b"] for d in D_FIG3A]
            vs = [rr[d]["V_s0"] for d in D_FIG3A]
            print(f"   {name}: V_b " + " ".join(f"{x:.3f}" for x in vb) + f" (spread {100 * (max(vb) / min(vb) - 1):.1f} %)"
                  + "; V_s0 " + " ".join(f"{x:.3f}" for x in vs) + f" (spread {100 * (max(vs) / min(vs) - 1):.1f} %)")
        print()
        for name, detail in lines:
            print(f"   DIFF  {name}: {detail}")
    # the chain
    ch = {}
    for f in sorted((HERE / "results").glob("beam_inputs_chain_*.json")):
        ch.update(json.loads(f.read_text()))
    land = {src: _load(f"landscape_{src}.json") for src in ("fig3a", "beam")}
    run = _load("run.json")
    if ch and land["fig3a"] and run:
        def ref(src):
            L_ = land[src]
            fr = run["fronts"][f"{src}, 17.5, k80"]
            return dict(k_c=1000 * 0.5 * sum(L_["k_c"]), start_barrier_k80=L_["nucleation"]["k80"]["barrier"],
                        start_barrier_k2100=L_["nucleation"]["k2100"]["barrier"],
                        junction_barrier=L_["both_directions"]["junction, soft to stiff (frozen front, all switched)"][0],
                        arrival_H_minus_frozen_p22=(L_["arrival"]["arrival"].get("22.0") or {}).get("H_minus_frozen"),
                        speed=fr["speed"], width=fr["width"], crossed=False)
        cols = [("paper's V (Fig. 3A)", ref("fig3a")), ("stated inputs (t 0.389 mm, plane stress)", ref("beam"))]
        for name, label in CHAIN_COLUMNS:
            if name in ch:
                c = ch[name]
                cols.append((label + (f", t = {c['inputs']['t']:.4f} mm" if CALIBRATED in label else ""), dict(
                    k_c=c["k_c"], start_barrier_k80=c["start_barrier_k80"], start_barrier_k2100=c["start_barrier_k2100"],
                    junction_barrier=c["junction_barrier"], arrival_H_minus_frozen_p22=c.get("arrival_H_minus_frozen_p22"),
                    speed=c["front_k80"]["speed"], width=c["front_k80"]["width"], crossed=c.get("junction_crossed"),
                    methods=(c.get("start_method_k80"), c.get("start_method_k2100")))))
        print("\nThe chain at d = 17.5 mm:")
        print("   quantity | " + " | ".join(n for n, _ in cols))
        for q, unit in (("k_c", "N/m"), ("start_barrier_k80", "mJ"), ("start_barrier_k2100", "mJ"),
                        ("junction_barrier", "mJ"), ("arrival_H_minus_frozen_p22", "mJ"), ("speed", "units/s"),
                        ("width", "units")):
            print(f"   {q} ({unit}) | " + " | ".join("-" if v.get(q) is None else f"{v[q]:.4g}" for _, v in cols))
        print("   junction crossed | " + " | ".join(str(v.get("crossed")) for _, v in cols))
        for n, v in cols[2:]:
            print(f"   start-barrier methods, {n}: {v['methods']}")
        p = cols[0][1]
        for n, v in cols[1:]:
            why = (f"thickness {CALIBRATED}; a comparison of shape" if CALIBRATED in n else
                   "beam model with stated or estimated inputs against the paper's V of Fig. 3A")
            for q, unit in (("k_c", "N/m"), ("start_barrier_k80", "mJ"), ("start_barrier_k2100", "mJ"),
                            ("junction_barrier", "mJ"), ("arrival_H_minus_frozen_p22", "mJ"), ("speed", "units/s"),
                            ("width", "units")):
                if v.get(q) is not None and p.get(q) is not None:
                    name_, detail = difference(f"chain, d = 17.5 mm, {q}, {n}", v[q], p[q], why, unit=unit)
                    print(f"   DIFF  {name_}: {detail}")
    # speeds in m/s over the range of the unit spacing (the speeds in units/s are those of run.py)
    if run:
        a = ESTIMATES["spacing"]
        print(f"\nSpeeds in m/s over the unit spacing a = {a[0]}, {a[1]}, {a[2]} mm (run.py uses 12.4 mm):")
        exp = {"speed_exp_17p5_k80": ("fig3a, 17.5, k80", 1.9, "about 1.9 m/s, SI p. 1 (experiment)"),
               "speed_exp_18p6_k80": ("fig3a, 18.5, k80", 3.4, "3.4 m/s, p. 9724 (experiment, 18.6 mm)"),
               "speed_exp_18p6_k2100": ("fig3a, 18.5, k2100", 18.0, "about 18 m/s, SI p. 1 (experiment, 18.6 mm)"),
               "speed_map_17p5_k2100": ("fig3a, 17.5, k2100", 16.6, "Fig. 3B, printed d axis (read)"),
               "speed_map_mirrored_17p5_k2100": ("fig3a, 17.5, k2100", 15.6, "Fig. 3B, mirrored d axis (read)")}
        for key, (fk, paper, src) in exp.items():
            v = run["fronts"][fk]["speed"]
            ms = [v * x / 1000 for x in a]
            inside = min(ms) <= paper <= max(ms)
            name_, detail = difference(f"{key} ({fk}): speed in m/s at a = {a[1]} mm", ms[1], paper,
                                       f"estimated unit spacing; over a = {a[0]}-{a[2]} mm: {ms[0]:.2f}-{ms[2]:.2f} m/s, "
                                       f"the paper's value {'lies inside' if inside else 'lies outside'}", src, unit="m/s")
            print(f"   DIFF  {name_}: {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--range", action="store_true")
    ap.add_argument("--implied", action="store_true", help="the thickness calibrated on Fig. 3A")
    ap.add_argument("--chain", nargs="?", const="t=low,t=high,implied t (plane stress),implied t (plane strain)",
                    help="comma-separated settings (default: the two ends of t and the two implied thicknesses)")
    ap.add_argument("--report", action="store_true", help="print the differences from the stored results")
    ap.add_argument("--keep", action="store_true", help="with --range: keep the stored settings, add missing ones")
    args = ap.parse_args()
    t0 = time.time()
    (HERE / "results").mkdir(exist_ok=True)
    if args.sensitivity:
        res = sensitivity()
        (HERE / "results" / "beam_inputs_sensitivity.json").write_text(json.dumps(
            {str(d): rows for d, rows in res.items()}, indent=1))
    if args.range:
        old = _load("beam_inputs_range.json") if args.keep else None
        res = potential_range(old)          # with --keep: stored settings kept, settings no longer used dropped
        (HERE / "results" / "beam_inputs_range.json").write_text(json.dumps(res, indent=1))
    if args.implied:
        res = implied_runs()
        (HERE / "results" / "beam_inputs_implied.json").write_text(json.dumps(res, indent=1))
    if args.chain:
        import re
        which = args.chain.split(",")
        res = chain_runs(which)
        tag = "_".join(re.sub(r"[^A-Za-z0-9]+", "-", w).strip("-") for w in which)
        (HERE / "results" / f"beam_inputs_chain_{tag}.json").write_text(json.dumps(res, indent=1))
    if args.report:
        report()
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
