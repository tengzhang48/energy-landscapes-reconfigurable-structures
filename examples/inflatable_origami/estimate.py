"""Estimated inputs: what the paper does not give, estimated from its own text, photographs and curves.

    python examples/inflatable_origami/estimate.py            # inputs, mechanisms, kappa, rest (seconds)
    python examples/inflatable_origami/estimate.py --grid     # III-C barriers on a (kappa, rest) grid (~12 min)
    python examples/inflatable_origami/estimate.py --compare  # III-C and II-B at the estimates (~25 min)
    python examples/inflatable_origami/estimate.py --report   # tables from results/estimate_*.json

The inputs (low, best, high) and their evidence are listed in SETUP.md, "Estimated inputs". Material data:
Mylar A product information (DuPont Teijin Films), Ultimaker PLA technical data sheet v3.006, Smooth-On
Ecoflex Series technical bulletin. Paper data were measured on the pages rendered at 600 dpi (pixel counts in
SETUP.md). Units: SI unless stated; model energies are in k_s ||AB||^3 and pressures in k_s.
Every comparison with a measured value is a difference (reconfig.checks.difference): the inputs are estimated.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

INCH = 25.4e-3
LBH = ("low", "best", "high")

# --- evidence ------------------------------------------------------------------------------------------------
INPUTS = dict(
    t_film=(0.002 * INCH,) * 3,                    # polyester hinge film, 0.002 in (SI p. 19)
    E_film=(3.8e9, 3.95e9, 4.1e9),                 # Mylar A 50 um: 3800 MPa MD, 4100 MPa TD (ASTM D882)
    t_facet=(1.0e-3,) * 3,                         # two 0.5-mm PLA layers per face (SI p. 19)
    E_facet=(2.35e9, 2.75e9, 3.15e9),              # Ultimaker PLA: tensile 2346.5 MPa, flexural 3150 MPa
    t_coat=(0.5e-3, 0.75e-3, 1.0e-3),              # 0.5-mm silicone layer (SI p. 19), coated twice (SI p. 20)
    E_coat=(68.9e3, 93.5e3, 118e3),                # Ecoflex 00-30: 100 % modulus 10 psi; neo-Hookean 3*68.9/1.75
    w_gap=(1.41e-3, 1.69e-3, 1.97e-3),             # Fig. S17: gaps 10 / 12 / 14 px at 7.09 px/mm
    nu=(0.4,) * 3,                                 # Poisson's ratio of film and facets: typical value, source needed
    pin_clearance=((2.8e-3 - 2.65e-3) / 2,) * 3,   # socket 2.8 mm inside, pin 2.65 mm (SI p. 19): radial play
)
MEASURED = dict(                                   # Fig. S23c (III-C mean of three specimens), read at 600 dpi
    E_start=1.413e-3, E_peak=6.634e-3, E_min=0.006e-3, V_peak=7.11e-6, V_min=10.97e-6,
    barrier_forward=5.22e-3, barrier_back=6.63e-3, read=0.07e-3,
    V_expanded_fig2j=10.40e-6,                     # Fig. 2j, injected volume to the ascending zero (single curve)
)
OPENING_IIB = (0.38, 0.43, 0.48)                   # Fig. S19b: initial / deployed apex height, II-B with coat
VC_IIIC = 0.04754                                  # closed-form V_c of III-C in ||AB||^3


def size_IIIC(V0_fraction=(0.0, 0.0, 0.25)):
    """||AB|| of III-C from the injected volume to the expanded state (calibrated on that volume): low from
    Fig. 2j with a flat start, best from Fig. S23c with a flat start, high from Fig. S23c with V_0 = 0.25 V_c."""
    vols = (MEASURED["V_expanded_fig2j"], MEASURED["V_min"], MEASURED["V_min"])
    return tuple(float((v / ((1 - f) * VC_IIIC)) ** (1 / 3)) for v, f in zip(vols, V0_fraction))


def bilayer(E1, t1, E2, t2):
    """Bending stiffness per unit width (N m) of a film (E1, t1) with a coat (E2, t2) on one side, each layer's
    share taken about the common neutral axis."""
    z1, z2 = t1 / 2, t1 + t2 / 2
    zn = (E1 * t1 * z1 + E2 * t2 * z2) / (E1 * t1 + E2 * t2)
    D1 = E1 * (t1 ** 3 / 12 + t1 * (z1 - zn) ** 2)
    D2 = E2 * (t2 ** 3 / 12 + t2 * (z2 - zn) ** 2)
    return D1, D2


def derived():
    """Hinge bending (k_b), the rest angle set by the fabrication, k_s of two independent mechanisms, kappa."""
    I = INPUTS
    out = {}
    AB = size_IIIC()
    for j, k in enumerate(LBH):
        # the low / high hinge bending: the material ends that give the smallest / largest D
        jf, jc, jt = (0, 0, 0) if k == "low" else ((2, 2, 2) if k == "high" else (1, 1, 1))
        D1, D2 = bilayer(I["E_film"][jf], I["t_film"][0], I["E_coat"][jc], I["t_coat"][jt])
        w = I["w_gap"][{"low": 2, "best": 1, "high": 0}[k]]          # a wider gap gives a softer hinge
        D = D1 + D2
        ks_film = I["E_film"][j] * I["t_film"][0] / I["w_gap"][1]
        ks_coat = I["E_coat"][j] * I["t_coat"][j] / I["w_gap"][1]
        out[k] = dict(D_film=D1, D_coat=D2, D=D, k_b=D / w, ks_film=ks_film, ks_coat=ks_coat)
    # kappa = k_b / (k_s ||AB||^2): best from the best values, low / high from the ends that make it smallest /
    # largest (soft hinge bending with stiff k_s and a large unit, and the reverse)
    for ks in ("ks_film", "ks_coat"):
        out[ks.replace("ks", "kappa")] = (out["low"]["k_b"] / (out["high"][ks] * AB[2] ** 2),
                                          out["best"]["k_b"] / (out["best"][ks] * AB[1] ** 2),
                                          out["high"]["k_b"] / (out["low"][ks] * AB[0] ** 2))
    # the rest angle: the coat is cured deployed (rest 1), the film joined flat (rest 0); the hinge's rest is
    # the coat's share of the bending stiffness. Extremes of the material ranges:
    shares = []
    for E1 in I["E_film"]:
        for E2 in I["E_coat"]:
            for t2 in I["t_coat"]:
                D1, D2 = bilayer(E1, I["t_film"][0], E2, t2)
                shares.append(D2 / (D1 + D2))
    D1, D2 = bilayer(I["E_film"][1], I["t_film"][0], I["E_coat"][1], I["t_coat"][1])
    out["rest_fabrication"] = (min(shares), D2 / (D1 + D2), max(shares))
    out["AB_IIIC"] = AB
    return out


def gap_field(name="III-C"):
    """Gaps at the hinges of the stored transition state (run.py, kappa = 1e-6): per hinge the length, the mean
    gap across the hinge and along it (in ||AB|| units) and the integrals of the squared components."""
    import model as M
    import run as R
    st = np.load(HERE / "results" / "states_default.npz")
    u = M.Unit(R.DESIGNS[name], kappa=1e-6, rho=1e3)
    Y = u.unpack_np(st[f"{name}_xts"])
    rows = []
    for (f, fp, fq, g, gp, gq, p, q), L in zip(u.hinges, u.L0h):
        e = (Y[f, fq] - Y[f, fp]) + (Y[g, gq] - Y[g, gp])
        e = e / np.linalg.norm(e)
        dp, dq = Y[f, fp] - Y[g, gp], Y[f, fq] - Y[g, gq]
        par = lambda d: (d @ e) * e  # noqa: E731
        integ = lambda a, b: L / 3 * (a @ a + a @ b + b @ b)  # noqa: E731
        pp, pq = par(dp), par(dq)
        rows.append(dict(L=L, along=integ(pp, pq), across=integ(dp - pp, dq - pq),
                         mean_across=0.5 * (np.linalg.norm(dp - pp) + np.linalg.norm(dq - pq)),
                         max_gap=max(np.linalg.norm(dp), np.linalg.norm(dq))))
    return rows


def mechanisms(AB):
    """Energy (J) to take up the transition-state gaps of III-C in each way the prototype has, at ||AB||."""
    I = INPUTS
    rows = gap_field()
    across = sum(r["across"] for r in rows) * AB ** 3          # integral of |gap|^2 ds in m^3
    along = sum(r["along"] for r in rows) * AB ** 3
    out = {}
    for j, k in enumerate(LBH):
        w = I["w_gap"][1]
        G = I["E_film"][j] / (2 * (1 + I["nu"][0]))
        Dp = I["E_facet"][j] * I["t_facet"][0] ** 3 / (12 * (1 - I["nu"][0] ** 2))
        D1, D2 = bilayer(I["E_film"][j], I["t_film"][0], I["E_coat"][j], I["t_coat"][j])
        out[k] = dict(
            film_stretch=0.5 * I["E_film"][j] * I["t_film"][0] / w * across,
            film_shear=0.5 * G * I["t_film"][0] / w * along,
            coat_stretch=0.5 * I["E_coat"][j] * I["t_coat"][j] / w * (across + along),
            # a facet bowing out of its plane shortens its edge by the gap: energy ~ pi^2 D g / (2 L) per edge
            facet_bending=sum(np.pi ** 2 * Dp * r["mean_across"] * AB / (2 * r["L"] * AB) for r in rows),
            # the hinge strip bowing across the gap (closing gaps only): pi^2 D_h L g / w^2
            strip_bowing=sum(np.pi ** 2 * (D1 + D2) * r["L"] * AB * r["mean_across"] * AB / w ** 2 for r in rows),
        )
    gaps = np.array([r["max_gap"] for r in rows]) * AB
    out["gaps_mm"] = dict(max=float(gaps.max() * 1e3), median=float(np.median(gaps) * 1e3),
                          slack_per_hinge=2 * I["pin_clearance"][0] * 1e3)
    return out


# --- model runs ----------------------------------------------------------------------------------------------
GRID_KAPPA = (3e-6, 1e-5, 2e-5, 3e-5, 4.5e-5)


def barrier_grid():
    """Forward barrier, back barrier and states of III-C on the (kappa, rest) grid used to calibrate k_s."""
    import run as R
    d = derived()
    out = []
    for rest in d["rest_fabrication"]:
        for kappa in GRID_KAPPA:
            t0 = time.time()
            lr = R.landscape_of("III-C", kappa=kappa, rest=rest, mep=False, curve=False)
            out.append(dict(rest=rest, kappa=kappa, found=bool(lr["ts"].get("found")),
                            barrier_forward=lr.get("barrier_forward"), barrier_back=lr.get("barrier_back"),
                            expanded="index" in lr["states"].get("expanded", {}), seconds=time.time() - t0))
            print(out[-1], flush=True)
    (HERE / "results" / "estimate_grid.json").write_text(json.dumps(R._json(out), indent=1))
    return out


def calibrate(grid, d):
    """k_s from the measured forward barrier: B_f(kappa, rest) k_s ||AB||^3 = 5.22 mJ with kappa = k_b /
    (k_s ||AB||^2), i.e. kappa = k_b ||AB|| B_f(kappa, rest) / 5.22 mJ, solved along the grid (log-linear in
    kappa); None where the model has no expanded state or the equation no root below the loss of that state."""
    AB = d["AB_IIIC"][1]
    out = {}
    for rest in sorted({g["rest"] for g in grid}):
        rows = sorted((g for g in grid if g["rest"] == rest and g["found"]), key=lambda g: g["kappa"])
        res = {}
        for k in LBH:
            c = d[k]["k_b"] * AB / MEASURED["barrier_forward"]
            sol = None
            for a, b in zip(rows[:-1], rows[1:]):
                fa = a["kappa"] - c * a["barrier_forward"]
                fb = b["kappa"] - c * b["barrier_forward"]
                if fa <= 0 <= fb or fb <= 0 <= fa:
                    t = fa / (fa - fb)
                    kap = float(np.exp((1 - t) * np.log(a["kappa"]) + t * np.log(b["kappa"])))
                    Bf = (1 - t) * a["barrier_forward"] + t * b["barrier_forward"]
                    sol = dict(kappa=kap, k_s=d[k]["k_b"] / (kap * AB ** 2), B_f=Bf)
                    break
            res[k] = sol if sol is not None else dict(note="no root: kappa < c B_f(kappa) wherever the expanded "
                                                        "state exists, i.e. the model's forward barrier exceeds the "
                                                        "measured one" if rows else "no expanded state",
                                                      smallest_gap=min((r["kappa"] - c * r["barrier_forward"]
                                                                        for r in rows), default=None))
        out[f"{rest:.4f}"] = res
    return out


def rest_from_photo(d):
    """The opening of the initial state (Fig. S19b) as V/V_c of II-B* moved kinematically to that apex height,
    and the rest values at which the model's flat-side minimum has that volume (results/rest_map.json, at the
    kappa values of the two k_s versions)."""
    import geometry as G
    import run as R
    import rest_map as RM
    des = R.DESIGNS["II-B*"]
    w, V, _ = G.design_curve(des, 20001)
    Vc = np.interp(des.w_c, w, V)
    vfrac = [float(np.interp(f * des.w_c, w, V) / Vc) for f in OPENING_IIB]
    rm = json.loads((HERE / "results" / "rest_map.json").read_text())
    out = dict(V_over_Vc=vfrac)
    for label, kap in (("kappa film", d["kappa_film"][1]), ("kappa 1e-6", 1e-6), ("kappa 1e-5", 1e-5)):
        curve = []
        for e in RM.entries(rm, "II-B*"):
            rows = np.array(e["flat_rows"])
            if rows[-1, 0] < kap:                       # the flat-side minimum is lost below this kappa
                curve.append((e["rest"], None))
                continue
            curve.append((e["rest"], float(np.interp(np.log(kap), np.log(rows[:, 0]), rows[:, 2]))))
        rests = []
        for vf in vfrac:
            r = None
            pts = [(a, b) for a, b in curve if b is not None]
            for (r0, v0), (r1, v1) in zip(pts[:-1], pts[1:]):
                if (v0 - vf) * (v1 - vf) <= 0 and v1 != v0:
                    r = r0 + (vf - v0) * (r1 - r0) / (v1 - v0)
                    break
            rests.append(r)
        out[label] = dict(kappa=kap, flat_side_V_over_Vc=curve, rest=rests)
    return out


def compare_runs(points):
    """III-C and the three II-B designs at the given (kappa, rest) points: the quantities compared before."""
    import run as R
    out = []
    for lab, kappa, rest, designs in points:
        for name in designs:
            t0 = time.time()
            lr = R.landscape_of(name, kappa=kappa, rest=rest, mep=False, curve=name.startswith("II-B"))
            ti = lr["tilt"]
            zc = lr["zero_crossings"]
            rec = dict(point=lab, design=name, kappa=kappa, rest=rest, found=bool(lr["ts"].get("found")),
                       expanded="index" in lr["states"].get("expanded", {}),
                       barrier_forward=lr.get("barrier_forward"), barrier_back=lr.get("barrier_back"),
                       p_deploy=ti.get("p_deploy"), p_fold=ti.get("p_fold"), zero_crossings=zc,
                       V_flat=lr["states"]["flat"]["V"] / lr["V_c"], seconds=time.time() - t0)
            out.append(rec)
            print(rec, flush=True)
    return out


def main(argv):
    import run as R
    d = derived()
    if "--grid" in argv:
        barrier_grid()
        return
    if "--compare" in argv:
        rf, kf = d["rest_fabrication"], d["kappa_film"]
        which = argv[argv.index("--compare") + 1] if len(argv) > argv.index("--compare") + 1 else "film"
        if which == "film":
            pts = [("film k_s, best", kf[1], rf[1], ("III-C", "II-B", "II-B*", "II-B43.6")),
                   ("film k_s, kappa low, rest low", kf[0], rf[0], ("III-C",)),
                   ("film k_s, kappa high, rest high", kf[2], rf[2], ("III-C",)),
                   ("film k_s, kappa best, rest low", kf[1], rf[0], ("III-C",)),
                   ("film k_s, kappa best, rest high", kf[1], rf[2], ("III-C",))]
        else:
            # III-C at every calibrated point; a II-B design only where the map gives it two stable states there
            import rest_map as RM
            rm = json.loads((HERE / "results" / "rest_map.json").read_text())
            cal = calibrate(json.loads((HERE / "results" / "estimate_grid.json").read_text()), d)
            pts = []
            for rest in rf:
                for k in LBH:
                    c = cal[f"{rest:.4f}"][k]
                    if "kappa" not in c:
                        continue
                    designs = ["III-C"]
                    if k == "best":
                        for nm in ("II-B", "II-B*", "II-B43.6"):
                            e = min(RM.entries(rm, nm), key=lambda e: abs(e["rest"] - rest))
                            if RM.classify(e, c["kappa"]) == "two":
                                designs.append(nm)
                    pts.append((f"calibrated k_s ({k} k_b), rest {rest:.2f}", c["kappa"], rest, tuple(designs)))
        out = compare_runs(pts)
        (HERE / "results" / f"estimate_compare_{which}.json").write_text(json.dumps(R._json(out), indent=1))
        return
    AB = d["AB_IIIC"]
    mech = mechanisms(AB[1])
    res = dict(inputs=INPUTS, measured=MEASURED, derived=d, mechanisms=mech, rest_photo=rest_from_photo(d))
    gp = HERE / "results" / "estimate_grid.json"
    if gp.exists():
        res["calibration"] = calibrate(json.loads(gp.read_text()), d)
    res["compare"] = []
    for which in ("film", "calibrated"):
        cp = HERE / "results" / f"estimate_compare_{which}.json"
        if cp.exists():
            res["compare"] += json.loads(cp.read_text())
    (HERE / "results" / "estimate.json").write_text(json.dumps(R._json(res), indent=1))
    report(res)


FIG2J = dict(barrier_ratio="1.80-1.88", V_ratio="0.59-0.62", p_ratio="0.336", lowest_ratio="5.8",
             forward="3.9-4.1 (lobe)", back="7.3-7.4 (lobe)", peak="0.96", lowest="-2.85")
FIGS23 = dict(barrier_ratio="1.27", V_ratio="0.64", p_ratio="0.43", lowest_ratio="3.5",
              forward="5.22", back="6.63", peak="1.17", lowest="-2.71")


def _quantities(r):
    """Model quantities of one run, with volumes counted from the flat-side state (the model's start)."""
    zc = r["zero_crossings"]
    downs = [v for k, v in zc if k == "down"]
    if not r["found"] or not downs:
        return None
    ups = [v for k, v in zc if k == "up" and v > downs[0]]
    V0 = r["V_flat"]
    return dict(barrier_ratio=r["barrier_back"] / r["barrier_forward"],
                V_ratio=(downs[0] - V0) / (ups[0] - V0) if ups else None,
                p_ratio=r["p_deploy"] / abs(r["p_fold"]))


def tables(res):
    """Markdown tables for the README: III-C at the estimates against the measurements, and physical units."""
    d = res["derived"]
    AB = d["AB_IIIC"][1]
    runs = res.get("compare", [])
    pts = {}
    for r in runs:
        pts.setdefault(r["point"], {})[r["design"]] = r
    cal = res.get("calibration", {})
    ks_by_kappa = [(v[k]["kappa"], v[k]["k_s"]) for v in cal.values() for k in LBH if "k_s" in v[k]]
    groups = [("k_s calibrated, best k_b (range over k_b), rest 0.50",
               [p for p in pts if p.startswith("calibrated") and "best" in p],
               [p for p in pts if p.startswith("calibrated")]),
              ("k_s of the film, best (range over kappa and rest)", [p for p in pts if p == "film k_s, best"],
               [p for p in pts if p.startswith("film")])]
    lines = ["| Quantity (III-C) | Fig. 2j | Fig. S23c | " + " | ".join(g[0] for g in groups) + " |",
             "|---|---|---|" + "---|" * len(groups)]
    for key, label in (("barrier_ratio", "barrier back / barrier forward"),
                       ("V_ratio", "volume at the descending zero / at the expanded state, from the start"),
                       ("p_ratio", "peak pressure / |lowest pressure|")):
        cells = []
        for _, best, rng in groups:
            vb = [_quantities(pts[p]["III-C"]) for p in best if "III-C" in pts[p]]
            vr = [_quantities(pts[p]["III-C"]) for p in rng if "III-C" in pts[p]]
            vb = [q[key] for q in vb if q and q[key] is not None]
            vr = [q[key] for q in vr if q and q[key] is not None]
            cells.append(f"{vb[0]:.2f} ({min(vr):.2f}-{max(vr):.2f})" if vb else "—")
        lines.append(f"| {label} | {FIG2J[key]} | {FIGS23[key]} | " + " | ".join(cells) + " |")
    # lowest pressure of III-C over II-B at the points where both were run
    cells = []
    for _, best, _ in groups:
        txt = "—"
        for p in best:
            if "III-C" in pts[p]:
                parts = [f"{nm} {pts[p]['III-C']['p_fold'] / pts[p][nm]['p_fold']:.2f}" for nm in ("II-B", "II-B*", "II-B43.6")
                         if nm in pts[p] and pts[p][nm].get("p_fold")]
                txt = ", ".join(parts) if parts else "II-B: one stable state there"
        cells.append(txt)
    lines.append(f"| lowest pressure III-C / lowest pressure II-B | {FIG2J['lowest_ratio']} | {FIGS23['lowest_ratio']} | "
                 + " | ".join(cells) + " |")
    out = "\n".join(lines)
    # physical units
    ul = ["| Quantity (III-C) | Fig. 2j | Fig. S23c | " + " | ".join(g[0] for g in groups) + " |",
          "|---|---|---|" + "---|" * len(groups)]
    def phys(p, key):
        r = pts[p]["III-C"]
        # the calibrated k_s of that point; for the film points the film's best k_s (the range then shows kappa
        # and rest only)
        ks = d["best"]["ks_film"]
        if p.startswith("calibrated"):
            ks = min(ks_by_kappa, key=lambda kv: abs(np.log(kv[0] / r["kappa"])))[1]
        if key in ("barrier_forward", "barrier_back"):
            return r[key] * ks * AB ** 3 * 1e3 if r[key] is not None else None
        return r[key] * ks * 1e-3 if r[key] is not None else None
    for key, label, unit in (("barrier_forward", "barrier forward", "mJ"), ("barrier_back", "barrier back", "mJ"),
                             ("p_deploy", "peak pressure (deployment)", "kPa"), ("p_fold", "lowest pressure", "kPa")):
        cells = []
        for _, best, rng in groups:
            vb = [phys(p, key) for p in best if "III-C" in pts[p]]
            vr = [phys(p, key) for p in rng if "III-C" in pts[p]]
            vb = [v for v in vb if v is not None]
            vr = [v for v in vr if v is not None]
            cells.append(f"{vb[0]:.3g} ({min(vr):.3g} to {max(vr):.3g})" if vb else "—")
        fk = {"barrier_forward": "forward", "barrier_back": "back", "p_deploy": "peak", "p_fold": "lowest"}[key]
        ul.append(f"| {label} ({unit}) | {FIG2J[fk]} | {FIGS23[fk]} | " + " | ".join(cells) + " |")
    return out, "\n".join(ul)


def differences(res):
    """The comparisons with the measured curves at the best estimates, as reconfig.checks.difference lines."""
    from reconfig.checks import difference
    d = res["derived"]
    AB = d["AB_IIIC"][1]
    runs = {(r["point"], r["design"]): r for r in res.get("compare", [])}
    cal = [(v["best"]["kappa"], v["best"]["k_s"]) for v in res.get("calibration", {}).values() if "k_s" in v["best"]]
    out = []
    why = "inputs estimated from the paper's materials and photographs (README, Estimated inputs)"
    for label, key, ks in (("calibrated k_s", "calibrated k_s (best k_b), rest 0.50", cal[0][1] if cal else None),
                           ("film k_s", "film k_s, best", d["best"]["ks_film"])):
        r = runs.get((key, "III-C"))
        if r is None or ks is None:
            continue
        q = _quantities(r)
        why_k = why + ("; k_s calibrated on the forward barrier of Fig. S23c" if label.startswith("cal") else "")
        out.append(difference(f"III-C, {label}: barrier back / forward", q["barrier_ratio"], 6.63 / 5.22, why_k,
                              "Fig. S23c (read)", percent=False))
        out.append(difference(f"III-C, {label}: descending zero / expanded state, volumes from the start", q["V_ratio"],
                              0.64, why_k, "Fig. S23c (read)", percent=False))
        out.append(difference(f"III-C, {label}: peak / |lowest| pressure", q["p_ratio"], 1.17 / 2.71, why_k,
                              "Fig. S23c (read)", percent=False))
        out.append(difference(f"III-C, {label}: barrier back", r["barrier_back"] * ks * AB ** 3 * 1e3, 6.63, why_k,
                              "Fig. S23c (read)", unit="mJ"))
        out.append(difference(f"III-C, {label}: peak pressure", r["p_deploy"] * ks * 1e-3, 1.17, why_k,
                              "Fig. S23c (read)", unit="kPa"))
        out.append(difference(f"III-C, {label}: lowest pressure", r["p_fold"] * ks * 1e-3, -2.71, why_k,
                              "Fig. S23c (read)", unit="kPa"))
    return out


def report(res):
    d, m = res["derived"], res["mechanisms"]
    print("||AB|| of III-C (mm):", [round(1e3 * a, 1) for a in d["AB_IIIC"]])
    for k in LBH:
        x = d[k]
        print(f"{k}: D = {x['D']:.3e} N m (film {x['D_film']:.2e}, coat {x['D_coat']:.2e}); k_b = {x['k_b']:.4f} N; "
              f"k_s film {x['ks_film']:.3e}, coat {x['ks_coat']:.3e} N/m^2")
    print("kappa with the film k_s:", ["%.3e" % v for v in d["kappa_film"]], "; with the coat k_s:",
          ["%.3e" % v for v in d["kappa_coat"]])
    print("rest from the fabrication (coat share of D):", [round(r, 3) for r in d["rest_fabrication"]])
    print("gaps at the transition state of III-C (mm):", m["gaps_mm"])
    for k in LBH:
        print(f"mechanism energies, {k} (mJ):", {a: round(1e3 * b, 2) for a, b in m[k].items()})
    print("measured barriers (mJ): forward", 1e3 * MEASURED["barrier_forward"], "back", 1e3 * MEASURED["barrier_back"])
    rp = res["rest_photo"]
    print("photo: initial-state V/Vc (II-B*, kinematic):", [round(v, 3) for v in rp["V_over_Vc"]])
    for key in ("kappa film", "kappa 1e-6", "kappa 1e-5"):
        print(f"  rest from the photo at {key} ({rp[key]['kappa']:.2e}):", rp[key]["rest"])
    if "calibration" in res:
        for rest, v in res["calibration"].items():
            print("calibrated, rest", rest, v)
    if res.get("compare"):
        t1, t2 = tables(res)
        print(t1)
        print(t2)
        print("differences (no PASS or FAIL: the inputs are estimated):")
        for name, detail in differences(res):
            print(f"  {name}: {detail}")


if __name__ == "__main__":
    main(sys.argv[1:])
