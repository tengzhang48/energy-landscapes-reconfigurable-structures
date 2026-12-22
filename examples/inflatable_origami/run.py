"""Inflatable origami: the published geometry, and the energy landscape behind the measured pressure curves.

    python examples/inflatable_origami/run.py             # Part 1, model checks, Part 2 at kappa = 1e-6 (about 15 min)
    python examples/inflatable_origami/run.py --quick     # Part 1, model checks, Part 2 for III-C only (about 1.5 min)
    python examples/inflatable_origami/run.py --plot      # also the figures
    python examples/inflatable_origami/run.py --kappa 3e-6 --design III-C   # one parameter at a time (DEMO.md)

Melancon, Gorissen, Garcia-Mora, Hoberman, Bertoldi, Nature 592, 545 (2021).
Part 1 checks the closed-form geometry of SI section 1 against the printed
numbers and against values read from Figs. 1d and S11c-S13c. Part 2 builds an
elastic model of one closed unit (stiff facets, hinges that bend and stretch;
model.py) and computes its stable states, the transition state between flat
and expanded, the minimum energy path, the barriers, the pressure-volume curve
under volume control, and the pressures at which a state disappears under
pressure control. No stiffness is given in the paper: kappa = k_b/(k_s ||AB||^2)
(hinge bending against hinge stretching) and rho = k_f/(k_s ||AB||^2) (facets
against hinges) are ratios chosen here; the default kappa = 1e-6 is one value
inside the range where the model agrees with the paper's classification.

Energies in k_s ||AB||^3, pressures in k_s, volumes in ||AB||^3 (k_s in N/m^2: per unit hinge length and gap area).
Writes results/run_<tag>.json.
"""
from __future__ import annotations

import os

# 66 to 138 unknowns: threaded BLAS only adds overhead on a shared machine. Set before NumPy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import tomllib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import geometry as G  # noqa: E402
import landscape as LS  # noqa: E402
import model as M  # noqa: E402
import part1 as P1  # noqa: E402

from reconfig import gradient_error  # noqa: E402
from reconfig.checks import compare, difference  # noqa: E402

KAPPA, RHO, REST = 1e-6, 1e3, 0.0
EXPECTED = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
DESIGNS = {**G.paper_designs(), **G.boundary_designs(),
           # on the boundary log h = 0 at the printed alpha(1) = 43.6 deg, beside II-B* (45 deg, chosen here)
           "II-B43.6": G.on_inflation_boundary("II", 43.6),
           # a Design II with log h < 0 next to II-B* (alpha(1) = 45, beta(1) = 25, beta(2) from Eq. 37)
           "II-neg": G.make_design("II", 45.0, 25.0, name="II-neg")}


# --- model checks ----------------------------------------------------------------------------------------

def model_checks():
    from scipy.spatial.transform import Rotation as R
    out = {}
    # two facets sharing one hinge, for hand values
    X = np.array([[0, 0, 0], [1.5, 0, 0], [0.4, 1.0, 0], [0.7, -0.8, 0]], float)
    s = M.Surface(X, [(0, 1, 2), (1, 0, 3)], kappa=0.37, rho=1e3)
    prm = s.params()
    Y = s.facet_nodes(X)
    th = 0.3
    Yf = Y.copy()
    Yf[1] = Y[1] @ R.from_rotvec([th, 0, 0]).as_matrix().T            # fold facet 1 about the hinge
    out["hand_fold"] = (s.E(s.pack(Yf), prm), 0.5 * 0.37 * 1.5 * th ** 2)
    d = np.array([0.0, 0.02, -0.03])
    Yg = Y.copy()
    Yg[1] = Y[1] + d                                                     # uniform gap
    out["hand_gap"] = (s.E(s.pack(Yg), prm), 0.5 * 1.5 * d @ d)
    Yl = Y.copy()                                                        # gap growing linearly along the hinge
    q = Y[1, 0]                                                          # facet 1's copy of vertex 1 (the q end)
    Rz = R.from_rotvec([0, 0, 0.05]).as_matrix()
    Yl[1] = (Y[1] - q) @ Rz.T + q
    gap_p = Yl[1, 1] - Y[0, 0]
    out["hand_linear_gap"] = (s.E(s.pack(Yl), prm), 1.5 * gap_p @ gap_p / 6.0)
    # every design: compatible states, closed-form volume, rigid motions, derivatives
    rng = np.random.default_rng(1)
    for name in ("I-A", "II-B", "III-C"):
        u = M.Unit(DESIGNS[name], kappa=KAPPA, rho=RHO)
        prm = u.params(p=0.01)
        tf, td = u.terms(u.x_flat, prm), u.terms(u.x_dep, prm)
        d_ = u.design
        m, sg = d_.counts
        Vc_closed = m * (G.v_compatible(d_.a1, d_.b1) + sg * G.v_compatible(d_.a2, d_.b2, d_.AB2))
        x = u.x_dep + 0.01 * rng.standard_normal(u.n)
        Yx = u.unpack_np(x)
        Rm = R.random(random_state=3).as_matrix()
        Ym = Yx @ Rm.T + rng.standard_normal(3)
        L = u.landscape(prm)
        g = u.grad(x, prm)
        H = u.hess(x, prm)
        hstep = 1e-6
        Hfd = np.array([(u.grad(x + hstep * e, prm) - u.grad(x - hstep * e, prm)) / (2 * hstep)
                        for e in np.eye(u.n)[:12]])
        out[name] = dict(
            stretch_flat=float(tf[0] + tf[1]), stretch_dep=float(td[0] + td[1]),
            V_flat=float(tf[3]), V_dep=float(td[3]), V_dep_closed=float(Vc_closed),
            E_rigid=(u.energy_of_nodes(Yx, prm), u.energy_of_nodes(Ym, prm)),
            V_rigid=(u.volume_of_nodes(Yx), u.volume_of_nodes(Ym)),
            grad_error=gradient_error(L, x) / np.max(np.abs(g)),
            hess_error=float(np.max(np.abs(Hfd - H[:12])) / np.max(np.abs(H[:12]))),
            max_fold_change_deg=float(np.degrees(np.abs(u.fold_change_to_dep).max())),
            n_unknowns=u.n)
    return out


# --- Part 2 for one design ------------------------------------------------------------------------------

def landscape_of(name, kappa=KAPPA, rho=RHO, rest=REST, mep=True, n_path=116, curve=True):
    t0 = time.time()
    u = M.Unit(DESIGNS[name], kappa=kappa, rho=rho, rest=rest)
    prm = u.params()
    xf, xe, info = LS.states(u, prm)
    path = LS.volume_path(u, prm, n=n_path)
    zc = [(k, float(v / path["V_c"])) for k, _, v in LS.zero_crossings(path)]
    r = dict(name=name, kappa=kappa, rho=rho, rest=rest, states=info, V_c=path["V_c"], zero_crossings=zc,
             path=dict(V=path["V"], E=path["E"], p=path["p"], cidx=path["cidx"], ok=path["ok"]),
             path_all_converged=bool(path["ok"].all()), path_max_constrained_index=int(path["cidx"].max()),
             tilt=LS.tilt(path))
    if curve and r["tilt"]["bistable"]:
        # the curve of equilibria under pressure, followed by arc length: it passes folds of p and of V
        c = LS.curve_summary(LS.pressure_curve(u, prm))
        r["curve"] = c
        r["tilt"] = LS.tilt(path, c)
    xts, ti = LS.transition_state(u, prm, path)
    r["ts"] = ti
    if xts is not None and xe is not None:
        r["barrier_forward"] = ti["E"] - info["flat"]["E"]
        r["barrier_back"] = ti["E"] - info["expanded"]["E"]
        i_dn = [i for k, i, _ in LS.zero_crossings(path) if k == "down"][0]
        r["E_path_at_ts"] = float(np.interp(ti["V_on_path"], path["V"], path["E"]))
        r["ts_volume_path_E_gap"] = r["ts"]["E"] - float(path["E"][i_dn: i_dn + 2].max())
        r["flat_side_joined_by_volume_path"] = LS.joined_by_volume_path(path, ti["V"])
        if name == "III-C":
            # the deployment and folding pressures a second way: follow the minima of E - pV
            i0 = int(np.argmin(np.abs(path["V"] / path["V_c"] - 0.3)))
            fd = LS.follow_under_pressure(u, path["X"][i0], path["p"][i0], 1.1 * r["tilt"]["p_deploy"], steps=150)
            ff = LS.follow_under_pressure(u, xe, 0.0, 1.1 * r["tilt"]["p_fold"], steps=150)
            r["follow"] = dict(deploy=(fd["p_last_min"], fd["p_first_lost"]), fold=(ff["p_last_min"], ff["p_first_lost"]))
        pressures = np.concatenate([np.linspace(0.95 * r["tilt"]["p_fold"], 0.0, 7)[:-1],
                                    np.linspace(0.0, 0.95 * r["tilt"]["p_deploy"], 7)])
        r["barriers_under_pressure"] = LS.barrier_under_pressure(path, pressures).tolist()
        if mep and ti.get("found"):
            m = LS.minimum_energy_path(u, prm, xts)
            keep = np.unique(np.concatenate([np.linspace(0, len(m["s"]) - 1, 400).astype(int),
                                             [int(np.argmax(m["E"]))]]))    # 400 points for the record
            r["mep"] = dict(V=m["V"][keep], E=m["E"][keep], s=m["s"][keep], V_ends=m["V_ends"],
                            E_ends=m["E_ends"], ends_converged=m["ends_converged"], ends_relaxed=m["ends_relaxed"],
                            n_points=len(m["points"]), descent_points=m["descent_points"],
                            descent_ends=[dict(E=d["E"], V=d["V"] / path["V_c"]) for d in m["descent_ends"]],
                            E_max=float(m["E"].max()), V_at_E_max=float(m["V"][np.argmax(m["E"])]),
                            # where each end lies: distance to the flat and to the expanded minimum
                            end_distances=[[float(np.linalg.norm(m["points"][j] - xm)) for xm in (xf, xe)]
                                           for j in (0, -1)])
            # an end that the descent and its relaxation left short of a minimum: continue downhill (L-BFGS, Newton)
            fin = []
            for j, (xm, xo) in enumerate(((xf, xe), (xe, xf))):
                if not m["ends_relaxed"][j]:
                    f = LS.finish_downhill(u, prm, m["points"][0 if j == 0 else -1], xm, xo)
                    fin.append(dict(side=("flat", "expanded")[j], start=f["start"], end=f["end"],
                                    newton_converged=f["newton_converged"], lbfgs_iterations=f["lbfgs_iterations"],
                                    distance_to_minimum=f["distance_to_minimum"],
                                    distance_to_other_minimum=f["distance_to_other_minimum"]))
            r["mep"]["finished_downhill"] = fin
            r["_mep_points"] = m["points"]
            r["_mep_full"] = dict(V=m["V"], E=m["E"])
            r["_mep_flat_end"] = m["points"][0]
    r["_unit"], r["_xf"], r["_xe"], r["_xts"], r["_path_X"] = u, xf, xe, xts, path["X"]
    r["seconds"] = time.time() - t0
    return r


def run(quick=False, kappa=KAPPA, design=None):
    t0 = time.time()
    r = dict(kappa=kappa, rho=RHO, rest=REST)
    r["triangles"] = P1.triangles()
    r["designs"] = P1.designs()
    r["boundary_maxima"] = P1.boundary_maxima()
    r["model"] = model_checks()
    names = [design] if design else (["III-C"] if quick else ["III-C", "II-B", "II-B*", "II-B43.6", "I-A", "I-A*"])
    r["land"] = {n: landscape_of(n, kappa=kappa) for n in names}
    if "III-C" in r["land"] and not design:
        lr = r["land"]["III-C"]
        found, distinct = LS.random_minima(lr["_unit"], lr["_unit"].params(), seeds=(0, 1, 2, 3))
        r["random_minima_III-C"] = dict(found=found, distinct=distinct)
    r["seconds"] = time.time() - t0
    return r


# --- checks against the paper (PASS/FAIL, like for like) -----------------------------------------------

def _e(key):
    return EXPECTED[key]


def _cmp(name, got, key, **kw):
    s = _e(key)
    return compare(name, got, s["value"], s["tol"], s["basis"], s["from"], **kw)


def check(r):
    out = []
    t1, t2 = r["triangles"]["tri1"], r["triangles"]["tri2"]
    # Fig. 1d, read
    out.append(_cmp("w_c of triangle (30, 50) against Fig. 1d (read)", t1["w_c"], "fig1d_wc1"))
    out.append(_cmp("w at V_max of triangle (30, 50) against Fig. 1d (read)", t1["w_Vmax"], "fig1d_wVmax1"))
    out.append(_cmp("V_max of triangle (30, 50) against Fig. 1d (read)", t1["V_max"], "fig1d_Vmax1"))
    out.append(_cmp("Delta_max of triangle (30, 50) against Fig. 1d (read)", t1["D_max"], "fig1d_Dmax1"))
    out.append(_cmp("w_c of triangle (30, 33) against Fig. 1d (read)", t2["w_c"], "fig1d_wc2"))
    out.append(_cmp("V_max of triangle (30, 33) against Fig. 1d (read)", t2["V_max"], "fig1d_Vmax2"))
    # V_max and V_c: the paper's own closed forms (SI Eqs. 5, 14) against the curve maximum of Eq. 1
    out.append(compare("V_max of (30, 50): maximum of Eq. 1 against SI Eq. 14", t1["V_max"], t1["V_max_eq14"],
                       2e-9, "grid of 400,001 points in w (computed here)", "SI Eq. 14"))
    out.append(compare("V_c of (30, 50): Eq. 1 at w_c against SI Eq. 5", t1["V_c"], t1["V_c_eq5"],
                       1e-6, "grid spacing in w (computed here)", "SI Eq. 5"))
    # log h: the sign does not depend on the arc-length metric
    for key, t, ref in (("(30, 50)", t1, -1.46), ("(30, 33)", t2, 0.322)):
        lo, hi = np.log10(t["h_min_any_metric"]), np.log10(t["h_max_any_metric"])
        sign = np.sign(lo) if np.sign(lo) == np.sign(hi) else 0.0
        out.append(compare(f"sign of log h of triangle {key} for any axis scaling", sign, np.sign(ref), 0.0,
                           "a sign; the arc-length metric is not stated in the paper", "p. 546", percent=False))
    D = r["designs"]
    # Designs: printed Delta_max and beta(2)
    box = D["boxes"]
    out.append(_cmp("Delta_max/||AB|| of III-C (printed angles)", D["III-C"]["D_max"], "IIIC_Dmax"))
    out.append(_cmp("beta(2) of III-C from Eq. (40)", D["III-C"]["angles"][3], "IIIC_beta2", percent=False))
    out.append(_cmp("Delta_max/||AB|| of II-B (printed angles)", D["II-B"]["D_max"], "IIB_Dmax"))
    out.append(_cmp("beta(2) of II-B from Eq. (37)", D["II-B"]["angles"][3], "IIB_beta2", percent=False))
    out.append(_cmp("Delta_max/||AB|| of I-A on log h = 0 at alpha(1) = 22 deg", D["I-A*"]["D_max"], "IA_Dmax"))
    out.append(_cmp("beta(2) of I-A from Eq. (36)", D["I-A"]["angles"][3], "IA_beta2", percent=False))
    hb = box["II-B"]["h_any_scaling"]
    out.append(compare("II-B: log h = 0 (h = 1) within the rounding of the printed angles, any arc-length scaling",
                       0.0 if hb[0] <= 1.0 <= hb[1] else (min(abs(hb[0] - 1), abs(hb[1] - 1))), 0.0, 0.0,
                       f"distance of h = 1 from the range of h, [{hb[0]:.3f}, {hb[1]:.3f}], over the rounding box "
                       f"and every scaling of the Delta axis against the V axis", "SI p. 12", percent=False))
    hc = D["III-C"]
    out.append(compare("sign of log h of III-C for any axis scaling",
                       1.0 if hc["h_min_any_metric"] > 1 else (-1.0 if hc["h_max_any_metric"] < 1 else 0.0), 1.0,
                       0.0, "a sign; the arc-length metric is not stated in the paper", "SI p. 14", percent=False))
    # Figs. S11c-S13c, read: the volume of the expanded state
    out.append(_cmp("V_c of I-A on log h = 0 at alpha(1) = 22 deg against Fig. S11c (read)", D["I-A*"]["V_c"],
                    "S11c_Vc"))
    out.append(_cmp("V_c of II-B (printed angles) against Fig. S12c (read)", D["II-B"]["V_c"], "S12c_Vc"))
    out.append(_cmp("V_c of III-C against Fig. S13c (read)", D["III-C"]["V_c"], "S13c_Vc"))
    # model checks
    m = r["model"]
    for key, label in (("hand_fold", "fold of 0.3 rad: (k_b/2) L theta^2"), ("hand_gap", "uniform gap: k_s L |d|^2/2"),
                       ("hand_linear_gap", "gap growing linearly: k_s L |d_p|^2/6")):
        got, ref = m[key]
        out.append(compare(f"two facets, {label}", got, ref, 1e-12, "rounding (closed form)", "hand value",
                           relative=True))
    for name in ("I-A", "II-B", "III-C"):
        mm = m[name]
        out.append(compare(f"{name}: stretching energy at the expanded compatible state", mm["stretch_dep"], 0.0,
                           1e-20, "rounding (zero by construction)", "geometry of SI section 1", percent=False))
        out.append(compare(f"{name}: volume at the expanded state against SI Eqs. 5, 33, 38", mm["V_dep"],
                           mm["V_dep_closed"], 1e-12, "rounding (same volume, two computations)", "SI Eq. 5",
                           relative=True))
        out.append(compare(f"{name}: energy after a rigid motion", mm["E_rigid"][1], mm["E_rigid"][0], 1e-12,
                           "rounding (invariance)", "rigid motion", relative=True))
        out.append(compare(f"{name}: gradient against finite differences (relative)", mm["grad_error"], 0.0, 1e-6,
                           "central differences with step 1e-6", "finite differences", percent=False))
        out.append(compare(f"{name}: Hessian against differences of the gradient (relative)", mm["hess_error"], 0.0,
                           1e-6, "central differences with step 1e-6", "finite differences", percent=False))
    # Part 2, at every kappa: two stable states must be joined by a saddle, and it must be found
    for name, lr in r["land"].items():
        if "index" in lr["states"].get("expanded", {}):
            ts = lr["ts"]
            if ts.get("found"):
                detail = f"|grad| = {ts['grad_norm']:.1e}, index {ts['index']}, start: {ts['start']}"
            else:
                detail = "not found; " + "; ".join(f"from the {t['start']}: |grad| {t['grad_norm']:.1e}, index "
                                                   f"{t['index']}" for t in ts.get("tries", []))
            out.append(compare(f"{name} (kappa = {lr['kappa']:g}): transition state between the two stable states "
                               f"found (stationary, index 1)", 1.0 if ts.get("found") else 0.0, 1.0, 0.0, detail,
                               "definition of a transition state", percent=False))
    # Part 2: checks of this code at kappa = 1e-6 (the classification against the measurement is in differences())
    for name, lr in r["land"].items():
        if lr["kappa"] != KAPPA or lr["rho"] != RHO or lr["rest"] != REST:
            continue
        bist = lr["tilt"]["bistable"]
        if "follow" in lr:
            for which, label in (("deploy", "deployment pressure"), ("fold", "folding (suction) pressure")):
                lo, hi = lr["follow"][which]
                ref = lr["tilt"]["p_" + which]
                got = 0.5 * (lo + hi) if hi is not None else lo
                tol = (0.5 * abs(hi - lo) if hi is not None else abs(ref)) + 2e-3 * abs(ref)
                out.append(compare(f"{name}: {label} from following the minimum of E - pV, against the volume path",
                                   got, ref, tol, "half the pressure step of the follow, plus 0.2 % for the volume "
                                   "step of the path", "this code (two methods)", relative=False))
        key = f"reg_{name}"
        if key in EXPECTED and bist:
            s = EXPECTED[key]
            for q in ("barrier_forward", "barrier_back"):
                out.append(compare(f"{name}: {q.replace('_', ' ')} at kappa = 1e-6", lr[q], s[q], s["tol"],
                                   s["basis"], s["from"], relative=True))
    return out


def differences(r):
    """Comparisons reported without PASS or FAIL: not like for like (printed log h with an unstated metric, a
    model with free parameters against measurements, designs chosen here) or at the reading limit."""
    out = []
    t1, t2 = r["triangles"]["tri1"], r["triangles"]["tri2"]
    D = r["designs"]
    s = _e("fig1d_wVmax2")
    out.append(difference("w at V_max of triangle (30, 33) against Fig. 1d (read)", t2["w_Vmax"], s["value"],
                          s["differs"], s["from"]))
    # the classification: a model with two free inputs (kappa, rest) against the experiment
    for name, lr in r["land"].items():
        if lr["kappa"] != KAPPA or lr["rho"] != RHO or lr["rest"] != REST:
            continue
        meas = {"I-A": 0.0, "I-A*": 0.0, "II-B": 1.0, "II-B*": 1.0, "II-B43.6": 1.0, "III-C": 1.0}.get(name)
        if meas is None:                       # a design chosen here, with no measurement
            continue
        out.append(difference(f"{name}: negative pressure on the volume path (1 = yes) against the measurement",
                              float(lr["tilt"]["bistable"]), meas,
                              "kappa = 1e-6 and rest = 0 chosen inside the region of (kappa, rest) where the model "
                              "and the measurement agree (results/rest_map.json); a model with two free inputs",
                              "p. 548, Fig. 2j", percent=False))
    for label, got, key in (("log10 h of (30, 50)", t1["log10_h"], "logh_tri1"),
                            ("log10 h of (30, 33)", t2["log10_h"], "logh_tri2"),
                            ("log10 h of III-C", D["III-C"]["log10_h"], "logh_IIIC")):
        s = _e(key)
        out.append(difference(label, got, s["value"], s["differs"], s["from"]))
    s = _e("IIB_Dmax")
    out.append(difference("Delta_max/||AB|| of II-B* (on log h = 0 at alpha(1) = 45 deg)", D["II-B*"]["D_max"],
                          s["value"], "a design chosen here (SETUP.md, point 4), not the printed angles", s["from"]))
    s = _e("S12c_Vc")
    out.append(difference("V_c of II-B* against Fig. S12c (read)", D["II-B*"]["V_c"], s["value"],
                          "a design chosen here (SETUP.md, point 4), not the printed angles", s["from"]))
    if "II-B43.6" in D:                        # the boundary design at the printed alpha(1), beside II-B*
        s = _e("IIB_Dmax")
        out.append(difference("Delta_max/||AB|| of II-B43.6 (on log h = 0 at the printed alpha(1) = 43.6 deg)",
                              D["II-B43.6"]["D_max"], s["value"], "beta(1), beta(2) moved from the printed values "
                              "to put the design on log h = 0", s["from"]))
        s = _e("S12c_Vc")
        out.append(difference("V_c of II-B43.6 against Fig. S12c (read)", D["II-B43.6"]["V_c"], s["value"],
                              "beta(1), beta(2) moved from the printed values to put the design on log h = 0",
                              s["from"]))
    bm = r.get("boundary_maxima", {})
    if "I" in bm:
        s = _e("IA_Dmax")
        out.append(difference("largest Delta_max of Designs I on log h = 0 (two sectors), against I-A",
                              bm["I"]["D_max"], s["value"], f"the paper calls I-A the inflatable Design I with the "
                              f"highest Delta_max (p. 547); here the maximum is at angles {bm['I']['angles']}",
                              s["from"]))
    if "II" in bm:
        s = _e("IIB_Dmax")
        out.append(difference("largest Delta_max of Designs II on log h = 0 (two sectors), against II-B",
                              bm["II"]["D_max"], s["value"], f"maximum at angles {bm['II']['angles']}; the paper's "
                              f"random sample of 500,000 need not hit the maximum", s["from"]))
    lr = r["land"].get("III-C")
    if lr is not None and lr["tilt"]["bistable"]:
        V_dn = [v for k, v in lr["zero_crossings"] if k == "down"][0]
        V_up = [v for k, v in lr["zero_crossings"] if k == "up"][0]
        ratio_model = lr["tilt"]["p_deploy"] / abs(lr["tilt"]["p_fold"])
        meas = _e("fig2j_IIIC")
        out.append(difference("III-C: peak pressure / |lowest pressure|", ratio_model, meas["p_ratio"],
                              meas["differs"], meas["from"], percent=True))
        out.append(difference("III-C: volume where p falls through zero / volume of the expanded state",
                              V_dn / V_up, meas["V_ratio"], meas["differs"] + f"; with the curve under the two "
                              f"markers bridged the reading is {meas['V_ratio_bridged']}", meas["from"]))
        out.append(difference("III-C: barrier back / barrier forward", lr["barrier_back"] / lr["barrier_forward"],
                              meas["barrier_ratio"], meas["differs"] + f"; with the curve under the two markers "
                              f"bridged the reading is {meas['barrier_ratio_bridged']}", meas["from"]))
    for name in ("II-B", "II-B*"):
        lr = r["land"].get(name)
        if lr is not None and lr["tilt"]["bistable"]:
            meas = _e("fig2j_IIB")
            out.append(difference(f"{name}: peak pressure / |lowest pressure| against II-B",
                                  lr["tilt"]["p_deploy"] / abs(lr["tilt"]["p_fold"]), meas["p_ratio"],
                                  meas["differs"], meas["from"]))
            out.append(difference(f"{name}: barrier back / barrier forward against II-B",
                                  lr["barrier_back"] / lr["barrier_forward"], meas["barrier_ratio"],
                                  meas["differs"], meas["from"]))
    lr = r["land"].get("III-C")
    for name in ("II-B", "II-B*"):
        lr2 = r["land"].get(name)
        if lr is not None and lr2 is not None and lr["tilt"]["bistable"] and lr2["tilt"]["bistable"]:
            meas = _e("fig2j_ratio_IIIC_IIB")
            out.append(difference(f"lowest pressure of III-C / lowest pressure of {name} ({lr2['tilt']['p_fold_kind']})",
                                  lr["tilt"]["p_fold"] / lr2["tilt"]["p_fold"], meas["value"], meas["differs"],
                                  meas["from"]))
    return out


# --- output -----------------------------------------------------------------------------------------------

def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def save_states(r, path):
    """The flat, transition and expanded configurations of every design (a few kB), for the figures."""
    arrays = {}
    for name, lr in r["land"].items():
        for key in ("_xf", "_xts", "_xe"):
            if lr.get(key) is not None:
                arrays[f"{name}{key}"] = np.asarray(lr[key])
    np.savez_compressed(path, **arrays)


def summary_lines(r):
    lines = []
    for name, lr in r["land"].items():
        st = lr["states"]
        ex = st.get("expanded", {})
        line = (f"{name}: kappa={lr['kappa']:g}  flat E={st['flat']['E']:.3g}  expanded "
                + (f"E={ex['E']:.4g} V/Vc={ex['V'] / lr['V_c']:.4f}" if "index" in ex else "none")
                + f"  p=0 at V/Vc {[round(v, 4) for _, v in lr['zero_crossings']]}")
        if lr["ts"].get("found"):
            line += (f"  TS E={lr['ts']['E']:.4g} V/Vc={lr['ts']['V'] / lr['V_c']:.4f} index {lr['ts']['index']}"
                     f" lam1={lr['ts']['lam'][0]:.3g} |grad|={lr['ts']['grad_norm']:.1e}"
                     f"  barriers {lr.get('barrier_forward', float('nan')):.4g} / {lr.get('barrier_back', float('nan')):.4g}")
            if "mep" in lr:
                d = lr["mep"]["end_distances"]
                fin = {f["side"]: f["distance_to_minimum"] for f in lr["mep"].get("finished_downhill", [])}
                df = fin.get("flat", d[0][0])
                de = fin.get("expanded", d[1][1])
                line += f"  downhill ends {df:.1e} from the flat and {de:.1e} from the expanded minimum"
        elif lr["ts"].get("tries"):
            line += "  transition state not found (no barrier)"
        if lr["tilt"]["bistable"]:
            line += f"  p_deploy={lr['tilt']['p_deploy']:.4g} p_fold={lr['tilt']['p_fold']:.4g}"
        lines.append(line + f"  ({lr['seconds']:.0f} s)")
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--kappa", type=float, default=KAPPA, help="hinge bending / hinge stretching stiffness")
    ap.add_argument("--design", default=None, help="one of I-A, I-A*, II-B, II-B*, II-B43.6, II-neg, III-C")
    args = ap.parse_args()
    r = run(quick=args.quick, kappa=args.kappa, design=args.design)
    for line in summary_lines(r):
        print(line)
    print(f"run time {r['seconds']:.0f} s (wall time on a shared machine)")
    checks = check(r)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print("differences from the paper, reported without PASS or FAIL (not like for like):")
    for name, detail in differences(r):
        print(f"  {name}: {detail}")
    tag = ("quick" if args.quick else "default") + (f"_kappa{args.kappa:g}" if args.kappa != KAPPA else "") \
        + (f"_{args.design}" if args.design else "")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"run_{tag}.json").write_text(json.dumps(_json(r), indent=1))
    save_states(r, HERE / "results" / f"states_{tag}.npz")
    if args.plot:
        import plots
        plots.all_figures(json.loads((HERE / "results" / f"run_{tag}.json").read_text()), HERE,
                          HERE / "results" / f"states_{tag}.npz")
    # the last lines: how many check lines failed, and which; the exit code says whether any did. The three
    # lines for the printed II-B angles fail in every run (open differences from the paper, README Part 1).
    failed = [name for name, ok, _ in checks if not ok]
    print(f"{len(failed)} of {len(checks)} check lines failed" + (":" if failed else ""))
    for name in failed:
        print(f"  FAILED: {name}")
    sys.exit(1 if failed else 0)
