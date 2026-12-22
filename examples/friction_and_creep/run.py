"""Friction and creep in the landscape picture: two small models, with checks against the papers.

    python examples/friction_and_creep/run.py                      # both parts and all checks (about 40 s, one core)
    python examples/friction_and_creep/run.py --plot               # also creep.png, friction.png, demo.png
    python examples/friction_and_creep/run.py --set Tind=3         # one release of the truss (Part A), other hold time
    python examples/friction_and_creep/run.py --set lam=0.26       # ... other stiffness of the viscoelastic element
    python examples/friction_and_creep/run.py --set mu=0.3         # one push of the strip (Part B), other friction

Part A (creep): M. Gomez, D. E. Moulton, D. Vella, J. Mech. Phys. Solids 124, 781 (2019), arXiv:1807.05978, a Mises
truss with a viscoelastic vertical element (Section 2-3). Part B (static friction): T. G. Sano, T. Yamaguchi,
H. Wada, Phys. Rev. Lett. 118, 178001 (2017), arXiv:1609.00886, an elastica pushed onto a table with Coulomb friction
at its tip. Page and equation numbers are those of the arXiv versions.

Comparisons with the papers' numbers for the same model and inputs go through reconfig.checks.compare (PASS or FAIL
within the stated tolerance); the others through reconfig.checks.difference (no verdict). The run ends with the
number of failed lines and a non-zero exit code if any line failed. Writes results/run.json.
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import creep_truss as C  # noqa: E402
import frictional_strip as S  # noqa: E402
from reconfig import Landscape, classify  # noqa: E402
from reconfig.checks import compare, difference  # noqa: E402

N_SHOOT = 200                      # RK4 steps of the shooting (converged to 1e-9; checked against 400 below)
CREEP_BASE = dict(lam=0.2502, beta=0.5, Xind=1.5, Tind=6.0, De=100.0)     # the case drawn in the figures
STRIP_BASE = dict(mu=0.25, eps=0.2)


def exp():
    return tomllib.loads((HERE / "expected.toml").read_text())["expected"]


# ================================================================================================================
# Part A: creep
# ================================================================================================================

def frozen_summary(tr, V):
    """Stationary points of U(.; V) with their kind and Hessian index, and the barriers between the two wells."""
    nat, sad, inv = tr.wells(V)
    out = dict(V=V, points=[dict(X=s["X"], U=s["U"], kind=s["kind"], index=s["index"]) for s in tr.stationary(V)])
    if sad is not None and inv is not None and nat is not None:
        out["barrier_inverted_to_natural"] = sad["U"] - inv["U"]
        out["barrier_natural_to_inverted"] = sad["U"] - nat["U"]
    return out


def creep_case(lam, beta, Xind, Tind, De):
    """One hold and release: the frozen landscape at the start of the hold, at release and at the fold; the verdict of
    each criterion; the full ODE; the creep-to-fold time."""
    tr = C.Truss(lam, beta, De)
    V0 = tr.V_after_hold(Xind, Tind)
    r = dict(params=dict(lam=lam, beta=beta, Xind=Xind, Tind=Tind, De=De), V0=V0)
    r["start_of_hold"] = frozen_summary(tr, 0.0)
    r["release"] = frozen_summary(tr, V0)
    nat, sad, inv = tr.wells(V0)
    r["U_release"] = float(tr.energy(Xind, V0))
    r["F_ind"] = tr.F_ind(Xind, Tind)
    r["stays_energy"] = bool(inv is not None and (sad is None or (Xind > sad["X"] and
                                                                  (Xind <= inv["X"] or r["U_release"] < sad["U"]))))
    r["V_fold"] = tr.V_fold()
    if r["V_fold"] is not None and np.isfinite(r["V_fold"]):
        r["at_fold"] = frozen_summary(tr, r["V_fold"])
    r["relaxed_bistable"] = lam < C.LAMBDA_FOLD
    r["creep_to_fold"] = C.creep_time_to_fold(tr, inv["X"]) if (r["stays_energy"] and inv is not None) else None
    sol, ts = C.release_energy_form(tr, Xind, Tind, 300.0)
    r["T_snap"] = ts
    r["crit"] = dict(naive_eq6=C.tcrit_naive(lam, beta), **C.landscape_criteria(tr, Xind))
    return r


def part_a():
    e = exp()
    r = {}
    t0 = time.time()
    # Step 1: model checks
    tr = C.Truss(0.2501, 0.5, 10.0)
    sa, tsa = C.release_energy_form(tr, 1.5, 5.0, 12.0, dense=True)
    sb, tsb = C.release_paper_form(tr, 1.5, 5.0, 12.0, dense=True)
    T = np.linspace(0.0, min(tsa, tsb) - 1e-6, 4001)
    r["ode_forms_max_dX"] = float(np.max(np.abs(sa.sol(T)[0] - sb.sol(T)[0])))
    r["ode_forms_tsnap"] = (tsa, tsb)
    r["F_ind"] = [(tr.F_ind(x, t), tr.F_ind_paper(x, t)) for x, t in ((1.5, 5.0), (1.7, 2.0), (1.3, 0.5))]
    # fold of the frozen landscape: closed form against bisection on the existence of the inverted minimum
    tr2 = C.Truss(0.24, 0.5)
    Vnum = C._bisect_V(lambda V: tr2.wells(V)[2] is not None, 0.0, 2.0)
    r["V_fold"] = (Vnum, tr2.V_fold())
    # fold of the relaxed truss: bisection on lambda for the inverted minimum of the relaxed energy (V = X)
    def relaxed_inverted(lam):
        rts = np.roots([1.0, -3.0, 2.0 + lam])          # Feq(X; lam)/X = X^2 - 3X + 2 + lam
        return bool(np.all(np.abs(rts.imag) < 1e-12))
    a, b = 0.2, 0.3
    for _ in range(80):
        m = 0.5 * (a + b)
        a, b = (m, b) if relaxed_inverted(m) else (a, m)
    r["lambda_fold"] = 0.5 * (a + b)
    r["X_fold"] = float(np.mean(np.roots([1.0, -3.0, 2.0 + r["lambda_fold"]]).real))
    # RK4 (used for the maps) against DOP853
    lams = np.array([0.2, 0.2501, 0.252])
    Ts = np.array([1.3, 3.9, 4.5])
    rk = C.first_crossing_rk4(lams, 0.5, 100.0, 1.5, Ts, 3.0)
    dp = [C.release_energy_form(C.Truss(l, 0.5, 100.0), 1.5, t, 3.0)[1] for l, t in zip(lams, Ts)]
    r["rk4_vs_dop853"] = list(zip(rk.tolist(), dp))
    # Step 2/3: criteria at release against the full ODE
    lam_list = np.array([0.15, 0.20, 0.24, 0.25, 0.252, 0.255])
    rows = []
    for lam in lam_list:
        trl = C.Truss(lam, 0.5)
        rows.append(dict(lam=float(lam), naive_eq6=C.tcrit_naive(lam, 0.5), eq22=C.tcrit_eq22(lam, 0.5, 1.5),
                         **C.landscape_criteria(trl, 1.5)))
    for De in (10.0, 100.0, 1000.0):
        b = C.boundary_full_ode(lam_list, 0.5, De, 1.5)
        for row, v in zip(rows, b):
            row[f"full_De{int(De)}"] = float(v)
    r["criteria"] = rows
    # other indentation depths: Eq. (21) (Xind = 1.3) and Eq. (22) (Xind = 1.7) against the energy criterion
    r["criteria_13"] = [(lam, C.tcrit_eq21(lam, 0.5, 1.3), C.landscape_criteria(C.Truss(lam, 0.5), 1.3)["energy"])
                        for lam in (0.15, 0.18, 0.2)]
    r["criteria_17"] = [(lam, C.tcrit_eq22(lam, 0.5, 1.7), C.landscape_criteria(C.Truss(lam, 0.5), 1.7)["energy"])
                        for lam in (0.15, 0.2, 0.26)]
    # like for like with Fig. 5a: the full-ODE boundary at the read columns
    fig5 = [e["fig5a_edge_0p1507"], e["fig5a_edge_0p2007"], e["fig5a_edge_0p2400"]]
    b = C.boundary_full_ode(np.array([f["lam"] for f in fig5]), 0.5, 100.0, 1.5)
    r["fig5a"] = [(f["lam"], float(v)) for f, v in zip(fig5, b)]
    r["boundary_at_fold"] = float(C.boundary_full_ode(np.array([0.25]), 0.5, 100.0, 1.5)[0])
    # like for like with Fig. 9: snap times of the full ODE at the read eps
    r["fig9"] = {}
    for key, v in e.items():
        if key.startswith("fig9"):
            eps = 10 ** v["log10_eps"]
            r["fig9"][key] = C.release_energy_form(C.Truss(0.25 + eps, 0.5, 100.0), v["Xind"], v["Tind"], 900.0)[1]
    # delay: full ODE, creep-to-fold on the frozen landscape, Eq. (27) / (E.1)
    delays = []
    for Xind, Tind in ((1.5, 5.0), (1.5, 10.0), (1.7, 10.0)):
        for eps in (1e-6, 1e-5, 1e-4, 1e-3):
            trd = C.Truss(0.25 + eps, 0.5, 100.0)
            V0 = trd.V_after_hold(Xind, Tind)
            inv = trd.wells(V0)[2]
            tq = C.creep_time_to_fold(trd, inv["X"]) if inv is not None else math.nan
            ts = C.release_energy_form(trd, Xind, Tind, 900.0)[1]
            asym = C.tsnap_eq27(eps, 0.5, Tind) if Xind == 1.5 else C.tsnap_E1(eps, 0.5)
            delays.append(dict(Xind=Xind, Tind=Tind, eps=eps, full=ts, creep_to_fold=tq, asymptotic=asym))
    r["delays"] = delays
    # Appendix A: extent of the pseudo-bistable band (beta = 0.5 and 0.3), from the full ODE at De = 100
    band = {}
    for beta in (0.5, 0.3):
        lams_b = 0.25 + np.linspace(1e-5, 8e-3 if beta == 0.5 else 2e-3, 41)
        b10 = C.boundary_full_ode(lams_b, beta, 100.0, 1.5)
        inside = np.isfinite(b10)
        band[beta] = dict(eps_max=float(lams_b[inside].max() - 0.25) if inside.any() else math.nan,
                          tind_min=float(np.nanmin(b10)) if inside.any() else math.nan)
    r["band"] = band
    r["base"] = creep_case(**CREEP_BASE)
    r["seconds"] = time.time() - t0
    return r


def checks_a(r):
    e = exp()
    out = []
    out.append(compare("A1 release: the paper's Eq. (8) integrated as printed against the energy form, max |dX| "
                       "over the trajectory (De 10, lambda 0.2501, Tind 5)", r["ode_forms_max_dX"], 0.0, 1e-7,
                       "two transcriptions of one model integrated with DOP853 at tolerance 1e-10", "Eqs. 3, 5, 8, 9",
                       percent=False))
    for (x, t), (got, ref) in zip(((1.5, 5.0), (1.7, 2.0), (1.3, 0.5)), r["F_ind"]):
        out.append(compare(f"A1 force before release from the energy, Xind {x}, Tind {t}, against Eq. (7)", got, ref,
                           1e-12, "an identity; floating point", "Eq. 7, p. 11", percent=False))
    out.append(compare("A1 fold of the frozen landscape (lambda 0.24): bisection on V against c V = Feq(X+; Lambda)",
                       r["V_fold"][0], r["V_fold"][1], 1e-9, "bisection tolerance", "X+ from p. 18"))
    s = e["lambda_fold"]
    out.append(compare("A1 lambda where the relaxed truss loses its inverted state (bisection)", r["lambda_fold"],
                       s["value"], s["tol"], s["basis"], s["source"]))
    s = e["X_fold"]
    out.append(compare("A1 displacement at that fold", r["X_fold"], s["value"], s["tol"], s["basis"], s["source"]))
    for (rk, dp), (l, t) in zip(r["rk4_vs_dop853"], ((0.2, 1.3), (0.2501, 3.9), (0.252, 4.5))):
        out.append(compare(f"A1 snap time, vectorised RK4 (step 0.02/De) against DOP853, lambda {l}, Tind {t}", rk, dp,
                           1e-5, "time step of the RK4 used for the maps", "this code", relative=True))
    for row in r["criteria"]:
        if np.isfinite(row["eq22"]):
            out.append(compare(f"A2 hold time to stay, energy at release below the saddle of the frozen landscape, "
                               f"against Eq. (22), lambda {row['lam']}", row["energy"], row["eq22"], 1e-8,
                               "bisection on V to 1e-12 of Xind", "Eq. 22, p. 20; Eq. C.4, p. 43"))
    for lam, eq21, en in r["criteria_13"]:
        out.append(compare(f"A2 the same at Xind 1.3, against Eq. (21) (Find < 0), lambda {lam}", en, eq21, 1e-8,
                           "bisection on V", "Eq. 21, p. 20"))
    for lam, eq22, en in r["criteria_17"]:
        if np.isfinite(eq22) and np.isfinite(en):
            out.append(compare(f"A2 the same at Xind 1.7, against Eq. (22), lambda {lam}", en, eq22, 1e-8,
                               "bisection on V", "Eq. 22, p. 20"))
    s = e["tcrit_near_fold"]
    out.append(compare("A3 full ODE (De 100): hold time above which the truss does not snap at once, lambda = 0.25",
                       r["boundary_at_fold"], s["value"], s["tol"], s["basis"], s["source"]))
    for (lam, got), key in zip(r["fig5a"], ("fig5a_edge_0p1507", "fig5a_edge_0p2007", "fig5a_edge_0p2400")):
        s = e[key]
        out.append(compare(f"A3 full ODE (De 100): no-snap boundary at lambda {lam} against Fig. 5a (read)", got,
                           s["value"], s["tol"], s["basis"], s["source"]))
    for key, got in r["fig9"].items():
        s = e[key]
        out.append(compare(f"A3 full ODE (De 100): snap time, Xind {s['Xind']}, Tind {s['Tind']}, eps 10^{s['log10_eps']}"
                           f" against Fig. 9 (read)", got, s["value"], s["tol"], s["basis"], s["source"], relative=True))
    return out


def differences_a(r):
    e = exp()
    out = []
    for d in r["delays"]:
        if d["eps"] in (1e-6, 1e-4):
            which = "Eq. (27)" if d["Xind"] == 1.5 else "Eq. (E.1)"
            out.append(difference(f"A delay: {which} against the full ODE, Xind {d['Xind']}, Tind {d['Tind']}, eps "
                                  f"{d['eps']:g}", d["asymptotic"], d["full"],
                                  "leading-order asymptotics; the paper states an O(1) error (p. 23)", "full ODE"))
    for row in r["criteria"]:
        if row["lam"] in (0.2, 0.24):
            out.append(difference(f"A naive criterion Eq. (6) (effective stiffness at release) against the full ODE, "
                                  f"lambda {row['lam']}", row["naive_eq6"], row["full_De100"],
                                  "Eq. (6) ignores inertia after release (the paper's point, p. 12)", "full ODE De 100"))
            out.append(difference(f"A 'inverted minimum exists at release' (C.5) against the full ODE, lambda "
                                  f"{row['lam']}", row["exists"], row["full_De100"],
                                  "existence of the well ignores the energy at release", "full ODE De 100"))
    for beta, key_e, key_t in ((0.5, "band_eps_beta05", "band_tind_beta05"), (0.3, "band_eps_beta03",
                                                                                "band_tind_beta03")):
        s = e[key_e]
        out.append(difference(f"A widest pseudo-bistable band lambda - 1/4 (Tind <= 10), beta {beta}",
                              r["band"][beta]["eps_max"], s["value"], s["differs"], s["source"]))
        s = e[key_t]
        out.append(difference(f"A shortest hold that gives pseudo-bistability, beta {beta}", r["band"][beta]["tind_min"],
                              s["value"], s["differs"], s["source"]))
    return out


# ================================================================================================================
# Part B: static friction
# ================================================================================================================

def part_b(mu_demo=None, eps_demo=None):
    e = exp()
    r = {}
    t0 = time.time()
    mu_demo = STRIP_BASE["mu"] if mu_demo is None else mu_demo
    eps_demo = STRIP_BASE["eps"] if eps_demo is None else eps_demo
    # the pinned (P) state along the push, its force ratio fx/fy and the strain where the tip angle reaches -90 deg
    grid = list(np.round(np.arange(0.01, 0.3301, 0.01), 4))
    br = S.pinned_branch(grid, n=N_SHOOT)
    r["pinned"] = [dict(eps=b["eps"], ratio=b["ratio"], fx=b["fx"], fy=b["fy"], theta_tip=b["theta_tip"])
                   for b in br]
    r["_branch"] = br
    # areal contact: secant on theta_tip(eps) + pi/2 from the last two branch points
    (e1, t1, p1), (e2, t2, p2) = [(b["eps"], b["theta_tip"], b["p"]) for b in br[-2:]]
    for _ in range(8):
        e3 = e2 - (t2 + math.pi / 2) * (e2 - e1) / (t2 - t1)
        p3, ok = S.solve_pinned(e3, 0.0, p2, N_SHOOT)
        t3 = S.end_state(p3, N_SHOOT)["theta_tip"]
        e1, t1, p1, e2, t2, p2 = e2, t2, p2, e3, t3, p3
        if abs(t3 + math.pi / 2) < 1e-10:
            break
    r["eps_areal"], r["mu_c_areal"] = float(e2), float(p2[1] / p2[2])
    # small-strain limit (the paper's linear theory)
    b6 = S.pinned_branch([1e-6], n=N_SHOOT)[0]
    r["sqrt_fy_small"] = math.sqrt(b6["fy"])
    r["mu_coef_small"] = b6["ratio"] / math.sqrt(1e-6)
    # convergence of the shooting: n = 200 against 400 at eps = 0.2
    b20 = next(b for b in br if abs(b["eps"] - 0.2) < 1e-9)
    p400, _ = S.solve_pinned(0.2, 0.0, b20["p"], 400)
    r["conv_ratio"] = (b20["ratio"], float(p400[1] / p400[2]))
    # exact mu_c at the read eps of the paper's solid curve and at the experiments
    by_eps = {round(b["eps"], 4): b for b in br}
    r["mu_c_at"] = {k: by_eps[k]["ratio"] for k in (0.05, 0.1, 0.25, 0.3)}
    for eps in (0.14, 0.19):
        r["mu_c_at"][eps] = by_eps[eps]["ratio"]
    # frictionless equilibrium: shooting against Euler's cantilever (elliptic integrals)
    r["free"] = {}
    for eps in (0.05, 0.2, 0.4):
        cf = S.cantilever_closed_form(eps)
        p, xi0, ok = S.solve_free(eps, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]), N_SHOOT)
        r["free"][eps] = dict(fy=float(p[2]), xi0=float(xi0), fy_cf=cf["fy"], xi0_cf=-cf["xi0"], ok=ok, p=p,
                              E=S.end_state(p, N_SHOOT)["E"])
    # the reduced landscape E(xi) at eps_demo along the branch through the pinned state
    pin = S.pinned_branch(list(np.linspace(0.01, eps_demo, max(3, int(eps_demo / 0.01) + 1))), n=N_SHOOT)[-1]
    cf = S.cantilever_closed_form(eps_demo)
    pf, xi0, okf = S.solve_free(eps_demo, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]),
                                N_SHOOT)
    r["free_demo_fy"] = float(pf[2])
    # beyond the frictionless position the normal force falls to zero: there the tip lifts off and E(xi) ends
    xi_lift, p_lift = S.lift_off(eps_demo, pf, xi0, N_SHOOT)
    xs_out = [xi0 + (xi_lift - xi0) * f for f in (0.95, 0.8, 0.6, 0.4, 0.2)]
    xs_neg = [xi0 * f for f in np.arange(0.05, 0.951, 0.05)] + [xi0 * 0.9925]
    xs_pos = [abs(xi0) * f for f in np.arange(0.05, 0.551, 0.05)]
    branch = (S.tip_branch(eps_demo, pf, xs_out, N_SHOOT)
              + [dict(xi=xi0, p=pf, fx=0.0, fy=float(pf[2]), theta_tip=S.end_state(pf, N_SHOOT)["theta_tip"],
                      E=S.end_state(pf, N_SHOOT)["E"])]
              + S.tip_branch(eps_demo, pin["p"], xs_neg, N_SHOOT)[::-1]
              + [dict(xi=0.0, p=pin["p"], fx=pin["fx"], fy=pin["fy"], theta_tip=pin["theta_tip"],
                      E=S.end_state(pin["p"], N_SHOOT)["E"])]
              + S.tip_branch(eps_demo, pin["p"], xs_pos, N_SHOOT))
    r["reduced"] = dict(eps=eps_demo, xi0=float(xi0), E0=float(S.end_state(pf, N_SHOOT)["E"]),
                        xi_lift=float(xi_lift), E_lift=float(S.end_state(p_lift, N_SHOOT)["E"]),
                        xi=[b["xi"] for b in branch], E=[b["E"] for b in branch], fx=[b["fx"] for b in branch],
                        fy=[b["fy"] for b in branch], theta_tip=[b["theta_tip"] for b in branch])
    r["_reduced_p"] = [b["p"] for b in branch]
    r["_free_p"] = pf
    # the second (S-shaped) mode without friction: a maximum of E on this branch
    k2 = 1.5 * math.pi
    p2, xi2, ok2 = S.solve_free(eps_demo, np.array([0.8 * k2, 0.0, k2 ** 2 * 1.05]), N_SHOOT)
    r["second_mode"] = dict(xi=float(xi2), fy=float(p2[2]), E=S.end_state(p2, N_SHOOT)["E"], ok=ok2)
    # dE/dxi = fx (virtual work) by central differences at three tip positions
    r["dEdxi"] = []
    for xi in (-0.1, -0.3, 0.1):
        q, _ = S.solve_pinned(eps_demo, xi, pin["p"], N_SHOOT)
        qp, _ = S.solve_pinned(eps_demo, xi + 1e-4, q, N_SHOOT)
        qm, _ = S.solve_pinned(eps_demo, xi - 1e-4, q, N_SHOOT)
        dE = (S.end_state(qp, N_SHOOT)["E"] - S.end_state(qm, N_SHOOT)["E"]) / 2e-4
        r["dEdxi"].append((xi, float(dE), float(q[1])))
    # the next frictionless modes (shooting) and their Hessian indices on the chain at two resolutions
    r["modes"] = {}
    for m in (3, 4):
        pm, xim, okm = S.frictionless_mode(eps_demo, m, N_SHOOT)
        row = dict(xi=float(xim), E=S.end_state(pm, N_SHOOT)["E"], fy=float(pm[2]), ok=okm)
        for Nc in (200, 400):
            ch = S.Chain(Nc, eps_demo)
            phm, okc = ch.newton(ch.from_shooting(pm, N_SHOOT))
            row[f"index_{Nc}"] = classify(Landscape(ch.energy, ch.grad, ch.hess), phm, tol=1e-6).index if okc else None
        r["modes"][m] = row
    # the two downhill runs from the S-shaped saddle (chain of 100 links)
    chd = S.Chain(100, eps_demo)
    Ld = Landscape(chd.energy, chd.grad, chd.hess)
    phs, oks = chd.newton(chd.from_shooting(p2, N_SHOOT))
    r["downhill"] = []
    for phi, okd in S.downhill_from_saddle(chd, phs):
        cdl = classify(Ld, phi, tol=1e-6)
        r["downhill"].append(dict(xi=float(chd.h * np.sum(np.sin(phi))), E=float(chd.energy(phi)), index=cdl.index,
                                  ok=bool(okd and oks)))
    # Hessian indices from a discrete chain (independent of the shooting): two resolutions
    r["chain"] = {}
    for Nc in (100, 200):
        ch = S.Chain(Nc, eps_demo)
        L = Landscape(ch.energy, ch.grad, ch.hess)
        ph1, ok1 = ch.newton(ch.from_shooting(pf, N_SHOOT))
        c1 = classify(L, ph1, tol=1e-6)
        ph2, ok2c = ch.newton(ch.from_shooting(p2, N_SHOOT))
        c2 = classify(L, ph2, tol=1e-6)
        chp = S.Chain(Nc, eps_demo, xi=0.0)
        Lp = Landscape(chp.energy, chp.grad, chp.hess)
        php, okp = chp.newton(chp.from_shooting(pin["p"], N_SHOOT))
        cp = classify(Lp, php, tol=1e-6)
        fxp, fyp = chp.tip_force(php)
        r["chain"][Nc] = dict(free_ok=ok1, free_index=c1.index, free_kind=c1.kind, free_fy=abs(ch.tip_force(ph1)[1]),
                              second_ok=ok2c, second_index=c2.index, second_kind=c2.kind,
                              pinned_ok=okp, pinned_index=cp.index, pinned_kind=cp.kind, pinned_ratio=abs(fxp / fyp),
                              pinned_grad_x_free=float(np.max(np.abs(ch.grad(php)))))
    # first slip under a slow push, for the paper's mu = 0.2 (Fig. 4c), 0.225 (Fig. 3a) and the demo mu
    r["slip"] = {}
    for mu in sorted({0.2, 0.225, mu_demo}):
        fs = S.first_slip(mu, br, n=N_SHOOT)
        r["slip"][mu] = None if fs is None else dict(
            eps_slip=fs["eps_slip"], xi_stop=fs["xi_stop"], ok=fs["ok"], max_ratio=fs["max_ratio"],
            xi_max_ratio=fs["xi_max_ratio"], fy_before=float(fs["p_before"][2]), fx_before=float(fs["p_before"][1]),
            fy_after=float(fs["p_stop"][2]), fx_after=float(abs(fs["p_stop"][1])))
        if fs is not None and mu == mu_demo:
            r["_slip_p"] = fs["p_stop"]
        if fs is not None and mu == 0.225:
            # the paper's Fig. 3a: the last pinned point (eps 0.175) and the first slipped point (eps 0.2)
            b17 = next(b for b in br if abs(b["eps"] - 0.17) < 1e-9)
            p175, _ = S.solve_pinned(0.175, 0.0, b17["p"], N_SHOOT)
            xi2, p02, ok02 = S.pull_back(0.225, fs["eps_slip"], 0.2, fs["xi_stop"], fs["p_stop"], n=N_SHOOT)
            r["fig3a"] = dict(fy_pinned_0p175=float(p175[2]), fx_pinned_0p175=float(p175[1]),
                              fy_slipped_0p2=float(p02[2]), fx_slipped_0p2=float(abs(p02[1])), xi_0p2=float(xi2),
                              ok=bool(ok02))
    # history: at (eps_demo, mu_demo) a monotone push holds the pinned shape (if mu_c < mu); a push just past the
    # slip strain and back to eps_demo leaves the tip near the frictionless position
    sd = r["slip"].get(mu_demo)
    r["history"] = None
    if sd is not None and sd["eps_slip"] > eps_demo:
        xi_b, p_b, okb = S.pull_back(mu_demo, sd["eps_slip"], eps_demo, sd["xi_stop"], r["_slip_p"], n=N_SHOOT)
        r["history"] = dict(push_xi=0.0, push_ratio=pin["ratio"], pull_xi=float(xi_b),
                            pull_ratio=float(abs(p_b[1]) / p_b[2]), pull_fy=float(p_b[2]), ok=okb)
        r["_pull_p"] = p_b
    # the held set at eps_demo: tip positions with |fx| <= mu fy and fy > 0. Around the frictionless position the
    # edges are found by bisection (the band is narrow); elsewhere the computed grid gives the intervals
    X = np.array(r["reduced"]["xi"]); FY = np.array(r["reduced"]["fy"])
    R = np.abs(np.array(r["reduced"]["fx"])) / np.where(FY > 0, FY, np.nan)
    order = np.argsort(X)
    far = (np.abs(X[order]) < 0.9 * abs(xi0))
    r["held"], r["band_near_min"] = {}, {}
    for mu in sorted({0.2, mu_demo, 0.4}):
        inner, outer = S.band_edges(eps_demo, mu, pf, xi0, xi_lift, N_SHOOT)
        r["band_near_min"][mu] = (float(min(inner, outer)), float(max(inner, outer)))
        grid_iv = S.intervals(X[order][far], (R[order][far] <= mu))
        r["held"][mu] = sorted([r["band_near_min"][mu]] + [(float(a), float(b)) for a, b in grid_iv])
    r["max_ratio_on_slip_path"] = float(np.nanmax(R[(X < 0) & (X > xi0)]))
    r["seconds"] = time.time() - t0
    return r


def checks_b(r):
    e = exp()
    out = []
    a, b = r["conv_ratio"]
    out.append(compare("B1 pinned force ratio at eps 0.2, 200 against 400 RK4 steps of the shooting", a, b, 1e-8,
                       "discretisation of the shooting", "this code", relative=True))
    for eps, f in r["free"].items():
        out.append(compare(f"B1 no friction, eps {eps}: fy by shooting against Euler's cantilever (elliptic integrals)",
                           f["fy"], f["fy_cf"], 1e-7, "shooting and Newton tolerances", "closed form", relative=True))
        out.append(compare(f"B1 no friction, eps {eps}: tip position by shooting against the closed form", f["xi0"],
                           f["xi0_cf"], 1e-7, "shooting and Newton tolerances", "closed form", percent=False))
    for xi, dE, fx in r["dEdxi"]:
        out.append(compare(f"B1 slope of the reduced energy dE/dxi against fx at xi {xi} (virtual work)", dE, fx, 1e-5,
                           "central difference with step 1e-4", "this code", relative=True))
    for Nc, c in r["chain"].items():
        out.append((f"B1 chain of {Nc} links (independent of the shooting): frictionless bent shape is a minimum "
                    f"(index 0), the S-shaped second mode an index-1 saddle, the pinned shape with its tip held a "
                    f"minimum (index 0)",
                    bool(c["free_ok"] and c["second_ok"] and c["pinned_ok"] and c["free_index"] == 0
                         and c["second_index"] == 1 and c["pinned_index"] == 0),
                    f"Newton converged {c['free_ok']}/{c['second_ok']}/{c['pinned_ok']}; indices {c['free_index']}, "
                    f"{c['second_index']}, {c['pinned_index']}; with the tip free the pinned shape has gradient "
                    f"{c['pinned_grad_x_free']:.3g} (not an equilibrium)"))
        out.append(compare(f"B1 chain of {Nc} links: fy of the frictionless shape against the shooting",
                           c["free_fy"], r["free_demo_fy"], 2.1 / Nc, "first-order convergence of the chain, "
                           "measured once at 40 and 80 links (2.6 % and 1.3 %); twice that rate", "this code",
                           relative=True))
    md = r["modes"]
    out.append(("B1 no friction, modes 3 and 4 (shooting): Hessian index 2 and 3 on the chain at 200 and 400 links",
                bool(md[3]["ok"] and md[4]["ok"] and md[3]["index_200"] == md[3]["index_400"] == 2
                     and md[4]["index_200"] == md[4]["index_400"] == 3),
                f"mode 3: xi {md[3]['xi']:+.4f}, E {md[3]['E']:.4f}, indices {md[3]['index_200']}/{md[3]['index_400']}; "
                f"mode 4: xi {md[4]['xi']:+.4f}, E {md[4]['E']:.4f}, indices {md[4]['index_200']}/{md[4]['index_400']}"))
    xi0 = abs(r["reduced"]["xi0"])
    for d in r["downhill"]:
        out.append(compare(f"B1 downhill run from the S-shaped saddle (chain of 100 links) ends at the bent shape on the "
                           f"{'right' if d['xi'] > 0 else 'left'} (index {d['index']}): tip position against the "
                           f"shooting", d["xi"], math.copysign(xi0, d["xi"]), 2.1 / 100 * xi0,
                           "first-order convergence of the chain (twice the rate measured at 40 and 80 links)",
                           "shooting, no friction", percent=False))
    s = e["sqrt_fy_small_strain"]
    out.append(compare("B2 pinned strip at eps = 1e-6: sqrt(fy)", r["sqrt_fy_small"], s["value"], s["tol"], s["basis"],
                       s["source"]))
    s = e["mu_c_coefficient"]
    out.append(compare("B2 pinned strip at eps = 1e-6: (fx/fy)/sqrt(eps)", r["mu_coef_small"], s["value"], s["tol"],
                       s["basis"], s["source"]))
    for eps in (0.05, 0.1, 0.25, 0.3):
        s = e[f"exact_curve_{str(eps).replace('.', 'p')}"]
        out.append(compare(f"B2 exact elastica: slip threshold fx/fy of the pinned state at eps {eps} against the "
                           "solid curve of Fig. 2 (read)", r["mu_c_at"][eps], s["value"], s["tol"], s["basis"],
                           s["source"]))
    s = e["curve_end_eps"]
    out.append(compare("B2 strain where the pinned tip angle reaches 90 deg against the end of the solid curve of "
                       "Fig. 2 (read)", r["eps_areal"], s["value"], s["tol"], s["basis"], s["source"]))
    s = e["curve_end_mu"]
    out.append(compare("B2 slip threshold there against the end of the solid curve (read)", r["mu_c_areal"],
                       s["value"], s["tol"], s["basis"], s["source"]))
    return out


def differences_b(r):
    e = exp()
    out = []
    s = e["eps_max_semicircle"]
    out.append(difference("B strain at which areal contact begins against the semicircle estimate 1 - 2/pi",
                          r["eps_areal"], s["value"], s["differs"], s["source"]))
    for eps, key in ((0.14, "experiment_0p14"), (0.19, "experiment_0p19")):
        s = e[key]
        out.append(difference(f"B slip threshold fx/fy at eps {eps} against the experiment marked in Fig. 2",
                              r["mu_c_at"][eps], s["value"], s["differs"], s["source"]))
    for key in sorted(k for k in e if k.startswith("sim_pcs_mu")):
        s = e[key]
        mu = s["mu"]
        fs = S.first_slip(mu, r["_branch"], n=N_SHOOT) if mu not in r["slip"] else None
        eps_s = r["slip"][mu]["eps_slip"] if mu in r["slip"] else fs["eps_slip"]
        out.append(difference(f"B pinned-to-slipped strain at mu {mu} against Fig. 2 (simulations, read: last pinned "
                              f"{s['last_P']}, first slipped {s['first_S']})", eps_s, s["value"], s["differs"],
                              s["source"]))
    s = e["sim_p_ps"]
    out.append(difference("B end of the pinned state at large mu against Fig. 2 (simulations, read: last pinned 0.325, "
                          "first partially slipped 0.350)", r["eps_areal"], s["value"], s["differs"], s["source"]))
    s = e["sim_ps_cs"]
    out.append(difference("B friction coefficient separating partial from complete slip at large strain, against Fig. 2 "
                          "(simulations, read: between 0.30 and 0.35)", r["mu_c_areal"], s["value"], s["differs"],
                          s["source"]))
    f3 = r.get("fig3a")
    if f3:
        for key, got, what in (("fig3a_fy_pinned", f3["fy_pinned_0p175"], "fy at eps 0.175 (pinned)"),
                               ("fig3a_fx_pinned", f3["fx_pinned_0p175"], "fx at eps 0.175 (pinned)"),
                               ("fig3a_fy_slipped", f3["fy_slipped_0p2"], "fy at eps 0.2 (after the slip)"),
                               ("fig3a_fx_slipped", f3["fx_slipped_0p2"], "fx at eps 0.2 (after the slip)")):
            s = e[key]
            out.append(difference(f"B force on the tip, mu 0.225, {what}, against Fig. 3a (simulation, read)", got,
                                  s["value"], s["differs"], s["source"]))
    s = e["fig4c_xend"]
    out.append(difference("B tip position after the first slip at mu 0.2 (x_end/L) against Fig. 4c (read)",
                          abs(r["slip"][0.2]["xi_stop"]), s["value"], s["differs"], s["source"]))
    s = e["fig4c_eps"]
    out.append(difference("B strain of the first slip at mu 0.2 against Fig. 4c (read)", r["slip"][0.2]["eps_slip"],
                          s["value"], s["differs"], s["source"]))
    return out


# ================================================================================================================
# single cases (DEMO.md: one parameter changed from the command line)
# ================================================================================================================

def describe_creep(c):
    p = c["params"]
    lines = [f"truss: lambda {p['lam']}, beta {p['beta']}, Xind {p['Xind']}, Tind {p['Tind']}, De {p['De']}"]
    for name, key in (("start of the hold (V = 0)", "start_of_hold"), (f"release (V = {c['V0']:.4f})", "release"),
                      (f"fold of the frozen landscape (V = {c.get('V_fold') or float('nan'):.4f})", "at_fold")):
        if key in c:
            pts = ", ".join(f"{q['kind']} X {q['X']:.4f} U {q['U']:.5f} (index {q['index']})" for q in c[key]["points"])
            lines.append(f"  frozen landscape at {name}: {pts}")
            if "barrier_inverted_to_natural" in c[key]:
                lines.append(f"    barriers: inverted -> natural {c[key]['barrier_inverted_to_natural']:.5f}, "
                             f"natural -> inverted {c[key]['barrier_natural_to_inverted']:.5f}")
    sad = next((q for q in c["release"]["points"] if q["index"] == 1), None)
    if sad is not None:
        lines.append(f"  at release the truss sits at X = {p['Xind']} with energy {c['U_release']:.5f}; the saddle is at "
                     f"{sad['U']:.5f}: it {'stays (energy below the saddle)' if c['stays_energy'] else 'goes over'}")
    else:
        lines.append("  at release the frozen landscape has a single well: the truss snaps at once")
    lines.append("  hold time needed to stay: " + ", ".join(f"{k} {v:.3f}" for k, v in c["crit"].items()))
    if c["creep_to_fold"] is not None and np.isfinite(c["creep_to_fold"]):
        lines.append(f"  creep until the inverted well disappears (frozen landscape): {c['creep_to_fold']:.3f}")
    elif c["stays_energy"] and c["relaxed_bistable"]:
        lines.append("  the relaxed truss is bistable (lambda < 1/4): the inverted well never disappears")
    lines.append(f"  full ODE: snap time {c['T_snap']:.3f}" if np.isfinite(c["T_snap"])
                 else "  full ODE: no snap within T = 300")
    return lines


def describe_strip(r, mu, eps):
    lines = [f"strip: mu {mu}, eps {eps} (kinetic friction 0.8 mu)"]
    sl = r["slip"].get(mu)
    pin_ratio = r["history"]["push_ratio"] if r["history"] else None
    lines.append(f"  pinned shape: slip threshold fx/fy reaches {mu} at eps "
                 f"{sl['eps_slip']:.4f}; the tip then slides to xi = {sl['xi_stop']:.4f}" if sl else
                 f"  pinned shape: fx/fy stays below {mu} up to eps {r['eps_areal']:.4f}, where the tip angle reaches "
                 "90 deg and areal contact begins (outside this model)")
    if sl:
        lines.append(f"  on the slip path at eps {sl['eps_slip']:.4f} the force ratio rises to {sl['max_ratio']:.3f} "
                     f"(near xi {sl['xi_max_ratio']:+.3f}) before it falls to {0.8 * mu:.3f} at the stop")
    red = r["reduced"]
    lines.append(f"  reduced energy at eps {red['eps']}: frictionless minimum at xi0 = {red['xi0']:.4f} "
                 f"(E {red['E0']:.4f}); the normal force reaches zero (the tip lifts off) at xi = {red['xi_lift']:.4f}; "
                 f"S-shaped second mode (frictionless saddle) at xi {r['second_mode']['xi']:.4f} "
                 f"(E {r['second_mode']['E']:.4f}); largest fx/fy on the slip path at this strain "
                 f"{r['max_ratio_on_slip_path']:.3f}")
    md = r["modes"]
    lines.append(f"  more frictionless modes: mode 3 at xi {md[3]['xi']:+.4f} (E {md[3]['E']:.3f}, index "
                 f"{md[3]['index_200']}), mode 4 at xi {md[4]['xi']:+.4f} (E {md[4]['E']:.3f}, index {md[4]['index_200']}); "
                 "each with its mirror image")
    lines.append("  downhill runs from the S-shaped saddle end at xi " + " and ".join(
        f"{d['xi']:+.4f} (index {d['index']})" for d in r["downhill"]))
    for m, iv in r["held"].items():
        lines.append(f"  held by friction mu {m}: tip positions " + ", ".join(f"[{a:+.4f}, {b:+.4f}]" for a, b in iv)
                     + " (band around the minimum by bisection, the rest on the computed grid)")
    if r["history"]:
        h = r["history"]
        lines.append(f"  history at eps {eps}: monotone push holds the pinned shape (xi 0, fx/fy {h['push_ratio']:.4f}); "
                     f"push past the slip and back holds xi {h['pull_xi']:.4f} (fx/fy {h['pull_ratio']:.4f}, fy {h['pull_fy']:.3f})")
    return lines


# ================================================================================================================

def summary(o):
    if isinstance(o, dict):
        return {str(k): summary(v) for k, v in o.items() if not str(k).startswith("_") and k != "p"}
    if isinstance(o, (list, tuple)):
        return [summary(v) for v in o]
    if isinstance(o, np.ndarray):
        return summary(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 10)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run(overrides=None):
    o = overrides or {}
    t0 = time.time()
    creep_keys = {"lam", "beta", "Xind", "Tind", "De"}
    strip_keys = {"mu", "eps"}
    if o:
        r = dict(overrides=o)
        if set(o) & creep_keys:
            r["creep"] = creep_case(**{**CREEP_BASE, **{k: v for k, v in o.items() if k in creep_keys}})
        if set(o) & strip_keys:
            r["strip"] = part_b(o.get("mu"), o.get("eps"))
        r["seconds"] = time.time() - t0
        return r
    r = dict(overrides={}, A=part_a(), B=part_b())
    r["seconds"] = time.time() - t0
    return r


def check(r):
    if r["overrides"]:
        out = []
        if "strip" in r:
            out += checks_b(r["strip"])[:3]          # model checks of the shooting only
        return out
    return checks_a(r["A"]) + checks_b(r["B"])


def differences(r):
    if r["overrides"]:
        return []
    return differences_a(r["A"]) + differences_b(r["B"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="lam, beta, Xind, Tind, De (truss) or mu, eps (strip): one case with a changed parameter")
    args = ap.parse_args()
    sets = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.set}
    r = run(sets)
    if sets:
        if "creep" in r:
            print("\n".join(describe_creep(r["creep"])))
        if "strip" in r:
            print("\n".join(describe_strip(r["strip"], sets.get("mu", STRIP_BASE["mu"]),
                                           sets.get("eps", STRIP_BASE["eps"]))))
    else:
        print("Part A, the frozen landscape of the drawn case:")
        print("\n".join(describe_creep(r["A"]["base"])))
        print("Part A, hold time needed to stay inverted (Xind 1.5, beta 0.5):")
        for row in r["A"]["criteria"]:
            print("  lambda {lam}: Eq. 6 {naive_eq6:.3f} | well exists {exists:.3f} | release in the basin {basin:.3f} | "
                  "energy below the saddle {energy:.3f} (Eq. 22 {eq22:.3f}) | full ODE De 10 {full_De10:.3f}, "
                  "De 100 {full_De100:.3f}, De 1000 {full_De1000:.3f}".format(**row))
        print("Part A, delay: full ODE | creep to the fold of the frozen landscape | asymptotic formula:")
        for d in r["A"]["delays"]:
            print(f"  Xind {d['Xind']}, Tind {d['Tind']}, eps {d['eps']:g}: {d['full']:.3f} | {d['creep_to_fold']:.3f} | "
                  f"{d['asymptotic']:.3f}")
        print("Part B, the strip:")
        print("\n".join(describe_strip(r["B"], STRIP_BASE["mu"], STRIP_BASE["eps"])))
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    diffs = differences(r)
    if diffs:
        print("differences from the papers, reported without PASS or FAIL (not like for like):")
        for name, detail in diffs:
            print(f"  {name}: {detail}")
    tag = "run" + "".join(f"_{k}{v:g}" for k, v in sets.items())
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(summary(r), indent=1))
    if args.plot and not sets:
        import figures
        for path in figures.plot_all(r, HERE):
            print(f"saved {path}")
    failed = [name for name, ok, _ in results if not ok]
    print(f"run time {r['seconds']:.0f} s")
    print(f"{len(failed)} of {len(results)} check lines failed" + (": " + "; ".join(failed) if failed else ""))
    sys.exit(1 if failed else 0)
