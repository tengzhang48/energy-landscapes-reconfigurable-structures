"""Commutative and non-commutative loading of the three-bit structure, with checks.

    python examples/three_bit_toggle/run.py              # the paper's case, with checks (30-60 s)
    python examples/three_bit_toggle/run.py --plot       # also save response.png and states.png
    python examples/three_bit_toggle/run.py --scans      # also the thresholds of Figs. 6, 7, 9 (about 20 min)
    python examples/three_bit_toggle/run.py --set zeta=1000   # sensitivity to a model parameter

Wu and Pasini, J. Mech. Phys. Solids 210, 106544 (2026). Bits A and B are
loaded one after the other, in both orders, with the controlling bit C open
and with C closed, by the paper's Algorithm 1 (Appendix B): each bit is
pushed under displacement control along a pseudo-arc-length continuation of
the equilibrium path, and the structure is released at the first point where
the reaction force turns from negative to positive. With C open the final
state depends on the order; with C closed it does not.

Steps:
0. Check the model: gradient against finite differences; Eqs. (3)-(6) against
   rigid motions of the panels; the stress-free state; the compatible states
   carry no hinge stretching; rigid-rotation invariance; the coupler stiffness
   of Appendix A; the zero modes of Appendix D.
1. Load C (to close it), then A and B in both orders (Algorithm 1).
2. Compare with the paper: final states (Section 2.7, Fig. 10), the ratio of
   the summed barriers with C closed (Fig. 10 caption), the hysteresis ratios
   of Eq. (16) at the design point (Fig. 7), the energy terms of Fig. 8, the
   force on B with C closed (Fig. C.1) and the zero modes (Fig. D.1). The two
   summed barriers themselves are reported as differences, without PASS or
   FAIL (differences(): not like for like, expected.toml gives what differs).

Energies in mJ (N mm), forces in N, lengths in mm. Writes results/run_a.json (run_a_<parameter>.json with --set).
"""

import os

# 15 unknowns: threaded BLAS only adds overhead, and its threads spin on a busy machine
# (measured: 18x slower wall time under load). Set before NumPy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# The model runs on the CPU; without this JAX would also open a context on a GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import re
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import model as M  # noqa: E402

from reconfig import classify, fd_gradient, refine_saddle  # noqa: E402
from reconfig.checks import compare, difference  # noqa: E402
from reconfig.continuation import equilibrium_path, refine_on_curve  # noqa: E402

TOL, XTOL = 1e-7, 1e-9          # continuation: residual (N or N mm) and scaled correction
STOP_U, STOP_F = 2.3, 5000.0    # Algorithm 1, "sufficiently large": u*_i > 2.3, or |F| > 5000 N

# The printed geometry: Figs. 4 and A.1 (l_A = 19.5, l_B = l_C = 22.5, s = 17.8 mm). The text's ratios
# l_A/l_C = 0.87 and l_C/s = 1.27 are roundings of these (1.264 is printed as 1.27); Figs. 7(c) and C.1 mark the
# design at the millimetre values (SETUP.md, point 1).
S_MM = 17.8
GEOMETRIES = {"a": dict(l=(19.5, 22.5, 22.5))}


def path_scale(model):
    """Arc-length scales: angles / 1 rad, displacements / 10 mm, force / (k_coupler / s)."""
    sc = np.ones(M.N + 1)
    for b in M.BITS:
        sc[M.IU[b]] = sc[M.IV[b]] = 10.0
    sc[-1] = model.p["F0"]
    return sc


@dataclass
class LoadPath:
    """One load of Algorithm 1: bit ``bit`` pushed from ``q0`` under displacement control."""
    bit: str
    q0: np.ndarray
    q: np.ndarray                 # (m, 15) points on the equilibrium path
    F: np.ndarray                 # reaction force at each point
    u_star: np.ndarray            # u*_bit at each point
    E: np.ndarray                 # strain energy U at each point
    zeros: list = field(default_factory=list)   # (kind, q) with kind 'down' (unstable) or 'up' (stable)
    F_max: float = np.nan
    F_min: float = np.nan
    u_star_max: float = np.nan
    u_star_min: float = np.nan
    n_residual: int = 0
    n_jacobian: int = 0

    @property
    def H(self):
        """Eq. (16): F_min / F_max; negative for a bistable snap."""
        return self.F_min / self.F_max


def load_path(model: M.Model, q0, bit: str, ds=0.01, ds_max=0.05, max_steps=20000) -> LoadPath:
    """Algorithm 1, lines 4-9: continuation with u_bit as the controlling parameter."""
    L = model.landscape()
    k, i = M.BITS.index(bit), M.IU[bit]
    q0 = np.asarray(q0, float)
    d = model.p["d"][k]
    sc = path_scale(model)
    c = equilibrium_path(L, q0, i, +1.0, ds=ds, ds_max=ds_max, scale=sc, tol=TOL, xtol=XTOL, max_steps=max_steps,
                         stop=lambda y: y[i] / d > STOP_U or abs(y[-1]) > STOP_F)
    if not c.converged:
        raise RuntimeError(f"continuation of the load on {bit} failed: {c.message}")
    unfinished = None
    if c.message != "stop condition met":       # the push is unfinished
        unfinished = (f"the push on {bit} reached the step limit ({max_steps}) at u* = {c.y[-1, i] / d:.3f}, "
                      f"F = {c.y[-1, -1]:.1f} N, before u* = {STOP_U} or |F| = {STOP_F} N")
    e = np.zeros(M.N)
    e[i] = 1.0

    def G(y):
        return L.grad(y[:M.N]) - y[M.N] * e

    def J(y):
        return np.hstack([L.hess(y[:M.N]), -e[:, None]])

    q, F = c.y[:, :M.N], c.y[:, M.N]
    lp = LoadPath(bit=bit, q0=q0, q=q, F=F, u_star=q[:, i] / d, E=np.array([model.E(x) for x in q]),
                  n_residual=c.n_residual, n_jacobian=c.n_jacobian)
    lp.counts, lp.corner_steps, lp.unfinished = c.counts, c.corner_steps, unfinished

    def refine(kk, fn):
        try:          # along the arc length; across a corner step, with u_bit as the parameter
            return refine_on_curve(G, J, c, kk, fn, scale=sc, tol=TOL, xtol=XTOL)[0]
        except (RuntimeError, ValueError):
            return refine_on_curve(G, J, c, kk, fn, scale=sc, tol=TOL, xtol=XTOL, along=i)[0]

    lp.zero_index = []
    for kk in c.sign_changes(F):
        y = refine(kk, lambda y, t: y[-1])
        lp.zeros.append(("down" if F[kk] > 0 else "up", y[:M.N]))
        lp.zero_index.append(int(kk))
    # limit points: the first fold of F is its largest value; the next fold (or the corner where
    # a contact closes) its smallest value after that
    folds = c.folds(M.N)
    vals = []
    for n_, kk in enumerate(folds[:2]):
        try:
            y = refine(kk, lambda y, t: t[-1])
        except (RuntimeError, ValueError):     # a corner: take the curve point with the extreme force
            pick = kk + int((F[kk + 1] > F[kk]) == (n_ == 0))
            y = c.y[pick]
        vals.append((y[-1], y[i] / d))
    if vals:
        lp.F_max, lp.u_star_max = vals[0]
    if len(vals) > 1:
        lp.F_min, lp.u_star_min = vals[1]
    return lp


GTOL = 1e-8     # |grad U| accepted at a stationary point (round-off floor about 1e-9)


def polish(L, q, gtol=GTOL):
    """Newton steps on grad U = 0 from a point that is already close to a stationary point."""
    x, ok = refine_saddle(L, q, gtol)
    if not ok:
        raise RuntimeError(f"Newton refinement did not converge: |grad| = {np.linalg.norm(L.grad(x)):.2e}")
    return x


def sequence(model: M.Model, q_start, order: str):
    """Algorithm 1 for the bits in ``order``: each load starts where the previous one was released."""
    L = model.landscape()
    q, loads = np.asarray(q_start, float), []
    for b in order:
        lp = load_path(model, q, b)
        up = [z for z in lp.zeros if z[0] == "up"]
        down = [z for z in lp.zeros if z[0] == "down"]
        if lp.unfinished and not up:      # no stable zero yet and the path is unfinished: end state unknown
            raise RuntimeError(lp.unfinished)
        released = up[0][1] if up else lp.q0              # lines 10-15 (else: back to the start)
        released = polish(L, released)
        loads.append(dict(path=lp, released=released,
                          barrier=(model.E(down[0][1]) - model.E(lp.q0)) if down else None,
                          saddle=down[0][1] if down else None))
        q = released
    return q, loads


def closed_C(model: M.Model):
    """Close the controlling bit: load C from rest and release it (Section 2.5: C is always loaded first)."""
    qC, loads = sequence(model, np.zeros(M.N), "C")
    if model.state_label(qC) != "001":
        raise RuntimeError("bit C did not stay closed")
    return qC, loads[0]


def n_zero_modes(model: M.Model, q, tol=1e-8):
    """Zero modes of the pin-jointed structure at q (Appendix D): hinge gaps as constraints, and the
    relative rotation of every bit in contact; the rigid rotation is not counted."""
    contact = [b for k, b in enumerate(M.BITS)
               if q[M.IT1[b]] - q[M.IT2[b]] >= model.p["alpha_rad"][k] - 1e-6]
    Jc = M.hinge_gaps_jacobian(model, q, contact)
    sv = np.linalg.svd(Jc, compute_uv=False)
    rank = int(np.sum(sv > tol * sv[0]))
    return M.N - rank - 1, contact


def energy_terms_star(model, q, ref=None):
    t = model.terms(q)
    if ref is not None:
        t0 = model.terms(ref)
        t = {k: t[k] - t0[k] for k in t}
    return {k: v / model.p["U0"] for k, v in t.items()}


# ----------------------------------------------------------------------------------------------
def run(geometry="a", overrides=None):
    over = dict(GEOMETRIES[geometry], **(overrides or {}))
    m = M.Model(**over)
    L = m.landscape()
    r = dict(geometry=geometry, overrides=over, notes=[])
    t0 = time.time()

    # Step 0. Model checks.
    rng = np.random.default_rng(0)
    sizes = np.array([0.3] * 3 + [3.0, 3.0, 0.5, 0.5] * 3)
    probes = [rng.normal(size=M.N) * sizes for _ in range(5)]
    r["grad_err"] = max(float(np.max(np.abs(m.grad(q) - fd_gradient(m.E, q))) / np.max(np.abs(m.grad(q))))
                        for q in probes)
    r["kinematics_err"] = max(max(float(np.max(np.abs(m.vertices(q)[key] - M.vertices_rigid(q, m.p)[key])))
                                  for key in m.vertices(q)) for q in probes)
    q0 = np.zeros(M.N)
    r["E_rest"], r["grad_rest"] = m.E(q0), float(np.max(np.abs(m.grad(q0))))
    r["hinge_compatible"] = max(m.terms(m.closed_compatible(b))["hinge"] for b in M.BITS)
    m_free = M.Model(**dict(over, c_constraint=0.0))
    r["rotation_err"] = max(abs(m_free.E(M.rigid_rotation(q, 0.37, m.p)) - m_free.E(q)) / m_free.E(q)
                            for q in probes)
    qa = np.zeros(M.N)
    qa[M.IPHI["D"]], qa[M.IPHI["E"]] = np.deg2rad(-14.25), np.deg2rad(12.54)
    r["k_coupler_from_appendix_A"] = 70.0 / (m.terms(qa)["coupler"] / m.p["k_coupler"]) / 1000.0  # N m

    # Step 1. Close C; then both orders with C open and with C closed.
    qC, loadC = closed_C(m)
    r["C_closed"] = qC
    r["loadC"] = loadC
    r["cases"] = {}
    for cname, qs in [("open", q0), ("closed", qC)]:
        for order in ("AB", "BA"):
            try:
                qf, loads = sequence(m, qs, order)
            except RuntimeError as err:          # an unfinished push: the final state is undetermined
                r["cases"][(cname, order)] = dict(error=str(err), label="undetermined", loads=[], kind="-")
                continue
            r["cases"][(cname, order)] = dict(final=qf, label=m.state_label(qf), loads=loads,
                                              kind=classify(L, qf, tol=1e-6).kind)
    cases = r["cases"]
    if any("error" in c for c in cases.values()):
        r["error"] = "; ".join(f"C {k[0]} {k[1]}: {c['error']}" for k, c in cases.items() if "error" in c)
        r["model"], r["seconds"] = m, time.time() - t0
        return r

    # Barriers (Fig. 10(b)): with C closed, U(second zero) - U(start) of each load, normalised.
    for order, key in (("AB", "sum_00_10_11"), ("BA", "sum_00_01_11")):
        bars = [ld["barrier"] for ld in cases[("closed", order)]["loads"]]
        r[key] = sum(bars) / m.p["U0"] if all(b is not None for b in bars) else np.nan
    # Hysteresis ratios at the design point (C open): H_AB,A, H_BA,B, H_BA,A (Eq. 16, Fig. 7).
    r["H_AB_A"] = cases[("open", "AB")]["loads"][0]["path"].H
    r["H_BA_B"] = cases[("open", "BA")]["loads"][0]["path"].H
    r["H_BA_A"] = cases[("open", "BA")]["loads"][1]["path"].H
    # Fig. 8: energy terms along u_A, (a) A first, (b) A after B (C open).
    for tag, lp in (("a", cases[("open", "AB")]["loads"][0]["path"]),
                    ("b", cases[("open", "BA")]["loads"][1]["path"])):
        coup = np.array([m.terms(q)["coupler"] for q in lp.q]) / m.p["U0"]
        sel = lp.u_star < 1.9                       # the local maximum before contact
        j = int(np.argmax(np.where(sel, coup, -np.inf)))
        r[f"fig8{tag}_coupler_max"], r[f"fig8{tag}_coupler_max_at"] = float(coup[j]), float(lp.u_star[j])
        r[f"fig8{tag}_start_u_star"] = float(lp.u_star[0])
        r[f"fig8{tag}_start_terms"] = energy_terms_star(m, lp.q[0])
        dth = lp.q[:, M.IT1["A"]] - lp.q[:, M.IT2["A"]]
        jc = int(np.argmax(dth >= m.p["alpha_rad"][0])) if np.any(dth >= m.p["alpha_rad"][0]) else -1
        r[f"fig8{tag}_contact_onset_u_star"] = float(lp.u_star[jc]) if jc >= 0 else np.nan
    # Fig. C.1: force on B with C closed, normalised by k_coupler / s.
    lpB = cases[("closed", "BA")]["loads"][0]["path"]
    r["figC1_Fmax_star"], r["figC1_Fmin_star"] = lpB.F_max / m.p["F0"], lpB.F_min / m.p["F0"]
    r["figC1_start_u_star"] = float(lpB.u_star[0])
    # Fig. D.1: zero modes of each stable state.
    states = {"000": q0, "001": qC}
    for c in cases.values():
        for ld in c["loads"]:
            states.setdefault(m.state_label(ld["released"]), ld["released"])
    r["states"] = states
    r["N0"] = {lab: n_zero_modes(m, q)[0] for lab, q in states.items()}
    r["kinds"] = {lab: classify(L, q, tol=1e-6).kind for lab, q in states.items()}
    r["model"] = m
    r["seconds"] = time.time() - t0
    return r


PAPER_STATES = {("open", "AB"): "010", ("open", "BA"): "110", ("closed", "AB"): "111", ("closed", "BA"): "111"}
PAPER_N0 = {"000": 2, "010": 1, "110": 1, "001": 1, "101": 1, "011": 0, "111": 0}   # Fig. D.1


def check(r):
    """List of (name, passed, detail)."""
    if "error" in r:
        out = [(f"C {k[0]}, order {k[1][0]} then {k[1][1]}: final state", "error" not in c and c["label"] == PAPER_STATES[k],
                c.get("error") or c["label"]) for k, c in r["cases"].items()]
        return out + [("every push of Algorithm 1 finished", False, r["error"])]
    out = [("gradient against finite differences", r["grad_err"] < 1e-7,
            f"largest relative error {r['grad_err']:.1e} (limit 1e-7)"),
           ("Eqs. (3)-(6) against rigid motions of the panels", r["kinematics_err"] < 1e-10,
            f"largest difference {r['kinematics_err']:.1e} mm (limit 1e-10 mm)"),
           ("energy and gradient of the rest state against zero", abs(r["E_rest"]) < 1e-12 and r["grad_rest"] < 1e-8,
            f"|U| = {abs(r['E_rest']):.1e} mJ (limit 1e-12 mJ), largest |grad| component {r['grad_rest']:.1e} N or N mm "
            f"(limit 1e-8)"),
           ("U_hinge of the compatible states against zero", r["hinge_compatible"] < 1e-12,
            f"largest U_hinge {r['hinge_compatible']:.1e} mJ (limit 1e-12 mJ)"),
           ("energy change under a rigid rotation (without U_constraint)", r["rotation_err"] < 1e-12,
            f"relative change {r['rotation_err']:.1e} (limit 1e-12)")]
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    e = exp["expected"]
    s = e["k_coupler"]
    out.append(compare("k_coupler from Eq. (9) and Appendix A against the printed value", r["k_coupler_from_appendix_A"],
                       s["value"], s["tol"], s["basis"], "Appendix A", unit="N m"))
    for key, c in r["cases"].items():
        out.append((f"C {key[0]}, order {key[1][0]} then {key[1][1]}: final state", c["label"] == PAPER_STATES[key],
                    f"{c['label']} (A, B, C) vs paper {PAPER_STATES[key]}; {c['kind']}"))
    lab = {k: c["label"] for k, c in r["cases"].items()}
    out.append(("C open: the order matters (non-commutative)", lab[("open", "AB")] != lab[("open", "BA")],
                f"{lab[('open', 'AB')]} vs {lab[('open', 'BA')]}"))
    out.append(("C closed: the order does not matter (commutative)", lab[("closed", "AB")] == lab[("closed", "BA")],
                f"{lab[('closed', 'AB')]} vs {lab[('closed', 'BA')]}"))
    for lab_, kind in r["kinds"].items():
        out.append((f"state {lab_} is a minimum", kind == "minimum", kind))
    for lab_, n0 in r["N0"].items():
        if lab_ in PAPER_N0:
            out.append((f"zero modes N0 of state {lab_} (Fig. D.1)", n0 == PAPER_N0[lab_], f"{n0} vs paper {PAPER_N0[lab_]}"))
    s1, s2 = r["sum_00_10_11"], r["sum_00_01_11"]
    out.append(("path 00-10-11 needs more energy than 00-01-11 (Fig. 10(b), Fig. 12)", s1 > s2, f"{s1:.3e} > {s2:.3e}"))
    # the two sums themselves are not checked: differences() reports them beside the printed values
    s = e["barrier_ratio"]
    out.append(compare("ratio of the two summed barriers against 3.4/2.4 (Fig. 10 caption)", s1 / s2, s["value"], s["tol"],
                       s["basis"], "Fig. 10 caption: 3.4e-3 / 2.4e-3"))
    if r["geometry"] == "a" and not set(r["overrides"]) - {"l"}:
        for key in ("H_AB_A", "H_BA_B", "H_BA_A", "fig8a_coupler_max", "fig8a_coupler_max_at", "fig8b_coupler_max",
                    "fig8b_coupler_max_at", "fig8b_start_u_star", "figC1_Fmax_star", "figC1_Fmin_star", "figC1_start_u_star"):
            spec = e[key]
            out.append(compare(f"{key} against {_figure(spec['from'])} (read)", r[key], spec["value"], spec["tol"],
                               spec["basis"], spec["from"]))
        st = r["fig8b_start_terms"]
        for term in ("bit", "interact", "coupler"):
            spec = e[f"fig8b_start_{term}"]
            out.append(compare(f"Fig. 8(b) start, U*_{term} against the figure (read)", st[term], spec["value"],
                               spec["tol"], spec["basis"], spec["from"]))
    return out


def _figure(text):
    """The figure named at the start of a 'from' text, for example 'Fig. 7(a)' or 'Fig. C.1'."""
    m = re.match(r"Fig\. [A-Z]?\.?\d+(\([a-z]\))?", text)
    return m.group(0) if m else "the figure"


def differences(r):
    """Comparisons with the paper that are not like for like: (name, detail), without PASS or FAIL.

    The summed barriers of the Fig. 10 caption: the model and the loading are the paper's, but built from the
    inputs as printed (rounded) and without the authors' code; the cause of the difference is not established.
    expected.toml (like_for_like = false, differs) gives what is not the same.
    """
    if "error" in r or r["geometry"] != "a" or set(r["overrides"]) - {"l"}:
        return []
    e = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []
    for key, name in (("sum_00_10_11", "00-10-11"), ("sum_00_01_11", "00-01-11")):
        spec = e[key]
        out.append(difference(f"summed barrier {name} with C closed against the Fig. 10 caption", r[key], spec["value"],
                              spec["differs"], spec["from"]))
    return out


# ----------------------------------------------------------------------------------------------
def summary(r):
    m = r["model"]
    out = {"geometry": r["geometry"], "overrides": {k: (list(v) if isinstance(v, tuple) else v) for k, v in r["overrides"].items()},
           "seconds": round(r["seconds"], 1)}
    for key, c in r["cases"].items():
        out[f"C_{key[0]}_{key[1]}"] = dict(
            final=c["label"],
            loads=[dict(bit=ld["path"].bit, F_max_N=ld["path"].F_max, F_min_N=ld["path"].F_min,
                        u_star_at_F_max=ld["path"].u_star_max, u_star_at_F_min=ld["path"].u_star_min, H=ld["path"].H,
                        barrier_mJ=ld["barrier"], barrier_star=None if ld["barrier"] is None else ld["barrier"] / m.p["U0"],
                        released=m.state_label(ld["released"]), points=len(ld["path"].F))
                   for ld in c["loads"]])
    lc = r["loadC"]["path"]
    out["load_C"] = dict(F_max_N=lc.F_max, F_min_N=lc.F_min, H=lc.H, barrier_mJ=r["loadC"]["barrier"])
    for key in ("sum_00_10_11", "sum_00_01_11", "H_AB_A", "H_BA_B", "H_BA_A", "fig8a_coupler_max", "fig8a_coupler_max_at",
                "fig8b_coupler_max", "fig8b_coupler_max_at", "fig8b_start_u_star", "fig8a_contact_onset_u_star",
                "fig8b_contact_onset_u_star", "figC1_Fmax_star", "figC1_Fmin_star", "figC1_start_u_star",
                "k_coupler_from_appendix_A"):
        out[key] = float(r[key])
    out["fig8b_start_terms"] = r["fig8b_start_terms"]
    out["states"] = {lab: dict(E_mJ=m.E(q), U_star=m.E(q) / m.p["U0"], u_star=m.u_star(q).tolist(), N0=r["N0"][lab],
                               kind=r["kinds"][lab], q=q.tolist()) for lab, q in r["states"].items()}
    return out


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 10)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json(obj.tolist())
    return obj


def draw_state(ax, m, q, title="", color_bits=("#5b9bd5", "#70ad47", "#f4b942")):
    """Panels of a configuration (bit A blue, B green, C yellow, as in the paper)."""
    import matplotlib.patches as mp
    X = M.vertices_rigid(q, m.p)
    for c in M.COUPLER:
        ax.add_patch(mp.Polygon([[0, 0], X[(c, 1)], X[(c, 2)]], closed=True, fc="#c8c8c8", ec="k", lw=0.6))
    for b, col in zip(M.BITS, color_bits):
        for j in (1, 2):
            ax.add_patch(mp.Polygon([X[(b, "M")], X[(b, j)], X[(b, f"Q{j}")]], closed=True, fc=col, ec="k", lw=0.6))
    ax.set_aspect("equal")
    ax.set_xlim(-30, 30), ax.set_ylim(-30, 30)
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def plot(r, folder):
    import matplotlib.pyplot as plt
    m = r["model"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.5), sharey="row")
    for col, cname in enumerate(("open", "closed")):
        for order, ls in (("AB", "-"), ("BA", "--")):
            c = r["cases"][(cname, order)]
            for ld in c["loads"]:
                lp = ld["path"]
                # draw up to the steep rise after the contact closes (first force above 200 N); the path is
                # followed further, to u* = 2.3 or 5000 N, but nothing beyond the release point is used
                big = np.where(lp.F > 200.0)[0]
                k = (big[0] + 1) if len(big) else len(lp.F)
                u = lp.q[:k, M.IU[lp.bit]]           # mm
                axs[0, col].plot(u - u[0], lp.F[:k], ls, color="#5b9bd5" if lp.bit == "A" else "#70ad47", lw=1.2,
                                 label=f"{order[0]}->{order[1]}: push {lp.bit}")
                axs[1, col].plot(lp.u_star[:k], (lp.E[:k] - m.E(c['loads'][0]['path'].q0)) / m.p["U0"] * 1e3, ls,
                                 color="#5b9bd5" if lp.bit == "A" else "#70ad47", lw=1.2)
        axs[0, col].axhline(0, color="k", lw=0.5)
        axs[0, col].set_ylim(-30 if cname == "open" else -400, 30 if cname == "open" else 150)
        axs[1, col].set_ylim(0, 0.8 if cname == "open" else 4.0)
        axs[1, col].set_xlim(right=2.1)
        axs[0, col].set_title(f"C {cname}: final {r['cases'][(cname, 'AB')]['label'][:2]} (A then B), "
                              f"{r['cases'][(cname, 'BA')]['label'][:2]} (B then A)", fontsize=9)
        axs[0, col].set_xlabel("push on the loaded bit, u - u(start) (mm)")
        axs[1, col].set_xlabel("u* of the loaded bit")
        axs[0, col].legend(fontsize=7)
    axs[0, 0].set_ylabel("reaction force F (N)")
    axs[1, 0].set_ylabel("U* - U*(start of the order)  (x 1e-3)")
    fig.tight_layout()
    fig.savefig(folder / "response.png", dpi=130)
    plt.close(fig)
    labs = ["000", "010", "110", "001", "101", "011", "111"]
    fig, axs = plt.subplots(1, len(labs), figsize=(2.0 * len(labs), 2.4))
    for ax, lab in zip(axs, labs):
        q = r["states"].get(lab)
        if q is not None:
            draw_state(ax, m, q, f"{lab[:2]}, C {'closed' if lab[2] == '1' else 'open'}\nN0 = {r['N0'][lab]}")
    fig.tight_layout()
    fig.savefig(folder / "states.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--scans", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a model parameter, e.g. --set zeta=1000 (sensitivity runs)")
    args = ap.parse_args()
    sets = {k: float(v) for k, v in (a.split("=") for a in args.set)}
    r = run("a", sets)
    m = r["model"]
    if "error" in r:
        for name, ok, detail in check(r):
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        tag = "a" + "".join(f"_{k}{v:g}" for k, v in sets.items())
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / f"run_{tag}.json").write_text(json.dumps(_json(dict(
            geometry="a", overrides=sets, error=r["error"],
            final_states={f"C_{k[0]}_{k[1]}": c["label"] for k, c in r["cases"].items()})), indent=1))
        sys.exit(1)
    for key, c in r["cases"].items():
        loads = ", ".join(f"{ld['path'].bit}: Fmax {ld['path'].F_max:.2f} N, Fmin {ld['path'].F_min:.2f} N, H {ld['path'].H:.3f}"
                          + (f", barrier {ld['barrier']:.1f} mJ" if ld["barrier"] is not None else "") for ld in c["loads"])
        print(f"C {key[0]:6s} {key[1][0]}->{key[1][1]}: final {c['label']}  [{loads}]")
    print(f"run time {r['seconds']:.1f} s")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    diffs = differences(r)
    if diffs:
        print("differences from the paper, reported without PASS or FAIL (not like for like):")
        for name, detail in diffs:
            print(f"  {name}: {detail}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    tag = "a" + "".join(f"_{k}{v:g}" for k, v in sets.items())
    (out / f"run_{tag}.json").write_text(json.dumps(_json(summary(r)), indent=1))
    if args.plot:
        plot(r, HERE)
        print(f"saved {HERE / 'response.png'} and {HERE / 'states.png'}")
    ok_all = all(ok for _, ok, _ in results)
    if args.scans:
        import scans
        ok_all = scans.main() and ok_all
    sys.exit(0 if ok_all else 1)
