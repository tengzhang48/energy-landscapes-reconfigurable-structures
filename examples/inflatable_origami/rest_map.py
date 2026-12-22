"""Which designs stay open, as a function of the two unknown hinge properties.

    python examples/inflatable_origami/rest_map.py                 # all designs (about 1.5 h on one core)
    python examples/inflatable_origami/rest_map.py III-C I-A       # some designs
    python examples/inflatable_origami/rest_map.py --refine I-A 0.55 0.6   # more rest values for one design
    python examples/inflatable_origami/rest_map.py --table         # the table of results/rest_map.json

The paper gives no stiffness, and its hinges are not stress-free in the flat shape: the facets are joined flat,
the silicone coat is applied and cured in the deployed shape (SI p. 19 and p. 20, steps 7-8), and the prototypes
"have a non-zero rest angle in the initial stable state" (SI p. 20). Two inputs are therefore unknown: kappa = k_b/(k_s ||AB||^2) and the
rest fold angle, rest = 0 (flat) to 1 (deployed). For each design and rest value this script finds, as kappa grows
from 1e-8, where each of the two minima disappears:

- the minimum that starts at the flat state ("flat side"), lost at kappa_flat(rest);
- the minimum that starts at the expanded compatible state ("deployed side"), lost at kappa_dep(rest).

Each minimum is followed by Newton steps (kappa x 1.15 per step, smaller where it moves fast; a step is accepted
if Newton converges, the Hessian stays positive definite and the shape moves by less than a fifth of the
flat-to-deployed distance); a minimum is declared lost when a step of 0.055 % fails. Below min(kappa_flat, kappa_dep) the unit has two stable states; between
the two values, one (the one whose kappa is larger); a branch that survives to kappa = 1e-3 is recorded as such.
Writes results/rest_map.json.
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

import model as M  # noqa: E402
import run as R  # noqa: E402
import solvers as S  # noqa: E402

RHO = 1e3
K0, K_MAX, FACTOR = 1e-8, 1e-3, 1.15
F_MIN = FACTOR ** (1 / 256) - 1.0           # smallest step factor tried: the bracket of a loss, 0.055 %


def _floor(k):
    """Gradient accepted as converged: 1e-3 of the bending force scale (kappa), not below the rounding level
    of this model (about 1e-11; measured)."""
    return max(2e-11, 1e-3 * k)
RESTS = (0.0, 0.25, 0.5, 0.75, 1.0)
EXTRA_RESTS = {"I-A": (0.55, 0.6, 0.65, 0.7)}      # where the classification of I-A changes
NAMES = ("I-A*", "I-A", "II-B*", "II-B43.6", "II-B", "III-C")


def _step(u, x, k, scale):
    """Newton from minimum x to the minimum at bending stiffness k: (x_new, ok)."""
    L = u.landscape(u.params(kappa=k))
    xn, gn, ok = S.newton_minimize(L, x, 1e-12, 60, floor=_floor(k))
    if not ok:
        return xn, False
    lam = float(np.linalg.eigvalsh(L.hess(xn))[0])
    return xn, bool(lam > 0 and np.linalg.norm(xn - x) < 0.2 * scale)


def follow(u, x0):
    """Follow the minimum near x0 from K0 upwards; returns (kappa_lost or None, rows).

    The step in kappa starts at a factor FACTOR; a failed step is retried from the same minimum with the factor's
    square root, and after a success the factor grows back. The minimum is declared lost only when a step by a
    factor below F_MIN fails, i.e. it is bracketed to 0.06 %. (Bisecting between the last accepted minimum and the
    first failed step, without trying that step again from closer by, reported a minimum that merely moves fast as
    lost at the failed step.)"""
    scale = np.linalg.norm(u.x_dep - u.x_flat)
    Vc = u.volume(u.x_dep)
    x = S.relax(u.landscape(u.params(kappa=K0)), x0, gtol=1e-12, floor=_floor(K0))

    def row(k, x):
        L = u.landscape(u.params(kappa=k))
        return (k, L.E(x), u.volume(x) / Vc, float(np.linalg.eigvalsh(L.hess(x))[0]))

    rows, k, f = [row(K0, x)], K0, FACTOR
    while k < K_MAX:
        k_next = min(k * f, K_MAX)
        xn, ok = _step(u, x, k_next, scale)
        if ok:
            x, k = xn, k_next
            rows.append(row(k, x))
            f = min(FACTOR, f * f)
        else:
            f = np.sqrt(f)
            if f - 1.0 < F_MIN:
                return float(np.sqrt(k * k_next)), rows
    return None, rows


def map_design(name, rests=None):
    rests = sorted(RESTS + EXTRA_RESTS.get(name, ())) if rests is None else rests
    out = {}
    for rest in rests:
        t0 = time.time()
        u = M.Unit(R.DESIGNS[name], kappa=K0, rho=RHO, rest=rest)
        kf, rf = follow(u, u.x_flat)
        kd, rd = follow(u, u.x_dep)
        out[f"{rest:g}"] = dict(rest=rest, kappa_flat=kf, kappa_dep=kd, flat_rows=rf, dep_rows=rd,
                                V_flat_K0=rf[0][2], V_dep_K0=rd[0][2], seconds=time.time() - t0)
        print(f"{name} rest={rest:g}: flat-side minimum lost at kappa = {kf}, deployed-side at {kd} "
              f"(V/Vc at kappa = {K0:g}: {rf[0][2]:.3f}, {rd[0][2]:.3f}; {time.time() - t0:.0f} s)", flush=True)
    return out


def classify(entry, kappa):
    """Number and kind of stable states at this kappa from one rest value's entry."""
    kf = entry["kappa_flat"] if entry["kappa_flat"] is not None else np.inf
    kd = entry["kappa_dep"] if entry["kappa_dep"] is not None else np.inf
    if kappa < min(kf, kd):
        if np.isinf(kf) and np.isinf(kd) and same_end(entry):
            return "one (both followed minima end in the same state)"
        return "two"
    if kappa < kf:
        return "one, flat side"
    if kappa < kd:
        return "one, deployed side"
    return "neither followed minimum"


def entries(rm, name):
    """The rest-value entries of one design, sorted by rest (other keys, such as a total time, skipped)."""
    return sorted((e for e in rm[name].values() if isinstance(e, dict)), key=lambda e: e["rest"])


def _bound(entry, key):
    """kappa at which a minimum is lost; a minimum followed to K_MAX counts as K_MAX (lost, if at all, above)."""
    v = entry[key]
    return K_MAX if v is None else v


def _at(rm, name, rest):
    """(kappa_flat, kappa_dep, bracketed) of a design at a rest value. Between computed rest values the smaller
    of the two neighbouring values is returned for each bound (marked): a value the bound does not fall below if
    kappa_dep grows and kappa_flat falls with rest, as they do at every computed rest value."""
    rows = entries(rm, name)
    for e in rows:
        if abs(e["rest"] - rest) < 1e-9:
            return _bound(e, "kappa_flat"), _bound(e, "kappa_dep"), False
    lo = max((e for e in rows if e["rest"] < rest), key=lambda e: e["rest"])
    hi = min((e for e in rows if e["rest"] > rest), key=lambda e: e["rest"])
    return (min(_bound(lo, "kappa_flat"), _bound(hi, "kappa_flat")),
            min(_bound(lo, "kappa_dep"), _bound(hi, "kappa_dep")), True)


def region(rm, low=("I-A", "I-A*"), high=("II-B*", "II-B43.6", "II-B")):
    """Where the model gives the measured classification: the low-Delta design has one state, on the flat side
    (kappa_dep < kappa < kappa_flat); the chosen II-B design and III-C have two (kappa below both of their bounds).
    Returns {(low design, high design): [(rest, kappa_lo, kappa_hi, interpolated), ...]}; empty where
    kappa_hi <= kappa_lo."""
    out = {}
    for ia in low:
        if ia not in rm:
            continue
        for ib in high:
            if ib not in rm or "III-C" not in rm:
                continue
            rows = []
            for e in entries(rm, ia):
                r = e["rest"]
                kf_a, kd_a = _bound(e, "kappa_flat"), _bound(e, "kappa_dep")
                lo = kd_a if kd_a < kf_a else np.inf          # never one state on the flat side
                kf_b, kd_b, ib_b = _at(rm, ib, r)
                kf_c, kd_c, ib_c = _at(rm, "III-C", r)
                hi = min(kf_a, kf_b, kd_b, kf_c, kd_c)
                rows.append((r, lo, hi, ib_b or ib_c))
            out[(ia, ib)] = rows
    return out


def table(rm, kappas=(1e-6, 6e-8)):
    """Text table per design: rest, the two bounds, and the states at the given kappa values."""
    lines = []
    for name in NAMES:
        if name not in rm:
            continue
        lines.append(f"{name}: rest | flat-side lost at | deployed-side lost at | V/Vc of the two minima at kappa = "
                     f"{K0:g} | " + " | ".join(f"states at {k:g}" for k in kappas) + " | seconds")
        for e in entries(rm, name):
            f = lambda v: "survives to 1e-3" if v is None else f"{v:.3g}"  # noqa: E731
            lines.append(f"  {e['rest']:g} | {f(e['kappa_flat'])} | {f(e['kappa_dep'])} | {e['V_flat_K0']:.3f}, "
                         f"{e['V_dep_K0']:.3f} | " + " | ".join(classify(e, k) for k in kappas)
                         + f" | {e['seconds']:.0f}")
    for (ia, ib), rows in region(rm).items():
        txt = ", ".join(f"rest {r:g}: " + (f"{lo:.3g} < kappa < {hi:.3g}" + (" (upper end at least this: bounded by "
                                                                              "the neighbouring rest values)" if it else "")
                                            if hi > lo else "none")
                        for r, lo, hi, it in rows)
        lines.append(f"measured classification with {ia}, {ib} and III-C: {txt}")
    return "\n".join(lines)


def same_end(entry):
    """Whether the two followed minima end, at K_MAX, in the same state (equal energy and volume)."""
    a, b = entry["flat_rows"][-1], entry["dep_rows"][-1]
    return abs(a[1] - b[1]) <= 1e-8 * max(abs(a[1]), abs(b[1])) and abs(a[2] - b[2]) <= 1e-6


def _part(name):
    return HERE / "results" / f"rest_map_part_{name.replace('*', 'star')}.json"


def merge():
    """Collect the per-design parts into results/rest_map.json once every design is there."""
    parts = {n: _part(n) for n in NAMES}
    if not all(p.exists() for p in parts.values()):
        return False
    out = {n: json.loads(p.read_text()) for n, p in parts.items()}
    (HERE / "results" / "rest_map.json").write_text(json.dumps(out, indent=1))
    for p in parts.values():
        p.unlink()
    return True


def refine(name, rests):
    """Add rest values to a design already in results/rest_map.json."""
    path = HERE / "results" / "rest_map.json"
    rm = json.loads(path.read_text())
    rm[name].update(R._json(map_design(name, rests)))
    path.write_text(json.dumps(rm, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    t0 = time.time()
    if args and args[0] == "--table":                # print the table of results/rest_map.json
        print(table(json.loads((HERE / "results" / "rest_map.json").read_text())))
    elif args and args[0] == "--refine":             # --refine NAME rest1 rest2 ...
        refine(args[1], [float(v) for v in args[2:]])
        print(f"done in {time.time() - t0:.0f} s")
    else:
        names = args or NAMES          # designs may run in separate jobs; each writes its own part
        for name in names:
            res = map_design(name)
            res_json = dict(R._json(res))
            _part(name).write_text(json.dumps(res_json, indent=1))
        print(f"done in {time.time() - t0:.0f} s; merged: {merge()}")
