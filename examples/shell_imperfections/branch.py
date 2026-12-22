"""Equilibrium branch of the free (unprobed) clamped dome under live pressure, its fold, and the states
on it at given pressures.

The branch is followed by pseudo-arclength continuation in (q, p) from the rest state (q = 0, p = 0)
with the tools of examples/probing_spherical_shell (dome.follow_pressure_branch -> reconfig.arclength.follow_sparse). This is the
same curve the paper's shell theory traces with the pole deflection prescribed and p unknown (Lee et
al. 2016, Sec. 6). The buckling pressure is the largest pressure attained on the path (the paper's
definition, Sec. 3.2; see knockdown). Each maximum of p is located on the curve where dp/ds changes sign
(reconfig.arclength.locate_on_curve), and fold returns the first one. Past the fold the
branch descends: at a pressure p below p_max its state there is an equilibrium of G = E + pV with one
negative Hessian eigenvalue (checked), i.e. the transition state of the axisymmetric landscape at p.

Units of reconfig.models.axisym_shell_clamped: R = 1, Y = E t = 1; p_c = 4 sqrt(EB) for nu = 0.5.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBING_DIR = HERE.parent / "probing_spherical_shell"
if str(PROBING_DIR) not in sys.path:
    sys.path.insert(0, str(PROBING_DIR))

import dome  # noqa: E402  (tools of examples/probing_spherical_shell, used read-only)
from reconfig.arclength import locate_on_curve  # noqa: E402


def thickness(s) -> float:
    """t/R from the bending modulus: EB = (t/R)^2 / (12 (1 - nu^2))."""
    return float(np.sqrt(12.0 * (1.0 - s.nu ** 2) * s.EB))


def G(s, q, p) -> float:
    """Enthalpy E + pV (p > 0 a depressurisation)."""
    return float(s.energy(q)) + p * float(s.volume(q))


def wbar(s, q) -> float:
    """Inward pole deflection beyond the rest (dimpled) shape, in thicknesses (the paper's w/t)."""
    return (float(s.z0[0]) - s.pole_z(q)) / thickness(s)


def _scale(s, p_ref):
    n = s.n_free
    return np.concatenate([np.full(n, np.sqrt(n)), [p_ref]])


def follow(s, *, ds=0.004, ds_max=0.015, max_steps=4000, p_drop=0.03, wbar_past=None,
           p_low=None, wbar_max=60.0, tol=None):
    """The equilibrium branch from the rest state through the fold.

    Stops after the fold when p has dropped below (1 - p_drop) p_max (knockdown runs), or, when
    ``p_low`` is given, when p < p_low (barrier runs); always when the pole deflection exceeds
    ``wbar_max`` thicknesses. Returns a PressureVolumePath plus the scale used."""
    pc = dome.p_classic(s.EB)
    info = dict(p_max=-np.inf, passed=False)

    def stop(q, p):
        if p >= info["p_max"]:
            info["p_max"] = p
        elif p < info["p_max"] * (1.0 - 1e-9):
            info["passed"] = True
        if wbar(s, q) > wbar_max:
            return True
        if not info["passed"]:
            return False
        if p_low is not None:
            return p < p_low
        if wbar_past is not None:
            return False
        return p < (1.0 - p_drop) * info["p_max"]

    path = dome.follow_pressure_branch(s, np.zeros(s.n_free), 0.0, np.zeros(s.n_free), p_ref=pc,
                                       ds=ds, ds_max=ds_max, max_steps=max_steps, stop=stop,
                                       direction_p=1.0, tol=tol)
    return path, _scale(s, pc)


def locate(s, path, scale, k, fn):
    """The point between branch points k and k + 1 where fn(z, t) changes sign (on the curve)."""
    pv = dome._PVpos(s)
    zk, tk = path.curve.z[k], path.curve.t[k]
    tu = (tk / scale) / np.linalg.norm(tk / scale)
    h = float(tu @ ((path.curve.z[k + 1] - zk) / scale))
    tol = 1e-9 * max(1.0, (s.N / 200.0) ** 2)
    z, t, _ = locate_on_curve(pv.residual, pv.jacobian, zk, tk, h, fn, scale=scale, tol=tol)
    return z, t


def fold(s, path, scale):
    """The first maximum of p on the branch: (p_max, q at the fold, index k of the bracket start)."""
    dpds = path.curve.t[:, -1]
    ks = np.nonzero((dpds[:-1] > 0) & (dpds[1:] <= 0))[0]
    if not len(ks):
        raise RuntimeError("no fold on the followed branch")
    k = int(ks[0])
    z, _ = locate(s, path, scale, k, lambda z, t: t[-1])
    return float(z[-1]), z[:-1], k


def state_at(s, path, scale, p_target, descending: bool):
    """The branch state at pressure p_target: on the rising part (prebuckled minimum) or on the
    descending part after the fold (transition state). Located on the curve, then polished by
    Newton at fixed p."""
    P = path.p
    _, _, kf = fold(s, path, scale)
    if descending:
        ks = [k for k in range(kf + 1, len(P) - 1) if (P[k] - p_target) * (P[k + 1] - p_target) <= 0]
    else:
        ks = [k for k in range(0, kf + 1) if (P[k] - p_target) * (P[k + 1] - p_target) <= 0]
    if not ks:
        raise ValueError(f"p = {p_target:.6g} is not on the {'descending' if descending else 'rising'} part")
    k = ks[0]
    z, _ = locate(s, path, scale, k, lambda z, t: z[-1] - p_target)
    q, _ = dome.newton_at_pressure(s, z[:-1], p_target, gtol=dome.gtol_of(s, p_target))
    if q is None:
        raise RuntimeError(f"Newton polish failed at p = {p_target:.6g}")
    return q


def maxima(s, path, scale):
    """Every local maximum of p along the followed branch: list of (p, q, k)."""
    dpds = path.curve.t[:, -1]
    out = []
    for k in np.nonzero((dpds[:-1] > 0) & (dpds[1:] <= 0))[0]:
        z, _ = locate(s, path, scale, int(k), lambda z, t: t[-1])
        out.append((float(z[-1]), z[:-1], int(k)))
    return out


def knockdown(s, wbar_max=15.0, p_drop=0.5, **kw):
    """p_max/p_c of a shell as the paper defines it: the largest pressure attained along the
    equilibrium path (Lee et al. 2016, Sec. 3.2: "the maximum pressure attained in the analysis"),
    here over pole deflections w̄ <= wbar_max, the branch being followed until p falls below
    p_drop times the largest p seen. Also the first maximum (the first fold) when they differ."""
    t0 = time.time()
    path, scale = follow(s, wbar_max=wbar_max, p_drop=p_drop, **kw)
    mx = maxima(s, path, scale)
    if not mx:
        raise RuntimeError("no maximum of p on the followed branch")
    pc = dome.p_classic(s.EB)
    p1, q1, _ = mx[0]
    pg, qg, _ = max(mx, key=lambda m: m[0])
    return dict(kappa=pg / pc, wbar_fold=wbar(s, qg), kappa_first=p1 / pc, wbar_first=wbar(s, q1),
                n_max=len(mx), steps=len(path.p), wall=time.time() - t0,
                strain_fold=s.max_membrane_strain(qg), wbar_end=wbar(s, path.q[-1]),
                p_end=float(path.p[-1]) / pc)
