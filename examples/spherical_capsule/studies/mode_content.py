"""Legendre content of the transition state at fixed pressure near the first bifurcation of the sphere.

The transition state is the one of run.py (branch 2, index 1 under pressure control, nearest the sphere); its normal
displacement from the discrete sphere at the same pressure is fitted by Legendre polynomials P_0..P_16 in the polar
angle (least squares over the nodes, weighted by the rest area). Printed: the coefficients c_l of the degrees named
and the fractions of sum c_l^2 2/(2l+1) over l >= 2 (l = 0 is a volume change, l = 1 a translation). Used in the
README (Part 2, section 4) for the exponent of the barrier near the bifurcation: an even degree has a term cubic in
the amplitude (the integral of P_l^3 is non-zero), an odd degree has none.

    python studies/mode_content.py      # N = 200, about a minute on one core
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import run as R  # noqa: E402
from capsule import centroid_z, p_cb, sphere_at_pressure  # noqa: E402
from landscape import states_at_pressure  # noqa: E402


def coeffs(s, q_ref, dq, lmax=16):
    r, z = s.shape(q_ref)
    zc = centroid_z(s, q_ref)
    th = np.arctan2(r, -(z - zc))
    erho = np.column_stack([np.sin(th), -np.cos(th)])
    rr, zz = s.full_x(np.asarray(dq))
    d = np.column_stack([np.asarray(rr) - s.r0, np.asarray(zz) - s.z0])
    un = np.sum(d * erho, axis=1)
    x = np.cos(th)
    A = np.column_stack([np.polynomial.legendre.legval(x, np.eye(lmax + 1)[l]) for l in range(lmax + 1)])
    w = np.sqrt(np.maximum(s.A_node, 1e-300))
    c, *_ = np.linalg.lstsq(A * w[:, None], un * w, rcond=None)
    e = c ** 2 * 2.0 / (2 * np.arange(lmax + 1) + 1)
    return c, e / e[2:].sum()          # fractions over l >= 2 (l = 0: volume change, l = 1: translation)


for l in (2, 3, 4, 5, 6):
    xg, wg = np.polynomial.legendre.leggauss(50)
    print(f"integral of P_{l}^3 over [-1, 1]: {np.sum(wg * np.polynomial.legendre.legval(xg, np.eye(l + 1)[l]) ** 3):.6f}")
for EB, fs, ls in ((0.01, (0.97, 0.99, 0.998), (2, 3, 4)), (0.001, (0.99,), (4, 5, 6))):
    c, st = R.case(EB, 200, search=False, saddles=False, verbose=False)
    s = st["s"]
    pc = p_cb(EB)
    for f in fs:
        p = f * pc
        cands = [x for x in states_at_pressure(s, st["b2"], p) if x["index_p"] == 1]
        ts = max(cands, key=lambda x: x["V"])
        qs = sphere_at_pressure(s, p)
        cl, fr = coeffs(s, qs, np.asarray(ts["q"]) - np.asarray(qs))
        big = np.argsort(-fr[2:])[:4] + 2
        print(f"E_B~ = {EB}, p/p_cb = {f}: TS v = {ts['V'] / s.V0:.5f}; amplitudes (normal displacement from the "
              f"sphere, R0) " + ", ".join(f"l={l}: {cl[l]:+.3e}" for l in ls)
              + "; fractions of sum over l>=2 of c_l^2 2/(2l+1): " + ", ".join(f"l={l}: {fr[l]:.3f}" for l in ls)
              + "; largest four: " + ", ".join(f"l={l} {fr[l]:.3f}" for l in big), flush=True)
