"""Checks of reconfig.models.axisym_solid against closed forms, and a test for volumetric locking.

A. Thick incompressible sphere (inner radius A, outer B) under internal pressure. Closed form, from radial
   equilibrium d(sigma_rr)/dr = 2 (sigma_tt - sigma_rr)/r with sigma_rr(a) = -p, sigma_rr(b) = 0,
   incompressibility r^3 - R^3 = a^3 - A^3, and sigma_tt - sigma_rr = (l/2) w'(l), where l = r/R is the hoop
   stretch and w(l) = W(l^-2, l, l):
       p = int_{l_b}^{l_a} w'(l) / (l^3 - 1) dl,   l_b^3 = 1 + (A/B)^3 (l_a^3 - 1),
   for neo-Hookean, w' = 2 mu (l - l^-5), and Gent, w' = 2 mu (l - l^-5) / (1 - (l^-4 + 2 l^2 - 3)/J_m).
   The finite element path is followed by arc length through the pressure maximum; at each point the
   pressure is compared with the closed form at the same cavity volume.
B. Volumetric locking: the same sphere and a clamped cap with the volume change taken at each Gauss point
   (an element that locks) against one volume change per element (the mean-dilatation element used here),
   as kappa/mu grows.
C. Derivatives: gradient against central finite differences; assembled sparse Hessian against the dense
   Hessian of JAX.

Run from the repository root: PYTHONPATH=src python verification/axisym_solid/check_model.py
Writes verification/axisym_solid/results/checks.json.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from scipy.integrate import quad

import jax
import jax.numpy as jnp

from reconfig.models.axisym_solid import N_GP, AxisymSolid, spherical_cap_mesh, thick_sphere_mesh
from reconfig.volume_control import pressure_volume_path

HERE = Path(__file__).resolve().parent
A, B = 1.0, 1.2


def p_closed(la, Jm):
    lb = (1.0 + (A / B) ** 3 * (la ** 3 - 1.0)) ** (1.0 / 3.0)

    def wp(l):
        base = 2.0 * (l - l ** -5)
        return base if Jm is None else base / (1.0 - (l ** -4 + 2 * l ** 2 - 3.0) / Jm)

    return quad(lambda l: wp(l) / (l ** 3 - 1.0), lb, la, epsabs=1e-14, epsrel=1e-12, limit=200)[0]


class PointwiseVolume(AxisymSolid):
    """The same element with (kappa/2)(ln J)^2 at each Gauss point instead of one J_bar per element: locks."""

    def _element_energy(self, xe, dNdX, Rg, dV0, mu, Jm, kappa):
        F2 = jnp.einsum("ai,gaj->gij", xe, dNdX)
        rg = jnp.asarray(N_GP) @ xe[:, 0]
        F33 = rg / Rg
        J = (F2[:, 0, 0] * F2[:, 1, 1] - F2[:, 0, 1] * F2[:, 1, 0]) * F33
        I1 = jnp.sum(F2 ** 2, axis=(1, 2)) + F33 ** 2
        ok = J > 0
        Js = jnp.where(ok, J, 1.0)
        W, okW = self._w(Js ** (-2.0 / 3.0) * I1, mu, Jm)
        E = jnp.sum((W + 0.5 * kappa * jnp.log(Js) ** 2) * dV0)
        return jnp.where(jnp.all(ok & okW), E, jnp.inf)


def sphere_case(Jm, nt, ns, kappa, cls=AxisymSolid, la_stop=1.9):
    m = thick_sphere_mesh(A, B, nt=nt, ns=ns)
    s = cls(m, [(1.0, Jm)], kappa, cavity=[("inner", 1.0)])
    V0 = 4.0 / 3.0 * np.pi * A ** 3
    t = time.time()
    path = pressure_volume_path(s, p_ref=0.3, v_ref=V0 / 2, ds=0.02, ds_max=0.1, max_steps=2000,
                                stop=lambda q, p, V, dV: (2 * V + V0) / V0 > la_stop ** 3)
    la = ((2 * path.V + V0) / V0) ** (1.0 / 3.0)
    pc = np.array([p_closed(l, Jm) for l in la])
    pmax_cf = max(pc)
    err = float(np.max(np.abs(path.p[1:] - pc[1:])) / pmax_cf)
    i = int(np.argmax(path.p))
    return dict(Jm=Jm, nt=nt, ns=ns, kappa_ratio=kappa, element=cls.__name__, points=len(path.p),
                la_end=float(la[-1]), max_err_over_pmax=err, p_max_fe_sampled=float(path.p[i]),
                la_at_p_max_sampled=float(la[i]), seconds=time.time() - t, n_free=s.n_free)


def cap_stiffness(kappa, cls, nt=4):
    """Initial slope dp/dV of the thin clamped cap (eta = 30, theta = 60 deg, no ring): linear response."""
    m = spherical_cap_mesh(30.0, 60.0, nt=nt, base="clamped", ring=False)
    s = cls(m, [(1.0, 24.0)], kappa, cavity=[("outer", -1.0)])
    q0 = np.zeros(s.n_free)
    H = s.hessian(q0, 0.0)
    b = np.asarray(s.grad_volume(q0))
    from scipy.sparse.linalg import splu
    y = splu(H.tocsc()).solve(b)
    return float(1.0 / (b @ y))          # dp/dV = 1 / (b . H^-1 b)


def derivative_checks():
    out = {}
    rng = np.random.default_rng(1)
    for label, kw in [("cap eta 8.5 roller ring", dict(eta=8.5, theta_deg=60, base="roller", ring=True)),
                      ("cap eta 8.5 clamped no ring", dict(eta=8.5, theta_deg=60, base="clamped", ring=False))]:
        m = spherical_cap_mesh(nt=4, **kw)
        s = AxisymSolid(m, [(1.0, 24.0)], 1e4, cavity=[("outer", -1.0)])
        q = jnp.asarray(1e-3 * rng.standard_normal(s.n_free))
        d = rng.standard_normal(s.n_free)
        eps = 1e-6
        g = np.asarray(s.grad_energy(q))
        fd = (float(s.energy(q + eps * d)) - float(s.energy(q - eps * d))) / (2 * eps)
        gv = np.asarray(s.grad_volume(q))
        fdv = (float(s.volume(q + eps * d)) - float(s.volume(q - eps * d))) / (2 * eps)
        H = s.hessian(q, 0.01).toarray()
        Hd = np.asarray(jax.hessian(lambda z: s.energy(z) - 0.01 * s.volume(z))(q))
        out[label] = dict(grad_rel_err=abs(g @ d - fd) / abs(fd), vol_grad_rel_err=abs(gv @ d - fdv) / abs(fdv),
                          hess_max_abs_diff=float(np.max(np.abs(H - Hd))), hess_max_abs=float(np.max(np.abs(Hd))))
    return out


def main():
    res = dict(sphere=[], locking_sphere=[], locking_cap=[], derivatives=derivative_checks())
    for Jm in (None, 24.0):
        for nt, ns in ((2, 8), (4, 16), (8, 32)):
            r = sphere_case(Jm, nt, ns, 1e4)
            res["sphere"].append(r)
            print(f"sphere Jm={Jm} nt={nt} ns={ns} kappa/mu=1e4: max |p - p_cf| / p_max = {r['max_err_over_pmax']:.2e} "
                  f"({r['points']} points, l_a to {r['la_end']:.2f})", flush=True)
        for kap in (1e3, 1e5):
            r = sphere_case(Jm, 8, 32, kap)
            res["sphere"].append(r)
            print(f"sphere Jm={Jm} nt=8 ns=32 kappa/mu={kap:.0e}: {r['max_err_over_pmax']:.2e}", flush=True)
    for kap in (1e2, 1e3, 1e4, 1e5):
        for cls in (AxisymSolid, PointwiseVolume):
            r = sphere_case(None, 4, 16, kap, cls=cls, la_stop=1.3)
            res["locking_sphere"].append(r)
            print(f"locking sphere {cls.__name__:14s} kappa/mu={kap:.0e}: max |p - p_cf| / p_max = "
                  f"{r['max_err_over_pmax']:.3e}", flush=True)
    for kap in (1e2, 1e3, 1e4, 1e5):
        k1, k2 = cap_stiffness(kap, AxisymSolid), cap_stiffness(kap, PointwiseVolume)
        res["locking_cap"].append(dict(kappa_ratio=kap, dpdV_mean_dilatation=k1, dpdV_pointwise=k2))
        print(f"locking cap kappa/mu={kap:.0e}: initial dp/dV mean dilatation {k1:.5e}, pointwise {k2:.5e}", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "checks.json").write_text(json.dumps(res, indent=1))
    for k, v in res["derivatives"].items():
        print(k, {a: f"{b:.2e}" for a, b in v.items()})


if __name__ == "__main__":
    main()
