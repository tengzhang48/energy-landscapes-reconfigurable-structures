"""Discrete elastic rod against closed-form solutions.

1. Which stiffness resists which bending: circular arcs bent in the plane of
   the ribbon (about the normal m_1) and out of it (about the width m_2).
2. Uniform twist of a straight rod (GJ), beyond one full turn.
3. Helices with the material normal along the principal normal and along the
   binormal: bending and twist together, with a non-zero reference twist.
4. The clamped-clamped planar elastica under end-shortening (midpoint height,
   axial force, energy) against the elliptic-integral solution, N = 50 to 800.
5. Euler buckling of the clamped strip: the load at which the straight strip
   loses stability against 4 pi^2 EI2 / L^2.

Prints every number and writes results/closed_form.json.

    PYTHONPATH=src python verification/discrete_elastic_rod/check_A_closed_form.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipe, ellipk

import reconfig.jax as rj  # noqa: F401  (64-bit)
import jax
import jax.numpy as jnp

from reconfig.jax.hessian import count_below, sparse_hessian
from reconfig.jax.newton import newton_minimize
from reconfig.models.discrete_elastic_rod import (ClampedEnds, RibbonRod, banded_plan, mid_values,
                                                 pack, rotation_y)

HERE = Path(__file__).resolve().parent
# The ribbon of the example: E W h^3/12 etc. with E = 100 MPa, W = 0.2 m, h = 0.01 m
EI2 = 100e6 * 0.2 * 0.01 ** 3 / 12.0
STIFF = dict(EA=100e6 * 0.2 * 0.01, EI1=400.0 * EI2, EI2=EI2, GJ=1.4562 * EI2)


def rod_of(n, length=1.0):
    return RibbonRod(n_nodes=n, length=length, **STIFF)


def arcs(n=101, kappa=2.0):
    rod = rod_of(n)
    s = np.linspace(0.0, 1.0, n)
    R = 1.0 / kappa
    out = {}
    # out of plane: centreline in the x-z plane, width along y (m_2 = -e_y), normal in the x-z plane
    X = np.stack([R * np.sin(s / R), 0 * s, R * (1 - np.cos(s / R))], 1)
    t = np.diff(X, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    m1 = np.cross(np.tile([0.0, -1.0, 0.0], (n - 1, 1)), t)
    q = pack(X, rod.theta_from_frames(X, m1))
    out["out_of_plane"] = {k: float(v) for k, v in rod.energy_terms(q).items()}
    # in plane: centreline in the x-y plane, normal e_z
    X = np.stack([R * np.sin(s / R), R * (1 - np.cos(s / R)), 0 * s], 1)
    q = pack(X, rod.theta_from_frames(X, np.tile([0.0, 0.0, 1.0], (n - 1, 1))))
    out["in_plane"] = {k: float(v) for k, v in rod.energy_terms(q).items()}
    # nodes at arc spacing l on the circle: turning angle phi = l / R at each interior node,
    # discrete curvature 2 tan(phi / 2) / l (Voronoi length l)
    l = 1.0 / (n - 1)
    phi = l / R
    kd = 2 * np.tan(phi / 2) / l
    out["expected_bend2_discrete"] = 0.5 * EI2 * kd ** 2 * l * (n - 2)
    out["expected_bend1_discrete"] = 0.5 * STIFF["EI1"] * kd ** 2 * l * (n - 2)
    out["continuum_bend2"] = 0.5 * EI2 * kappa ** 2 * 1.0
    out["continuum_bend1"] = 0.5 * STIFF["EI1"] * kappa ** 2 * 1.0
    return out


def uniform_twist(n=101, turns=1.5):
    rod = rod_of(n)
    s = np.linspace(0.0, 1.0, n)
    phi = 2 * np.pi * turns
    q = pack(np.stack([s, 0 * s, 0 * s], 1), np.linspace(0.0, phi, n - 1))
    # twist per node phi/(N-2) over N-2 interior nodes of Voronoi length l
    l = 1.0 / (n - 1)
    expected = 0.5 * STIFF["GJ"] * (phi / ((n - 2) * l)) ** 2 * l * (n - 2)
    return dict(energy=float(rod.energy(q)), expected=expected,
                continuum=0.5 * STIFF["GJ"] * phi ** 2 / 1.0)


def helix(n, normal="principal"):
    """Helix with axis e_x, one turn over L = 1; m_1 along the principal normal or the binormal."""
    rod = rod_of(n)
    c = 1.0 / (2 * np.pi)
    a = 0.1
    b = np.sqrt(c * c - a * a)
    kap, tor = a / c ** 2, b / c ** 2
    s = np.linspace(0.0, 1.0, n)
    X = np.stack([b * s / c, a * np.cos(s / c), a * np.sin(s / c)], 1)
    sm = 0.5 * (s[1:] + s[:-1])
    T = np.stack([np.full_like(sm, b / c), -a / c * np.sin(sm / c), a / c * np.cos(sm / c)], 1)
    Nn = np.stack([0 * sm, -np.cos(sm / c), -np.sin(sm / c)], 1)
    B = np.cross(T, Nn)
    m1 = Nn if normal == "principal" else B
    q = pack(X, rod.theta_from_frames(X, m1))
    terms = {k: float(v) for k, v in rod.energy_terms(q).items()}
    st = rod.strains(q)
    if normal == "principal":   # Darboux along m_1 = N: 0; along m_2 = B: kappa; twist: torsion
        cont = dict(bend1=0.0, bend2=0.5 * EI2 * kap ** 2, twist=0.5 * STIFF["GJ"] * tor ** 2)
    else:                       # m_1 = B: kappa; m_2 = -N: 0
        cont = dict(bend1=0.5 * STIFF["EI1"] * kap ** 2, bend2=0.0, twist=0.5 * STIFF["GJ"] * tor ** 2)
    # the interior nodes carry the length (N - 2) l: compare energy per unit length
    lint = (n - 2) / (n - 1)
    terms = {k: v / lint for k, v in terms.items()}
    return dict(n=n, terms=terms, continuum=cont, kappa=kap, torsion=tor,
                tau_mean=float(np.mean(st["tau"])), kappa1_mean=float(np.mean(st["kappa1"])),
                kappa2_mean=float(np.mean(st["kappa2"])),
                ref_twist_max=float(np.max(np.abs(st["ref_twist"]))))


def elastica_exact(dl):
    """Clamped-clamped first-mode elastica, end-shortening dl (per unit length):
    returns z(1/2)/L, P L^2/EI and U L/EI."""
    m = brentq(lambda m: 2 * ellipe(m) / ellipk(m) - 2 + dl, 1e-14, 0.999)
    k, K, Ek = np.sqrt(m), ellipk(m), ellipe(m)
    lam = 4 * K
    U = 0.5 * 4 * lam ** 2 * m * (4 * (Ek - (1 - m) * K) / m / lam)
    return dict(zmid=k / K, P=16 * K * K, U=U)


def clamped_problem(n):
    rod = rod_of(n)
    cl = ClampedEnds(rod)

    def energy(u, dL, dW, alpha):
        fixed = cl.end_values(jnp.zeros(3), rotation_y(alpha), jnp.array([1.0 - dL, -dW, 0.0]), jnp.eye(3))
        return rod.energy(cl.assemble(u, fixed))

    return rod, cl, energy, banded_plan(cl.n_free, 10)


def planar_elastica(n, dl):
    rod, cl, energy, plan = clamped_problem(n)
    s = np.linspace(0.0, 1.0, n)
    A = (2 / np.pi) * np.sqrt(dl)
    X = np.stack([s * (1 - dl), 0 * s, 0.5 * A * (1 - np.cos(2 * np.pi * s))], 1)
    q0 = pack(X, rod.theta_from_frames(X, np.tile([0.0, 0.0, 1.0], (n - 1, 1))))
    u0 = jnp.asarray(np.asarray(q0)[cl.free_index])
    args = (dl, 0.0, 0.0)
    # the gradient's round-off floor grows like EI1 / l^2: scale the tolerance with N
    r = newton_minimize(energy, u0, plan, args=args, gtol=1e-7 * (n / 200) ** 2, radius=0.05)
    fixed = cl.end_values(jnp.zeros(3), rotation_y(0.0), jnp.array([1.0 - dl, 0.0, 0.0]), jnp.eye(3))
    q = cl.assemble(jnp.asarray(r.x), fixed)
    P = float(jax.grad(energy, argnums=1)(jnp.asarray(r.x), *args))     # dE/d(dL) = axial force
    H = sparse_hessian(energy, jnp.asarray(r.x), plan, args)
    return dict(n=n, dl=dl, converged=r.converged, steps=r.steps, grad_max=r.grad_max,
                zmid=float(mid_values(rod, q)["z_mid"]), P=P / EI2, U=r.energy / EI2,
                index=count_below(H, 0.0))


def euler_buckling(n):
    """Lowest Hessian eigenvalue of the straight compressed strip against dL; its root gives P_c."""
    rod, cl, energy, plan = clamped_problem(n)
    s = np.linspace(0.0, 1.0, n)

    def lowest(dl):
        X = np.stack([s * (1 - dl), 0 * s, 0 * s], 1)
        q0 = pack(X, np.zeros(n - 1))
        u0 = jnp.asarray(np.asarray(q0)[cl.free_index])
        r = newton_minimize(energy, u0, plan, args=(dl, 0.0, 0.0), gtol=1e-7 * (n / 200) ** 2)
        H = sparse_hessian(energy, jnp.asarray(r.x), plan, (dl, 0.0, 0.0)).toarray()
        w, V = np.linalg.eigh(H)
        P = float(jax.grad(energy, argnums=1)(jnp.asarray(r.x), dl, 0.0, 0.0))
        return w[0], P, r.x, V[:, 0]

    Pc_guess = 4 * np.pi ** 2 * EI2
    dl_guess = Pc_guess / STIFF["EA"]
    dl_c = brentq(lambda d: lowest(d)[0], 0.5 * dl_guess, 1.5 * dl_guess, xtol=1e-15, rtol=1e-13)
    w, P, x, v = lowest(dl_c)
    # mode shape: z displacement of the free nodes, against 1 - cos(2 pi s / L)
    free = cl.free_index
    zi = np.array([j for j, k in enumerate(free) if k % 4 == 2 and k < 4 * (n - 1)])
    nodes = np.array([free[j] // 4 for j in zi])
    vz = v[zi]
    shape = 1 - np.cos(2 * np.pi * s[nodes])
    corr = abs(np.dot(vz, shape)) / (np.linalg.norm(vz) * np.linalg.norm(shape))
    return dict(n=n, dl_c=dl_c, P_c=P, P_c_over_EI2=P / EI2, euler=4 * np.pi ** 2,
                euler_Leff=4 * np.pi ** 2 / (1 - 1 / (n - 1)) ** 2, mode_correlation=float(corr),
                z_fraction=float(np.linalg.norm(vz) / np.linalg.norm(v)))


def main():
    out = {}
    a = arcs()
    out["arcs"] = a
    print("1. arcs (N = 101, curvature 2/m):")
    print(f"   out of plane: bend2 = {a['out_of_plane']['bend2']:.9g} (discrete exact {a['expected_bend2_discrete']:.9g},"
          f" continuum {a['continuum_bend2']:.6g}); bend1 = {a['out_of_plane']['bend1']:.3g}; twist = {a['out_of_plane']['twist']:.3g}")
    print(f"   in plane:     bend1 = {a['in_plane']['bend1']:.9g} (discrete exact {a['expected_bend1_discrete']:.9g},"
          f" continuum {a['continuum_bend1']:.6g}); bend2 = {a['in_plane']['bend2']:.3g}; twist = {a['in_plane']['twist']:.3g}")
    t = uniform_twist()
    out["twist"] = t
    print(f"2. uniform twist, 1.5 turns: E = {t['energy']:.12g}, expected {t['expected']:.12g} (continuum {t['continuum']:.6g})")
    out["helix"] = {}
    print("3. helices (one turn, kappa = 3.95, torsion = 4.90): energy terms against the continuum")
    for normal in ("principal", "binormal"):
        rows = [helix(n, normal) for n in (51, 101, 201, 401)]
        out["helix"][normal] = rows
        for r in rows:
            c = r["continuum"]
            print(f"   m1 = {normal:9s} N = {r['n']:3d}: bend1 {r['terms']['bend1']:.6g} ({c['bend1']:.6g}), "
                  f"bend2 {r['terms']['bend2']:.6g} ({c['bend2']:.6g}), twist {r['terms']['twist']:.6g} ({c['twist']:.6g}); "
                  f"mean tau {r['tau_mean']:.5f} (torsion {r['torsion']:.5f}), max |ref twist| {r['ref_twist_max']:.3g}")
    out["elastica"] = {}
    print("4. clamped-clamped elastica (dW = 0, alpha = 0) against the exact solution")
    for dl in (0.1, 0.4):
        ex = elastica_exact(dl)
        rows = []
        for n in (50, 100, 200, 400, 800):
            r = planar_elastica(n, dl)
            le = 1 - 1 / (n - 1)                 # clamp at the middle of each end edge
            exl = elastica_exact(dl / le)
            # and the axial strain: arc length shortened by (P / EA) (L_eff - dL) to first order
            ell = le - r["P"] * EI2 / STIFF["EA"] * (le - dl)
            # end distance between the effective clamps: le - dl; shortening ratio (ell - le + dl) / ell
            exe = elastica_exact((ell - le + dl) / ell)
            r.update(exact=ex, exact_Leff=dict(zmid=exl["zmid"] * le, P=exl["P"] / le ** 2, U=exl["U"] / le),
                     exact_Leff_ext=dict(zmid=exe["zmid"] * ell, P=exe["P"] / ell ** 2))
            rows.append(r)
            print(f"   dL/L = {dl}: N = {n:3d}: z(1/2)/L = {r['zmid']:.6f} (exact {ex['zmid']:.6f}; L-dl {r['exact_Leff']['zmid']:.6f}),"
                  f" P L^2/EI2 = {r['P']:.5f} ({ex['P']:.5f}; {r['exact_Leff']['P']:.5f}),"
                  f" E/(EI2/L) = {r['U']:.5f} ({ex['U']:.5f}; {r['exact_Leff']['U']:.5f}), index {r['index']}, {r['steps']} Newton steps")
            print(f"        with the axial strain too: z(1/2)/L {r['exact_Leff_ext']['zmid']:.6f} (difference {r['zmid'] - r['exact_Leff_ext']['zmid']:+.2e}),"
                  f" P L^2/EI2 {r['exact_Leff_ext']['P']:.5f} (difference {r['P'] - r['exact_Leff_ext']['P']:+.2e})")
        out["elastica"][str(dl)] = rows
    out["euler"] = []
    print("5. Euler buckling of the clamped strip (straight strip, lowest Hessian eigenvalue = 0)")
    for n in (50, 100, 200, 400):
        r = euler_buckling(n)
        out["euler"].append(r)
        print(f"   N = {n:3d}: P_c L^2/EI2 = {r['P_c_over_EI2']:.6f} (4 pi^2 = {r['euler']:.6f}; with L - dl: {r['euler_Leff']:.6f});"
              f" mode: z fraction {r['z_fraction']:.6f}, correlation with 1 - cos 2 pi s/L {r['mode_correlation']:.6f}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "closed_form.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
