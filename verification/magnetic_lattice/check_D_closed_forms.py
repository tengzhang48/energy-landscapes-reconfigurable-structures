"""Check D: the magnetic lattice against closed-form solutions.

    PYTHONPATH=src python verification/magnetic_lattice/check_D_closed_forms.py

1. Homogeneous deformations (stretch, shear, both, rigid rotation) of a block of distorted
   elements: the lattice energy minus its constant 3G/2 V0 must equal V0 W(F) with
   W = G/2 (I1 - 3) - G ln J + lambda/2 (ln J)^2, exactly (a patch test).
2. Bending of a strip in plane strain (y fixed), small strain: the bending stiffness per
   unit length from the energy difference of two strip lengths (which removes the end
   effects) against E' w t^3 / 12, E' = 4 G (lambda + G) / (lambda + 2 G), for the paper's
   element length (0.03 mm) and for longer and shorter elements, for the segment
   (t = 0.18 mm) and the crease (t = 0.09 mm). The fully integrated trilinear element is
   too stiff in bending by about (G / E')(a / t)^2 (parasitic shear); this measures it.
3. Magnetic torque on a uniformly magnetised straight strip in a uniform field: rigidly
   rotated by psi, its magnetic energy must be -b G V cos(theta_r + psi - phi), and the
   torque -dE/dpsi = -b G V sin(theta_r + psi - phi).
4. A magnetised cantilever (remanence along the strip, field across it, small field):
   for a uniformly magnetised strip the magnetic energy is -b G A n_phi . (x_tip - x_root)
   (divergence theorem), i.e. a tip force b G A; the tip deflection is compared with
   Euler-Bernoulli and Timoshenko beams in plane strain.
5. The automatic gradient of the ribbon's total energy against central differences.

Writes results/check_D_closed_forms.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))

import reconfig.jax as rj  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models import magnetic_lattice as ml  # noqa: E402

G, LAM, RHO = 7200.0, 72000.0, 20.0
EP = 4 * G * (LAM + G) / (LAM + 2 * G)      # plane-strain modulus


def box_mesh(xs, ys, zs):
    """Structured hexahedral mesh on the grid xs x ys x zs (C3D8 order)."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    idx = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    X = np.array([(x, y, z) for x in xs for y in ys for z in zs])
    H = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                H.append([idx[i, j, k], idx[i + 1, j, k], idx[i + 1, j + 1, k], idx[i, j + 1, k],
                          idx[i, j, k + 1], idx[i + 1, j, k + 1], idx[i + 1, j + 1, k + 1], idx[i, j + 1, k + 1]])
    return X, np.array(H)


def W(F):
    J = np.linalg.det(F)
    return 0.5 * G * (np.trace(F.T @ F) - 3) - G * np.log(J) + 0.5 * LAM * np.log(J) ** 2


def homogeneous():
    rng = np.random.default_rng(3)
    X, H = box_mesh(np.linspace(0, 1.2, 5), np.linspace(0, 0.9, 4), np.linspace(0, 0.6, 3))
    X = X + 0.04 * rng.standard_normal(X.shape)            # distorted elements
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    V0 = float(np.sum(lat.v0))
    c, s = np.cos(0.7), np.sin(0.7)
    cases = {"uniaxial stretch": np.diag([1.3, 1.0, 1.0]), "compression": np.diag([0.7, 1.05, 1.1]),
             "simple shear": np.array([[1, 0.4, 0], [0, 1, 0], [0, 0, 1.0]]),
             "general": np.eye(3) + 0.25 * rng.standard_normal((3, 3)),
             "rigid rotation": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])}
    out = {}
    for name, F in cases.items():
        x = X @ F.T + np.array([0.3, -0.2, 0.5])
        E = float(lat.elastic_energy(jnp.asarray(x))) - 1.5 * G * V0
        ref = V0 * W(F)
        out[name] = dict(lattice=E, closed_form=ref, abs_diff=abs(E - ref), scale=1.5 * G * V0)
        print(f"  {name:17s} lattice {E: .10e}   V0 W(F) {ref: .10e}   |diff| {abs(E - ref):.1e} "
              f"(of 3G/2 V0 = {1.5 * G * V0:.3e})")
    return out


def strip(L, t, a, dz=0.3, w=1.0):
    n = int(round(L / a))
    X, H = box_mesh(np.linspace(-L / 2, L / 2, n + 1), np.array([-w / 2, w / 2]),
                    np.linspace(-t / 2, t / 2, int(round(t / dz)) + 1))
    return X, H


def bending_energy(L, t, a, kappa, dz=0.3):
    """Minimum energy of a strip with its end faces turned rigidly to the pure-bending arc."""
    X, H = strip(L, t, a, dz=dz)
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    end = np.isclose(np.abs(X[:, 0]), L / 2)
    R = 1.0 / kappa
    Xt = X.copy()
    th = kappa * X[:, 0]
    Xt[:, 0] = (R + X[:, 2]) * np.sin(th)
    Xt[:, 2] = (R + X[:, 2]) * np.cos(th) - R
    free = np.where(~end)[0]
    base = jnp.asarray(np.where(end[:, None], Xt, X))
    fn = jnp.asarray(free)

    def energy(u):
        x = base.at[fn, 0].set(u[0::2]).at[fn, 2].set(u[1::2])
        return lat.elastic_energy(x)

    u0 = jnp.asarray(Xt[free][:, [0, 2]].ravel())              # start from the arc itself
    fid = -np.ones(len(X), int)
    fid[free] = np.arange(len(free))
    plan = rj.plan_sparse_hessian([fid[H]], len(free), dof=2)
    u, gmax, steps = rj.newton_refine(energy, u0, plan, gtol=1e-9 * G * dz * dz, max_steps=30)
    E = float(energy(jnp.asarray(u))) - 1.5 * G * float(np.sum(lat.v0))
    return E, gmax


def bending():
    """Element length a along the strip and layer height dz; the paper's mesh is a = dz = 0.3 (0.03 mm)."""
    out = {}
    cases = {"segment 0.18 mm": (1.8, [(0.6, 0.3), (0.3, 0.3), (0.15, 0.3), (0.3, 0.15), (0.15, 0.15), (0.1, 0.1)]),
             "crease 0.09 mm": (0.9, [(0.6, 0.3), (0.3, 0.3), (0.15, 0.3), (0.15, 0.15), (0.1, 0.1), (0.075, 0.075)])}
    for label, (t, meshes) in cases.items():
        kappa = 2e-3 / t                                       # surface strain 1e-3
        I = 1.0 * t ** 3 / 12
        out[label] = {}
        for a, dz in meshes:
            E1, g1 = bending_energy(15.0, t, a, kappa, dz)
            E2, g2 = bending_energy(30.0, t, a, kappa, dz)
            EI = 2 * (E2 - E1) / (kappa ** 2 * 15.0)
            ratio = EI / (EP * I)
            out[label][f"a={a},dz={dz}"] = dict(a=a, dz=dz, EI_lattice=EI, EI_closed=EP * I, ratio=ratio)
            print(f"  {label}, element length {a * 0.1:.4f} mm, layer {dz * 0.1:.4f} mm: EI lattice / E'I = {ratio:.5f}")
    return out


def torque():
    X, H = strip(18.7, 1.8, 0.3, w=8.2)
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    V = float(np.sum(lat.v0))
    th_r, phi, b = np.deg2rad(110.0), np.deg2rad(30.0), 0.01
    rhat = np.tile([np.cos(th_r), 0.0, np.sin(th_r)], (len(H), 1))
    c = lat.magnetic_coefficients(rhat)
    h = ml.field_vector(b, phi)
    pivot = np.array([3.0, 0.0, -1.0])
    out, worst_E, worst_T = {}, 0.0, 0.0

    def Em(psi):
        cps, sps = jnp.cos(psi), jnp.sin(psi)
        d = jnp.asarray(X - pivot)
        x = jnp.stack([d[:, 0] * cps - d[:, 2] * sps, d[:, 1], d[:, 0] * sps + d[:, 2] * cps], axis=1) + pivot
        return ml.magnetic_energy(x, c, h)

    for psi_deg in (0.0, 30.0, 75.0, 140.0, 200.0, 290.0):
        psi = np.deg2rad(psi_deg)
        E = float(Em(psi))
        T = -float(jax.grad(Em)(psi))
        E_ref = -b * G * V * np.cos(th_r + psi - phi)
        T_ref = -b * G * V * np.sin(th_r + psi - phi)
        worst_E = max(worst_E, abs(E - E_ref) / (b * G * V))
        worst_T = max(worst_T, abs(T - T_ref) / (b * G * V))
        out[psi_deg] = dict(energy=E, energy_closed=E_ref, torque=T, torque_closed=T_ref)
        print(f"  psi = {psi_deg:5.1f} deg: E {E: .8e} vs {E_ref: .8e};  torque {T: .8e} vs {T_ref: .8e}")
    net = np.asarray(c).sum()
    print(f"  largest differences relative to b G V: energy {worst_E:.1e}, torque {worst_T:.1e}; "
          f"net magnetic force coefficient sum c_a = {net:.1e}")
    return dict(cases=out, worst_energy=worst_E, worst_torque=worst_T, net_force=float(net))


def cantilever():
    L, t, w, a = 18.6, 1.8, 1.0, 0.3
    n = int(round(L / a))
    X, H = box_mesh(np.linspace(0, L, n + 1), np.array([-w / 2, w / 2]), np.linspace(-t / 2, t / 2, 7))
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    rhat = np.tile([1.0, 0.0, 0.0], (len(H), 1))
    c = lat.magnetic_coefficients(rhat)
    b = 1e-6
    h = ml.field_vector(b, np.pi / 2)
    clamp = np.isclose(X[:, 0], 0.0)
    free = np.where(~clamp)[0]
    fn = jnp.asarray(free)
    base = jnp.asarray(X)

    def energy(u):
        x = base.at[fn, 0].set(u[0::2]).at[fn, 2].set(u[1::2])
        return lat.elastic_energy(x) + ml.magnetic_energy(x, c, h)

    fid = -np.ones(len(X), int)
    fid[free] = np.arange(len(free))
    plan = rj.plan_sparse_hessian([fid[H]], len(free), dof=2)
    u, gmax, _ = rj.newton_refine(energy, jnp.asarray(X[free][:, [0, 2]].ravel()), plan, gtol=1e-9, max_steps=30)
    x = np.asarray(base.at[fn, 0].set(u[0::2]).at[fn, 2].set(u[1::2]))
    tip = np.isclose(X[:, 0], L) & np.isclose(X[:, 2], 0.0)
    delta = float(np.mean(x[tip, 2] - X[tip, 2]))
    F = b * G * w * t
    I = w * t ** 3 / 12
    d_eb = F * L ** 3 / (3 * EP * I)
    d_ti = d_eb + F * L / (5 / 6 * G * w * t)
    c_end = float(np.asarray(c)[np.isclose(X[:, 0], L)].sum())
    print(f"  tip force from the free-end coefficients: {b * c_end:.6e} (b G A = {F:.6e})")
    print(f"  tip deflection: lattice {delta:.6e}; Euler-Bernoulli {d_eb:.6e} (ratio {delta / d_eb:.4f}); "
          f"Timoshenko {d_ti:.6e} (ratio {delta / d_ti:.4f})")
    return dict(lattice=delta, euler_bernoulli=d_eb, timoshenko=d_ti, ratio_eb=delta / d_eb,
                ratio_timoshenko=delta / d_ti, tip_force=b * c_end, bGA=F)


def gradient():
    import ribbon as rb
    r = rb.Ribbon(n_y=1, mode="xyz")
    rng = np.random.default_rng(5)
    X = r.compressed_flat()
    s = (X[:, 0] - X[:, 0].min()) / np.ptp(X[:, 0])
    X[:, 2] += 12.0 * np.sin(np.pi * s) ** 2 + 0.05 * rng.standard_normal(len(X))
    X[:, 2] += (rb.WALL["z"] + 0.12) - X[:, 2].min()
    u = r.u_of(X)
    h, c = r.field(0.01, 50.0), r.coeff["left"]
    g = np.asarray(r.grad_jit(u, h, c))
    worst = 0.0
    for k in range(6):
        d = rng.standard_normal(u.size)
        d /= np.linalg.norm(d)
        eps = 1e-4
        fd = (float(r.energy_jit(u + eps * d, h, c)) - float(r.energy_jit(u - eps * d, h, c))) / (2 * eps)
        ad = float(g @ d)
        rel = abs(fd - ad) / abs(ad)
        worst = max(worst, rel)
        print(f"  direction {k}: automatic {ad: .10e}  central difference {fd: .10e}  rel {rel:.1e}")
    return dict(worst_relative=worst)


def main():
    res = {}
    print("1. homogeneous deformations")
    res["homogeneous"] = homogeneous()
    print("2. bending in plane strain")
    res["bending"] = bending()
    print("3. magnetic torque, rigid rotation")
    res["torque"] = torque()
    print("4. magnetised cantilever, small field")
    res["cantilever"] = cantilever()
    print("5. gradient of the ribbon energy")
    res["gradient"] = gradient()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "check_D_closed_forms.json").write_text(json.dumps(res, indent=1, default=float))
    hom_ok = all(v["abs_diff"] < 1e-9 * v["scale"] for v in res["homogeneous"].values())
    b_seg = res["bending"]["segment 0.18 mm"]
    b_cr = res["bending"]["crease 0.09 mm"]
    # converges to the closed form when both a and dz shrink; the paper's mesh within 2 % (segment)
    bend_ok = abs(b_seg["a=0.3,dz=0.3"]["ratio"] - 1) < 0.02 and abs(b_seg["a=0.1,dz=0.1"]["ratio"] - 1) < 0.005 \
        and abs(b_cr["a=0.075,dz=0.075"]["ratio"] - 1) < abs(b_cr["a=0.3,dz=0.3"]["ratio"] - 1)
    tq_ok = res["torque"]["worst_energy"] < 1e-12 and res["torque"]["worst_torque"] < 1e-12
    cant_ok = abs(res["cantilever"]["ratio_timoshenko"] - 1) < 0.02
    grad_ok = res["gradient"]["worst_relative"] < 1e-6
    print("\nchecks:")
    for n, ok in [("homogeneous deformations (patch test)", hom_ok),
                  ("bending stiffness: segment within 2 % at the paper's mesh, converging to E'I", bend_ok),
                  ("magnetic energy and torque of a rotated strip", tq_ok),
                  ("cantilever tip deflection within 2 % of Timoshenko", cant_ok),
                  ("automatic gradient vs central differences", grad_ok)]:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    return res


if __name__ == "__main__":
    main()
