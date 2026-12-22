"""The co-rotational bonded-particle rod of Alkuino et al. (2026), in JAX.

This is a port of LAMMPS ``bond_style bpm/rotational`` with ``frame
average`` (the paper's central-frame method), elastic terms only: no
damping, no breaking, ``smooth no``, ``normalize no``.  References
(line numbers refer to the upstream C++ of 30 Sep 2026,
``lammps_upstream_BPM/bond_bpm_rotational.cpp`` unless noted). LAMMPS is
Copyright (2003) Sandia Corporation and distributed under the GNU General
Public License (version 2); the contributing authors of that file are Joel
Clemmer (SNL), Gabriel Alkuino and Teng Zhang (Syracuse University). This port
keeps those terms:

- ``store_bond`` (cpp:156) / ``store_data`` (cpp:221): each bond stores
  the reference length r0 and the reference unit vector r̂0 = (x2 - x1)/r0
  at creation, taken from the *global-frame* positions, pointing from the
  atom with the lower tag to the one with the higher tag (minimum image).
  Quaternions do not enter the stored reference.
- ``average_frame_forces`` (cpp:269): the force law, with the central
  frame qC = quat_average(q1, q2), the current bond vector expressed in
  it, and the swing-twist split of the two particles' orientations
  relative to qC in a bond-aligned frame.
- ``compute`` (cpp:823): how per-bond results are accumulated onto
  particles.

Conventions follow LAMMPS ``MathExtra``: a quaternion is (w, x, y, z)
with the scalar first; ``qmul`` is the Hamilton product; ``rotate(q, v)
= q ⊗ v ⊗ q*``.  EPSILON = 1e-10 as in the C++ (cpp:37).

Two models share the kinematics:

1. :meth:`BPMBonds.bpm_forces` -- the reference port of the force law,
   including its EPSILON branches.
2. :meth:`BPMBonds.bpm_energy` -- the paper's approximate bond energy
   (its Eq. 10) over positions and rotation-vector increments phi,
   q = exp(phi) ⊗ q_ref with exp a *spatial* (global-frame, left)
   rotation.  Forces/torques follow from ``jax.grad``; torques are
   -dE/dphi, the global-frame torque.  Where the C++ evaluates angles as
   ``acos`` of a clipped cosine -- whose derivative diverges at the
   reference configuration -- the energy evaluates the same angles with
   atan2-based forms that agree with the port to round-off away from the
   degenerate points but stay differentiable through them.

The stiffness mapping from the authors' cantilever input (Euler-Bernoulli
for a cylinder of length l0 and diameter d):
kr = E A/l0, ks = 12 E I/l0^3, kt = G J/l0, kb = E I/l0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

EPSILON = 1e-10          # bond_bpm_rotational.cpp:37
_SQRT2 = np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Quaternion algebra (MathExtra conventions, (w, x, y, z), Hamilton product)
# ---------------------------------------------------------------------------

def qmul(a, b):
    """Hamilton product a ⊗ b (MathExtra::quatquat, math_extra.h:660)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + bw * ax + ay * bz - az * by,
        aw * by + bw * ay + az * bx - ax * bz,
        aw * bz + bw * az + ax * by - ay * bx,
    ], axis=-1)


def qconj(q):
    return jnp.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def qrot(q, v):
    """Rotate vectors v by q: q ⊗ v ⊗ q* (MathExtra::quatrotvec, h:689)."""
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    # t = q ⊗ (0, v)
    t0 = -q1 * vx - q2 * vy - q3 * vz
    t1 = q0 * vx + q2 * vz - q3 * vy
    t2 = q0 * vy + q3 * vx - q1 * vz
    t3 = q0 * vz + q1 * vy - q2 * vx
    # c = t ⊗ q*
    return jnp.stack([
        -q1 * t0 + q0 * t1 - q3 * t2 + q2 * t3,
        -q2 * t0 + q3 * t1 + q0 * t2 - q1 * t3,
        -q3 * t0 - q2 * t1 + q1 * t2 + q0 * t3,
    ], axis=-1)


def qnormalize(q):
    val = ((q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1])
           + q[..., 2] * q[..., 2]) + q[..., 3] * q[..., 3]
    # MathExtra::qnormalize multiplies by the reciprocal; the guard only
    # replaces the (unreachable) null-quaternion infinity by 1, keeping
    # every branch finite so automatic differentiation is exact.
    return q * (1.0 / jnp.sqrt(jnp.where(val > 0.0, val, 1.0)))[..., None]


def quat_average(qa, qb):
    """Shortest-path average of two unit quaternions (bond_bpm_rotational.cpp:65).

    Negates qb when dot < 0, then normalizes (qa + qb)/|...| -- the SLERP
    midpoint t = 1/2.  The dot product is summed in the C++'s sequential
    order, so the result matches it to the last bit.
    """
    dot = ((qa[..., 0] * qb[..., 0] + qa[..., 1] * qb[..., 1])
           + qa[..., 2] * qb[..., 2]) + qa[..., 3] * qb[..., 3]
    dot = dot[..., None]
    qb_use = jnp.where(dot < 0.0, -qb, qb)
    s = 1.0 / jnp.sqrt(2.0 * (1.0 + jnp.abs(dot)))
    return qnormalize((qa + qb_use) * s)


def rotate_vec_to_z(rc):
    """Quaternion qm that takes ẑ to the direction of rc (cpp:344-364).

    Returns the branch values exactly as the C++ computes them, including
    the ``temp < 0`` clamps, the rho > EPSILON branch, and the fallback
    qm = (0, 0, 1, 0) when the first three components are all exactly
    zero (rc exactly along -ẑ).
    """
    rc_norm = _len3(rc)
    temp = jnp.maximum(rc_norm + rc[..., 2], 0.0)
    m0 = _SQRT2 * 0.5 * jnp.sqrt(temp / rc_norm)
    rho = jnp.sqrt(rc[..., 0] ** 2 + rc[..., 1] ** 2)
    temp2 = jnp.maximum(rc_norm - rc[..., 2], 0.0)
    factor = -_SQRT2 * 0.5 * jnp.sqrt(temp2 / rc_norm) / jnp.where(rho > 0.0, rho, 1.0)
    m1 = jnp.where(rho > EPSILON, factor * rc[..., 1], 0.0)
    m2 = jnp.where(rho > EPSILON, -factor * rc[..., 0], 0.0)
    degenerate = (m0 == 0.0) & (m1 == 0.0) & (m2 == 0.0)
    qm = jnp.stack([jnp.where(degenerate, 0.0, m0),
                    jnp.where(degenerate, 0.0, m1),
                    jnp.where(degenerate, 1.0, m2),
                    jnp.zeros_like(m0)], axis=-1)
    return qnormalize(qm)


def decompose_swing_twist(quat, smooth=False):
    """Wang's swing-twist split (cpp:85): quat = twist ⊗ swing, twist about ẑ.

    Returns (twist, swing).  By default the twist angle is built as in the
    C++ (psi = 2 acos(w/tmp), negated when z < 0, and zero when
    tmp = sqrt(w^2 + z^2) < EPSILON) so the returned quaternions match the
    port's arithmetic.  With ``smooth=True`` the twist is instead
    normalize((w, 0, 0, z)) -- the same quaternion to round-off (its
    components are w/tmp and z/tmp), but with a finite derivative at the
    identity, where d acos(w/tmp)/dw diverges; the energy model uses this
    so that ``jax.grad`` is exact at the reference configuration.
    """
    q0, q3 = quat[..., 0], quat[..., 3]
    if smooth:
        twist = qnormalize(jnp.stack([q0, jnp.zeros_like(q0), jnp.zeros_like(q0), q3],
                                     axis=-1))
        tmp = jnp.sqrt(q0 * q0 + q3 * q3)
        twist = jnp.where((tmp > EPSILON)[..., None], twist,
                          jnp.array([1.0, 0.0, 0.0, 0.0], dtype=twist.dtype))
    else:
        tmp = jnp.sqrt(q0 * q0 + q3 * q3)
        c = jnp.clip(jnp.where(tmp > EPSILON, q0 / jnp.where(tmp > EPSILON, tmp, 1.0), 0.0),
                     -1.0, 1.0)
        psi = 2.0 * jnp.arccos(c)
        psi = jnp.where(q3 < 0.0, -psi, psi)
        half = 0.5 * psi
        twist = jnp.stack([jnp.cos(half), jnp.zeros_like(half), jnp.zeros_like(half),
                           jnp.sin(half)], axis=-1)
    swing = qnormalize(qmul(qconj(twist), quat))
    return twist, swing


def _acos_angle(w):
    """acos limited to [-1, 1] (cpp:48)."""
    return jnp.arccos(jnp.clip(w, -1.0, 1.0))


def _dot3(a, b):
    """MathExtra::dot3 (h:329): summed left to right."""
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _len3(v):
    """MathExtra::len3 (h:299): sqrt of the left-to-right sum of squares."""
    return jnp.sqrt((v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]) + v[..., 2] * v[..., 2])


def _normalize3(v):
    """MathExtra::normalize3 (h:191): multiply by the reciprocal of the
    left-to-right norm; leave the input unchanged when it is null (the
    guard keeps the null branch finite for automatic differentiation)."""
    val = (v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]) + v[..., 2] * v[..., 2]
    return jnp.where(val > 0.0, v * (1.0 / jnp.sqrt(jnp.where(val > 0.0, val, 1.0)))[..., None],
                     v)


def _normalize_where(mask, v, fallback):
    val = (v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]) + v[..., 2] * v[..., 2]
    unit = v * (1.0 / jnp.sqrt(jnp.where(val > 0.0, val, 1.0)))[..., None]
    return jnp.where(mask[..., None], unit, fallback)


# ---------------------------------------------------------------------------
# Bond kinematics shared by the port and the energy model
# ---------------------------------------------------------------------------

def _kinematics(rf, q1, q2, ri, smooth=False):
    """One bond's deformation measures, following average_frame_forces.

    ``ri`` is the global-frame reference vector (lower tag -> higher tag)
    scaled by r0 (as ``compute`` rebuilds it from the bond history);
    ``rf`` = x2 - x1 in the global frame; q1, q2 the current unit
    quaternions.  Returns the central frame qcf, the current bond vector
    rc in it, the shear angle gamma, the combined twist and swing
    quaternions, and the alignment rotation qm.

    ``smooth=True`` (for the energy model) computes only what the energy
    needs and skips the port's acos-based angles entirely: their
    derivative is infinite at the reference, and even a *zero* cotangent
    flowing through it (0 x inf) would poison ``jax.grad`` of the whole
    graph.  The energy's atan2 forms use the same twist/swing quaternions.
    """
    qcf = quat_average(q1, q2)
    qcf_inv = qconj(qcf)
    rc = qrot(qcf_inv, rf)
    rc_norm = _len3(rc)
    ri_norm = _len3(ri)

    qu0 = qnormalize(qmul(qcf_inv, q2))
    qm = rotate_vec_to_z(rc)
    qu = qnormalize(qmul(qmul(qconj(qm), qu0), qm))
    twist2, swing2 = decompose_swing_twist(qu, smooth)
    twist1, swing1 = decompose_swing_twist(qconj(qu), smooth)
    twist = qmul(twist2, qconj(twist1))
    swing = qmul(swing2, qconj(swing1))
    common = dict(qcf=qcf, qcf_inv=qcf_inv, rc=rc, rc_norm=rc_norm, ri_norm=ri_norm,
                  qm=qm, qu=qu, twist=twist, swing=swing)
    if smooth:
        return common

    rc_hat = _normalize3(rc)
    gamma = _acos_angle(_dot3(ri, rc) / (ri_norm * rc_norm))
    rixrc = jnp.cross(ri, rc)
    rixrc_mag = _len3(rixrc)
    shear_ok = rixrc_mag > EPSILON
    t_hat = _normalize_where(shear_ok, rixrc, jnp.zeros(3))
    s_hat = _normalize3(jnp.cross(t_hat, rc_hat))
    psi = 2.0 * _acos_angle(twist[..., 0])
    theta = 2.0 * _acos_angle(swing[..., 0])
    return dict(common, rc_hat=rc_hat, gamma=gamma, shear_ok=shear_ok,
                t_hat=t_hat, s_hat=s_hat, psi=psi, theta=theta,
                taxis=_normalize_where(jnp.abs(psi) > EPSILON, twist[..., 1:],
                                       jnp.array([0.0, 0.0, 1.0])),
                baxis=_normalize_where(jnp.abs(theta) > EPSILON, swing[..., 1:],
                                       jnp.array([0.0, 0.0, 1.0])))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class BPMBonds:
    """A bonded-particle rod: references and stiffnesses, as LAMMPS stores them.

    ``x0`` are the creation positions; ``q0`` the creation orientations
    (identity for bonds created from a LAMMPS data file, which is the
    only way ``read_data`` sets them); ``bonds`` lists (i, j) pairs with
    i < j, the LAMMPS tag order that fixes the reference vector's sense.
    The reference vector of bond (i, j) is x0[j] - x0[i] in the global
    frame, exactly ``store_bond`` (cpp:156) with no periodic images.

    Compiled force/energy functions are cached per reference orientation.
    """
    x0: np.ndarray                       # (n, 3)
    q0: np.ndarray                       # (n, 4), unit
    bonds: np.ndarray                    # (nb, 2) int, each row (low, high)
    kr: float = 1.0
    ks: float = 1.0
    kt: float = 1.0
    kb: float = 1.0
    _compiled: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        b = np.asarray(self.bonds)
        if b.ndim != 2 or b.shape[1] != 2 or not np.all(b[:, 0] < b[:, 1]):
            raise ValueError("bonds must be (nb, 2) rows (low, high), as LAMMPS orders them")
        self._compiled = {}

    @staticmethod
    def straight_chain(n_bonds, l0=1.0, direction=(1.0, 0.0, 0.0), **stiffness):
        """A straight stress-free chain of n_bonds + 1 particles."""
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        x0 = l0 * np.arange(n_bonds + 1)[:, None] * d[None, :]
        q0 = np.zeros((n_bonds + 1, 4))
        q0[:, 0] = 1.0
        bonds = np.stack([np.arange(n_bonds), np.arange(1, n_bonds + 1)], axis=1)
        return BPMBonds(x0, q0, bonds, **stiffness)

    # -- per-bond inputs ---------------------------------------------------

    def _stiff(self):
        return (jnp.asarray(float(self.kr)), jnp.asarray(float(self.ks)),
                jnp.asarray(float(self.kt)), jnp.asarray(float(self.kb)))

    # -- (1) the reference port of the force law --------------------------

    def force_fun(self):
        """Jitted (x, q) -> (F, T): the ported force law, both (n, 3)."""
        if "F" in self._compiled:
            return self._compiled["F"]
        i, j = self.bonds[:, 0], self.bonds[:, 1]
        ri = jnp.asarray(self.x0[j] - self.x0[i])
        kr, ks, kt, kb = self._stiff()

        def one(xi, xj, qi, qj, ri):
            kin = _kinematics(xj - xi, qi, qj, ri)

            fr = kr * (kin["rc_norm"] - kin["ri_norm"]) * kin["rc_hat"]

            fs_mag = jnp.where(kin["shear_ok"], ks * kin["rc_norm"] * kin["gamma"], 0.0)
            fst = fs_mag * kin["s_hat"]
            tst = jnp.where(kin["shear_ok"],
                            0.5 * kin["rc_norm"] * fs_mag * kin["t_hat"], jnp.zeros(3))

            tt_c = qrot(kin["qm"], kt * kin["psi"] * kin["taxis"])
            tb_c = qrot(kin["qm"], kb * kin["theta"] * kin["baxis"])

            f1 = qrot(kin["qcf"], fr + fst)
            t_tmp = tb_c + tt_c                  # bending/twist act antisymmetrically
            tq1 = qrot(kin["qcf"], tst + t_tmp)  # on the lower-tag particle
            tq2 = qrot(kin["qcf"], tst - t_tmp)  # on the higher-tag particle
            return f1, tq1, tq2

        def total(x, q):
            f1, tq1, tq2 = jax.vmap(one)(x[i], x[j], q[i], q[j], ri)
            F = jnp.zeros_like(x).at[i].add(f1).at[j].add(-f1)
            T = jnp.zeros_like(x).at[i].add(tq1).at[j].add(tq2)
            return F, T

        self._compiled["F"] = jax.jit(total)
        return self._compiled["F"]

    def bpm_forces(self, x, q):
        """Per-particle forces and torques: a port of average_frame_forces.

        Elastic terms only (no damping, no breaking, smooth off,
        normalize off).  ``x`` (n, 3) and ``q`` (n, 4) are the current
        configuration; returns (F, T) with F the total force on each
        particle and T the total global-frame torque, as ``compute``
        (cpp:823) accumulates them.
        """
        F, T = self.force_fun()(jnp.asarray(x), jnp.asarray(q))
        return np.asarray(F), np.asarray(T)

    # -- (2) the energy model ----------------------------------------------

    def energy_fun(self, q_ref=None):
        """Jitted E(x, phi) -> scalar; see :meth:`bpm_energy`."""
        key = ("E", None if q_ref is None else np.asarray(q_ref, float).tobytes())
        if key in self._compiled:
            return self._compiled[key]
        i, j = self.bonds[:, 0], self.bonds[:, 1]
        ri = jnp.asarray(self.x0[j] - self.x0[i])
        kr, ks, kt, kb = self._stiff()
        q_ref = jnp.asarray(self.q0 if q_ref is None else q_ref)

        def one(xi, xj, qi, qj, ri):
            kin = _kinematics(xj - xi, qi, qj, ri, smooth=True)
            dr = kin["rc_norm"] - kin["ri_norm"]
            cross = jnp.cross(ri, kin["rc"])
            gamma_sq = _atan2_sq(_dot3(ri, kin["rc"]),
                                 _dot3(cross, cross))
            return 0.5 * (kr * dr * dr
                          + ks * kin["rc_norm"] ** 2 * gamma_sq
                          + kt * _quat_angle_sq(kin["twist"])
                          + kb * _quat_angle_sq(kin["swing"]))

        def energy(x, phi):
            q = qnormalize(qmul(exp_quat(phi), q_ref))
            return jnp.sum(jax.vmap(one)(x[i], x[j], q[i], q[j], ri))

        self._compiled[key] = jax.jit(energy)
        return self._compiled[key]

    def bpm_energy(self, x, phi, q_ref=None):
        """The paper's approximate bond energy (its Eq. 10) at (x, phi).

        phi are rotation-vector increments of the orientations:
        q = exp(phi) ⊗ q_ref, a global-frame (spatial) left rotation.
        """
        E = self.energy_fun(q_ref)
        return float(E(jnp.asarray(x), jnp.asarray(phi)))

    def energy_grad(self, x, phi, q_ref=None):
        """Forces and global-frame torques as -grad of the energy.

        Torques are -dE/dphi (conjugate to spatial rotation increments);
        at phi = 0 this is the physical torque of the configuration.
        """
        E = self.energy_fun(q_ref)
        gx, gphi = jax.grad(E, argnums=(0, 1))(jnp.asarray(x), jnp.asarray(phi))
        return -np.asarray(gx), -np.asarray(gphi)

    def reanchor(self, x, phi, q_ref=None):
        """Fold phi into q_ref: new reference orientations with phi = 0.

        Keeps phi small for the minimiser and the Hessian after large
        rotations.  Returns (q_ref_new, phi_new) with phi_new all zero.
        """
        q_ref = self.q0 if q_ref is None else np.asarray(q_ref)
        q = np.asarray(qnormalize(qmul(exp_quat(jnp.asarray(phi)), jnp.asarray(q_ref))))
        return q, np.zeros_like(np.asarray(phi))


def relax_port(rod, x, q, *, fixed=(0,), loads=0.0, dt=None, steps=200000,
               damping=1.0, tol=1e-9, verbose=False):
    """Damped dynamics under the *ported force law* to the equilibrium.

    Euler updates of v and omega with linear damping, positions by
    dt v and orientations by the spatial quaternion exp(dt omega/1) (x) q,
    renormalised; the timestep defaults to a fraction of the stiffest of
    the per-bond time scales sqrt(m/k).  Returns (x, q, residual) where
    residual is the largest free force/torque component at the end
    (torque scaled by 1/l0 to share units).  This is the relaxation used
    to compare the port's equilibrium with LAMMPS damped dynamics.
    """
    n = len(rod.x0)
    x = np.array(x, float)
    q = np.array(q, float)
    loads = np.zeros((n, 3)) + loads
    m = 4.0 / 3.0 * np.pi * 0.125                      # diameter 1, density 1
    inertia = 0.4 * m * 0.25                           # fix nve/bpm/sphere: 0.4 m r^2
    if dt is None:
        l0 = np.mean([np.linalg.norm(rod.x0[j] - rod.x0[i]) for i, j in rod.bonds])
        dt = 0.04 * min(np.sqrt(m / rod.kr), np.sqrt(inertia / rod.kb),
                        np.sqrt(inertia / (rod.ks * l0 ** 2)), np.sqrt(m / (rod.ks * l0)))
    force_fun = rod.force_fun()
    v = np.zeros((n, 3))
    w = np.zeros((n, 3))
    l0_scale = np.mean(np.abs(x[rod.bonds[:, 1]] - x[rod.bonds[:, 0]]))
    residual = np.inf
    for k in range(steps):
        F, T = force_fun(jnp.asarray(x), jnp.asarray(q))
        F = np.asarray(F) + loads
        T = np.asarray(T)
        v = (v + dt * F / m) * max(0.0, 1.0 - damping * dt)
        w = (w + dt * T / inertia) * max(0.0, 1.0 - damping * dt)
        v[fixed] = 0.0
        w[fixed] = 0.0
        x += dt * v
        dq = np.asarray(exp_quat(jnp.asarray(dt * w)))
        q = np.asarray(qnormalize(jnp.asarray(qmul(jnp.asarray(dq), jnp.asarray(q)))))
        if k % 200 == 0 or k == steps - 1:
            free = np.setdiff1d(np.arange(n), fixed)
            residual = max(np.abs(F[free]).max(), np.abs(T[free]).max() / l0_scale)
            if residual <= tol:
                break
            if verbose and k % 10000 == 0:
                print(f"  relax {k:7d}: residual {residual:.3e}")
    return x, q, float(residual)


def exp_quat(phi):
    """exp of rotation vectors phi (..., 3): the unit quaternion of that
    spatial rotation (angle |phi| about phi/|phi|).  Series at phi = 0
    keep the value and its derivative exact where sin(x)/x underflows,
    and the norm's square root is shifted by 1e-300 so that the
    derivative at phi = 0 is finite (sqrt'(0) is not)."""
    theta = jnp.sqrt(_dot3(phi, phi) + 1e-300)[..., None]
    small = theta < 1e-8
    half = 0.5 * theta
    sinc = jnp.where(small, 1.0 - half ** 2 / 6.0 + half ** 4 / 120.0,
                     jnp.sin(half) / jnp.where(small, 1.0, half))
    w = jnp.where(small, 1.0 - half ** 2 * 0.5 + half ** 4 / 24.0, jnp.cos(half))
    return jnp.concatenate([w, 0.5 * sinc * phi], axis=-1)


def _atan2_sq(dot, cross_sq):
    """[atan2(|cross|, dot)]^2 from the *squared* cross magnitude.

    The clipped acos of the port has the same value but an infinite
    derivative at zero angle.  The square root is shifted by 1e-300
    (below the resolution of any attainable cross_sq), which makes the
    expression a single smooth branch: at cross_sq = 0 the value is
    ~1e-300 and the derivative is exactly the limit 1/dot^2."""
    return jnp.arctan2(jnp.sqrt(cross_sq + 1e-300), dot) ** 2


def _quat_angle_sq(q):
    """The squared rotation angle [2 atan2(|v|, w)]^2 of unit quaternions,
    smooth at the identity (where it behaves as 4 |v|^2/w^2)."""
    v = q[..., 1:]
    return 4.0 * _atan2_sq(q[..., 0], _dot3(v, v))


# ---------------------------------------------------------------------------
# Stiffness mapping and LAMMPS i/o
# ---------------------------------------------------------------------------

def stiffness_from_material(E, nu, l0, d):
    """(kr, ks, kt, kb) of a cylindrical bond (the authors' cantilever input).

    kr = EA/l0, ks = 12EI/l0^3, kt = GJ/l0, kb = EI/l0 with
    A = pi d^2/4, I = pi d^4/64, J = pi d^4/32, G = E/(2(1+nu)).
    """
    A, I, J = np.pi / 4 * d ** 2, np.pi / 64 * d ** 4, np.pi / 32 * d ** 4
    G = E / (2 * (1 + nu))
    return dict(kr=E * A / l0, ks=12 * E * I / l0 ** 3, kt=G * J / l0, kb=E * I / l0)


def write_lammps_data(path, x0, bonds, *, diameter=1.0, density=1.0):
    """A LAMMPS data file (atom_style bpm/sphere) of the reference state.

    Columns per the style (atom_vec_bpm_sphere.cpp:61):
    id molecule type diameter density x y z.  Orientations are identity:
    read_data never reads quaternions for this style, so use
    ``set atom ... quat`` after read_data for other orientations.
    """
    x0 = np.asarray(x0, float)
    bonds = np.asarray(bonds, int)
    lo, hi = x0.min(0) - 1.0, x0.max(0) + 1.0
    with open(Path(path), "w") as f:
        f.write("BPM rod reference state (written by reconfig.models.bpm_rod)\n\n")
        f.write(f"{len(x0)} atoms\n{len(bonds)} bonds\n\n1 atom types\n1 bond types\n\n")
        f.write(f"{lo[0]:.17g} {hi[0]:.17g} xlo xhi\n{lo[1]:.17g} {hi[1]:.17g} ylo yhi\n"
                f"{lo[2]:.17g} {hi[2]:.17g} zlo zhi\n\nAtoms\n\n")
        for k, p in enumerate(x0):
            f.write(f"{k + 1} 1 1 {diameter:.17g} {density:.17g} "
                    f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n")
        f.write("\nBonds\n\n")
        for b, (i, j) in enumerate(bonds):
            f.write(f"{b + 1} 1 {i + 1} {j + 1}\n")


def write_lammps_input(path, data_file, stiffness, *, box=500.0, run_lines=(),
                       timestep=0.01, comm_cutoff=5.0):
    """An input that runs the same configuration in LAMMPS.

    Reads ``data_file``, stores the bond references with a first ``run 0``
    (``store_data`` runs at the first run's setup), applies the ``set``
    commands in ``run_lines`` (move/rotate particles), and runs ``run 0``
    again, dumping fx fy fz tqx tqy tqz.  The four failure thresholds are
    far above any load applied here; with ``break no`` and ``smooth no``
    the dumped forces are the bare elastic law.  The damping coefficients
    are zero so ``damping derivative`` (the default) adds nothing even on
    the first deformed step, where the stored prior angles are zero.
    ``comm_modify vel yes`` is required by the style (cpp:1016); the
    cutoff must cover the longest bond.
    """
    kr, ks, kt, kb = (stiffness[k] for k in ("kr", "ks", "kt", "kb"))
    lines = [
        "units lj",
        "dimension 3",
        "boundary f f f",
        "atom_style bpm/sphere",
        "special_bonds lj 0.0 1.0 1.0 coul 1.0 1.0 1.0",
        "newton on off",
        "neighbor 2.0 bin",
        f"comm_modify mode single cutoff {comm_cutoff:g} vel yes",
        f"read_data {data_file}",
        f"change_box all x final {-box:g} {box:g} y final {-box:g} {box:g} "
        f"z final {-box:g} {box:g}",
        "bond_style bpm/rotational smooth no break no",
        f"bond_coeff 1 {kr:.17g} {ks:.17g} {kt:.17g} {kb:.17g} "
        "1e30 1e30 1e30 1e30 0.0 0.0 0.0 0.0",
        f"timestep {timestep:g}",
        "dump 1 all custom 1 reference.dump id fx fy fz tqx tqy tqz",
        "dump_modify 1 sort id format float %.17g",
        "run 0",
        "undump 1",
        *run_lines,
        "dump 2 all custom 1 deformed.dump id fx fy fz tqx tqy tqz",
        "dump_modify 2 sort id format float %.17g",
        "run 0",
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def axis_angle_lines(q):
    """``set ... quat`` lines (axis, then angle in degrees) for quaternions q.

    LAMMPS rebuilds the quaternion as normalize((cos r, n sin r)) with
    r = (pi/2) angle/180 (set.cpp:2054) -- the same double-precision
    arithmetic as :func:`quat_from_axis_angle`, so both sides hold the
    same quaternion to round-off."""
    out = []
    for k, quat in enumerate(np.asarray(q)):
        w, v = quat[0], quat[1:]
        s = np.linalg.norm(v)
        if s == 0.0:
            continue                                  # identity already set
        axis = v / s
        deg = 2.0 * np.degrees(np.arctan2(s, w))
        out.append(f"set atom {k + 1} quat "
                   f"{axis[0]:.17g} {axis[1]:.17g} {axis[2]:.17g} {deg:.17g}")
    return out


def quat_from_axis_angle(axis, deg):
    """The quaternion LAMMPS stores for ``set ... quat axis deg`` (set.cpp)."""
    axis = np.asarray(axis, float)
    r = 0.5 * np.pi * float(deg) / 180.0
    q = np.concatenate([[np.cos(r)], np.sin(r) * axis])
    return q / np.linalg.norm(q)


def move_lines(x):
    """``set atom ... x/y/z`` lines setting absolute positions."""
    return [f"set atom {k + 1} x {p[0]:.17g} y {p[1]:.17g} z {p[2]:.17g}"
            for k, p in enumerate(np.asarray(x))]


def read_lammps_dump(path):
    """Blocks of a LAMMPS custom dump, as a list of dicts keyed by column.

    Each block maps the dump's column names (id, fx, ...) to arrays; the
    timestep seen last before the block is included under "step".  Frames
    are returned in file order (two ``run 0`` commands both dump at
    step 0).
    """
    with open(Path(path)) as f:
        txt = f.read().splitlines()
    blocks, step = [], 0
    i = 0
    while i < len(txt):
        if txt[i].startswith("ITEM: TIMESTEP"):
            step = int(txt[i + 1])
        elif txt[i].startswith("ITEM: ATOMS"):
            header = txt[i].split()[2:]
            rows, j = [], i + 1
            while j < len(txt) and not txt[j].startswith("ITEM:"):
                rows.append(txt[j])
                j += 1
            data = np.array([[float(v) for v in row.split()] for row in rows])
            order = np.argsort(data[:, header.index("id")])
            blocks.append(dict(zip(header, data[order].T), step=step))
            i = j
            continue
        i += 1
    return blocks
