"""Three-bit structure of rigid triangular panels with hinge springs.

Source: L. Wu and D. Pasini, J. Mech. Phys. Solids 210, 106544 (2026),
Sections 2.3-2.4 (Eqs. 1-14), Fig. 4 and Appendix A.

Two responding bits A and B and a controlling bit C sit in the three gaps of
a coupler of three triangles D, E, F that share a pinned centre. Each bit is
two triangles joined at its midpoint by a revolute hinge. Each bit triangle
is joined to a coupler triangle by a flexible hinge, whose two vertices may
separate (stretching or shearing of the hinge, penalty ``eta``).

Unknowns (15, Fig. 4b): the coupler rotations phi_D, phi_E, phi_F and, for
each bit i, the midpoint displacements u_i (towards the centre) and v_i (in
the bit's local frame) and the rotations theta_i1, theta_i2 of its two
triangles. All rotations are counterclockwise.

Energy (Eq. 8): coupler (Eq. 9) + bit hinges (Eq. 10) + bit-coupler hinges
(Eq. 11) + hinge stretching (Eq. 12) + self-contact of each bit (Eq. 13) +
50 k_coupler phi_D^2 (removes the rigid rotation; text after Eq. 8). A force
F_i on bit i does the work F_i u_i (Eq. 14).

Units: mm, N, N mm (= mJ) and radians. The paper's stiffnesses in N m are
multiplied by 1000 and eta = 1e6 N/m is 1e3 N/mm.

The energy is written in JAX (64-bit); the gradient and the Hessian come from
automatic differentiation; :class:`Model` evaluates them on the CPU and
:meth:`Model.landscape` wraps them for the NumPy methods of :mod:`reconfig`.
:func:`vertices_rigid` rebuilds the hinge
vertices by moving the reference triangles rigidly; it is an independent
check of the closed-form Eqs. (3)-(6).
"""
from __future__ import annotations

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from reconfig import Landscape  # noqa: E402

CPU = jax.devices("cpu")[0]      # 15 unknowns: the CPU is faster than a GPU here

NAMES = ("phi_D", "phi_E", "phi_F",
         "u_A", "v_A", "th_A1", "th_A2",
         "u_B", "v_B", "th_B1", "th_B2",
         "u_C", "v_C", "th_C1", "th_C2")
N = len(NAMES)
BITS = ("A", "B", "C")
COUPLER = ("D", "E", "F")
IU = {"A": 3, "B": 7, "C": 11}       # index of u_i in q
IV = {b: IU[b] + 1 for b in BITS}
IT1 = {b: IU[b] + 2 for b in BITS}
IT2 = {b: IU[b] + 3 for b in BITS}
IPHI = {"D": 0, "E": 1, "F": 2}

# Fixed orientations (text after Eq. 6).
GAMMA = {"A": 2 * np.pi / 3, "B": 4 * np.pi / 3, "C": 0.0,
         "D": 0.0, "E": 2 * np.pi / 3, "F": 4 * np.pi / 3}

# Hinges between a bit triangle and a coupler triangle: the vertex pairs of
# Eq. (12) and the rotation pairs of Eq. (11), in the same order.
HINGE_VERTICES = (("A", 1, "F", 2), ("A", 2, "D", 1), ("D", 2, "B", 1),
                  ("B", 2, "E", 1), ("E", 2, "C", 1), ("C", 2, "F", 1))
HINGE_ROTATIONS = (("D", "A", 2), ("D", "B", 1), ("E", "B", 2),
                   ("E", "C", 1), ("F", "C", 2), ("F", "A", 1))

# The paper's values: Fig. 4 caption and Fig. A.1 (geometry), Appendix A
# (k_bit, k_interact, k_coupler), text after Eqs. (8), (12), (13).
PAPER = dict(
    l=(19.5, 22.5, 22.5),            # l_A, l_B, l_C (mm)
    s=17.8,                          # coupler radius (mm)
    beta=83.0,                       # spacing angle of the coupler (deg)
    alpha=(114.0, 138.0, 138.0),     # spacing angles of the bits (deg)
    h=(8.1, 8.8, 8.8),               # midpoint to outer vertex (mm); drawing only
    k_bit=18.7,                      # 0.0187 N m
    k_interact=30.2,                 # 0.0302 N m
    k_coupler=426.1,                 # 0.4261 N m
    eta=1000.0,                      # 1e6 N/m
    zeta=100.0,                      # contact factor (Eq. 13)
    c_constraint=50.0,               # U_constraint = 50 k_coupler phi_D^2
    contact_scales_with_k_bit=True,  # Eq. (13) as printed: contact stiffness zeta*k_bit
    k_bit_scale=1.0,                 # lambda of Section 2.6 (k_bit -> lambda k_bit)
)

# Normalisations of the paper's figures (Fig. 6 caption; Fig. C.1).
E0, T0 = 146.0, 15.0                 # Young's modulus (MPa = N/mm^2) and thickness (mm)


def parameters(**overrides) -> dict:
    """The paper's parameters with ``overrides``, plus derived quantities.

    Derived: r_i and omega_i (Eqs. 1-2), the energy scale
    U0 = E0 s^2 t0 cos^2(beta/2) of U*, the displacement scales
    d_i = l_i - s cos(beta/2) of u*_i, the force scale F0 = k_coupler / s of
    Fig. C.1, and the stiffnesses after the factor lambda (k_bit_eff, k_contact).
    """
    p = dict(PAPER)
    unknown = set(overrides) - set(p)
    if unknown:
        raise KeyError(f"unknown parameters: {sorted(unknown)}")
    p.update(overrides)
    l = np.asarray(p["l"], float)
    s, beta = float(p["s"]), np.deg2rad(p["beta"])
    if np.any(l <= s * np.cos(beta / 2)):
        raise ValueError("Eqs. (1)-(2) assume l_i > s cos(beta/2)")
    r = np.sqrt((l - s * np.cos(beta / 2)) ** 2 + (s * np.sin(beta / 2)) ** 2)   # Eq. (1)
    omega = 2 * np.arcsin(s / r * np.sin(beta / 2))                             # Eq. (2)
    p.update(
        l=l, r=r, omega=omega, beta_rad=beta, alpha_rad=np.deg2rad(np.asarray(p["alpha"], float)),
        d=l - s * np.cos(beta / 2),
        U0=E0 * s**2 * T0 * np.cos(beta / 2) ** 2,
        F0=float(p["k_coupler"]) / s,
        k_bit_eff=float(p["k_bit"]) * float(p["k_bit_scale"]),
    )
    k_contact_base = p["k_bit_eff"] if p["contact_scales_with_k_bit"] else float(p["k_bit"])
    p["k_contact"] = float(p["zeta"]) * k_contact_base
    return p


def _jax_params(p):
    """The numbers the energy needs, as a flat NumPy array (so new values do not recompile)."""
    return np.concatenate([
        p["l"], p["r"], p["omega"], p["alpha_rad"],
        [p["s"], p["beta_rad"], p["k_bit_eff"], p["k_interact"], p["k_coupler"],
         p["eta"], p["k_contact"], p["c_constraint"]]]).astype(np.float64)


def _unpack(P):
    l, r, omega, alpha = P[0:3], P[3:6], P[6:9], P[9:12]
    s, beta, k_bit, k_int, k_cou, eta, k_con, c_con = (P[12 + i] for i in range(8))
    return l, r, omega, alpha, s, beta, k_bit, k_int, k_cou, eta, k_con, c_con


def _rot(a):
    c, s = jnp.cos(a), jnp.sin(a)
    return jnp.array([[c, -s], [s, c]])


def vertices(q, P):
    """Deformed hinge vertices x_{i,j} of Eqs. (3)-(6), as a dict keyed (i, j)."""
    l, r, omega, _, s, beta, *_ = _unpack(P)
    x = {}
    for k, b in enumerate(BITS):
        u, v, t1, t2 = q[IU[b]], q[IV[b]], q[IT1[b]], q[IT2[b]]
        R = _rot(GAMMA[b])
        h = omega[k] / 2
        x[(b, 1)] = R @ jnp.array([v - r[k] * jnp.sin(h + t1), -l[k] + u + r[k] * jnp.cos(h + t1)])  # Eq. (3)
        x[(b, 2)] = R @ jnp.array([v + r[k] * jnp.sin(h - t2), -l[k] + u + r[k] * jnp.cos(h - t2)])  # Eq. (4)
    for c in COUPLER:
        a = q[IPHI[c]] + GAMMA[c]
        x[(c, 1)] = s * jnp.array([jnp.cos(jnp.pi / 6 + beta / 2 + a), jnp.sin(jnp.pi / 6 + beta / 2 + a)])          # Eq. (5)
        x[(c, 2)] = s * jnp.array([jnp.cos(5 * jnp.pi / 6 - beta / 2 + a), jnp.sin(5 * jnp.pi / 6 - beta / 2 + a)])  # Eq. (6)
    return x


def relative_rotation(q, b):
    """theta_i1 - theta_i2 of bit b: 0 when open; it closes the outer gap alpha_i."""
    return q[IT1[b]] - q[IT2[b]]


def energy_terms(q, P):
    """The six terms of Eq. (8)."""
    l, r, omega, alpha, s, beta, k_bit, k_int, k_cou, eta, k_con, c_con = _unpack(P)
    phi = {c: q[IPHI[c]] for c in COUPLER}
    th = {(b, 1): q[IT1[b]] for b in BITS} | {(b, 2): q[IT2[b]] for b in BITS}
    U_coupler = 0.5 * k_cou * ((phi["D"] - phi["E"]) ** 2 + (phi["D"] - phi["F"]) ** 2
                               + (phi["E"] - phi["F"]) ** 2)                                # Eq. (9)
    dth = jnp.array([th[(b, 1)] - th[(b, 2)] for b in BITS])
    U_bit = 0.5 * k_bit * jnp.sum(dth ** 2)                                                 # Eq. (10)
    U_interact = 0.5 * k_int * sum((phi[c] - th[(b, j)]) ** 2 for c, b, j in HINGE_ROTATIONS)  # Eq. (11)
    x = vertices(q, P)
    U_hinge = eta * sum(jnp.sum((x[(a, i)] - x[(b, j)]) ** 2) for a, i, b, j in HINGE_VERTICES)  # Eq. (12)
    pen = jnp.maximum(dth - alpha, 0.0)
    U_contact = k_con * jnp.sum(pen ** 2)                                                   # Eq. (13)
    U_constraint = c_con * k_cou * phi["D"] ** 2
    return dict(coupler=U_coupler, bit=U_bit, interact=U_interact, hinge=U_hinge,
                contact=U_contact, constraint=U_constraint)


def energy(q, P):
    return sum(energy_terms(q, P).values())


def potential(q, P, loads):
    """Total potential energy, Eq. (14): U minus the work of dead loads (F_A, F_B, F_C) on u_A, u_B, u_C."""
    return energy(q, P) - loads[0] * q[IU["A"]] - loads[1] * q[IU["B"]] - loads[2] * q[IU["C"]]


def _cpu(x):
    return jax.device_put(np.asarray(x, dtype=np.float64), CPU)


_COMPILED = {}


def _compiled(name):
    """The energy, gradient, Hessian or terms compiled once for the CPU. A compiled executable
    takes NumPy arguments directly; this is several times faster per call than moving each
    argument to the CPU device first (the call overhead dominates for 15 unknowns)."""
    if name not in _COMPILED:
        f = dict(E=potential, g=jax.grad(potential), H=jax.hessian(potential), terms=energy_terms)[name]
        q, P, F = _cpu(np.zeros(N)), _cpu(np.zeros(20)), _cpu(np.zeros(3))
        args = (q, P) if name == "terms" else (q, P, F)
        _COMPILED[name] = jax.jit(f).lower(*args).compile()
    return _COMPILED[name]


class Model:
    """The structure for one parameter set: energy, gradient, Hessian in NumPy."""

    def __init__(self, **overrides):
        self.p = parameters(**overrides)
        self.P = np.asarray(_jax_params(self.p), dtype=np.float64)
        if self.P.size != 20:
            raise RuntimeError("parameter layout changed: update _compiled")

    def E(self, q, loads=(0.0, 0.0, 0.0)):
        return float(_compiled("E")(np.asarray(q, np.float64), self.P, np.asarray(loads, np.float64)))

    def grad(self, q, loads=(0.0, 0.0, 0.0)):
        return np.asarray(_compiled("g")(np.asarray(q, np.float64), self.P, np.asarray(loads, np.float64)))

    def hess(self, q, loads=(0.0, 0.0, 0.0)):
        return np.asarray(_compiled("H")(np.asarray(q, np.float64), self.P, np.asarray(loads, np.float64)))

    def terms(self, q):
        return {k: float(v) for k, v in _compiled("terms")(np.asarray(q, np.float64), self.P).items()}

    def vertices(self, q):
        return {k: np.asarray(v) for k, v in vertices(_cpu(q), _cpu(self.P)).items()}

    def landscape(self, loads=(0.0, 0.0, 0.0)) -> Landscape:
        loads = np.asarray(loads, float)
        return Landscape(lambda q: self.E(q, loads), lambda q: self.grad(q, loads),
                         lambda q: self.hess(q, loads))

    # --- normalised quantities of the paper's figures ---
    def u_star(self, q):
        """u*_i = u_i / (l_i - s cos(beta/2)) for A, B, C."""
        return np.array([q[IU[b]] for b in BITS]) / self.p["d"]

    def closed_compatible(self, b):
        """The second geometrically compatible state of bit b alone (others at rest):
        the midpoint moved by 2 (l_b - s cos(beta/2)), the triangles turned by +-(pi - omega_b)."""
        k = BITS.index(b)
        q = np.zeros(N)
        q[IU[b]] = 2 * self.p["d"][k]
        q[IT1[b]] = np.pi - self.p["omega"][k]
        q[IT2[b]] = -(np.pi - self.p["omega"][k])
        return q

    def state_label(self, q):
        """'0' (open) or '1' (closed) for A, B, C: closed when theta_i1 - theta_i2 is past
        half of the closed compatible value 2 (pi - omega_i)."""
        lab = ""
        for k, b in enumerate(BITS):
            lab += "1" if (q[IT1[b]] - q[IT2[b]]) > (np.pi - self.p["omega"][k]) else "0"
        return lab


def rigid_rotation(q, delta, p):
    """q turned rigidly by ``delta`` about the pinned centre (for invariance checks).

    Every panel turns by delta, and each bit midpoint (v_i, -l_i + u_i), given in
    a fixed local frame, turns by delta about the centre."""
    q = np.array(q, float)
    for c in COUPLER:
        q[IPHI[c]] += delta
    for b in BITS:
        q[IT1[b]] += delta
        q[IT2[b]] += delta
    c, s = np.cos(delta), np.sin(delta)
    for k, b in enumerate(BITS):
        x, y = q[IV[b]], -p["l"][k] + q[IU[b]]
        q[IV[b]], q[IU[b]] = c * x - s * y, s * x + c * y + p["l"][k]
    return q


def vertices_rigid(q, p):
    """Hinge vertices built by moving the reference triangles rigidly (NumPy).

    Independent of Eqs. (3)-(6): the reference vertices are the coupler corners
    s (cos, sin) of the gap edges, each bit triangle turns by theta_ij about
    its midpoint, which moves by (v_i, u_i) in the bit's frame, and each coupler
    triangle turns by phi_i about the centre. Returns the same keys as
    :func:`vertices`, plus the outer vertices ('A', 'Q1') etc. and the midpoints
    ('A', 'M') for drawing.
    """
    s, beta = p["s"], p["beta_rad"]

    def R(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    out = {}
    for c in COUPLER:
        a0 = GAMMA[c]
        X1 = s * np.array([np.cos(np.pi / 6 + beta / 2 + a0), np.sin(np.pi / 6 + beta / 2 + a0)])
        X2 = s * np.array([np.cos(5 * np.pi / 6 - beta / 2 + a0), np.sin(5 * np.pi / 6 - beta / 2 + a0)])
        out[(c, 1)] = R(q[IPHI[c]]) @ X1
        out[(c, 2)] = R(q[IPHI[c]]) @ X2
    for k, b in enumerate(BITS):
        G = R(GAMMA[b])
        M0 = G @ np.array([0.0, -p["l"][k]])
        # the reference inner vertices are the two coupler corners at the edges of the gap
        P10 = G @ np.array([-s * np.sin(beta / 2), -s * np.cos(beta / 2)])
        P20 = G @ np.array([+s * np.sin(beta / 2), -s * np.cos(beta / 2)])
        a, h = p["alpha_rad"][k], p["h"][k]
        Q10 = M0 + h * (G @ np.array([-np.sin(a / 2), -np.cos(a / 2)]))
        Q20 = M0 + h * (G @ np.array([+np.sin(a / 2), -np.cos(a / 2)]))
        M = M0 + G @ np.array([q[IV[b]], q[IU[b]]])
        R1, R2 = R(q[IT1[b]]), R(q[IT2[b]])
        out[(b, 1)] = M + R1 @ (P10 - M0)
        out[(b, 2)] = M + R2 @ (P20 - M0)
        out[(b, "Q1")] = M + R1 @ (Q10 - M0)
        out[(b, "Q2")] = M + R2 @ (Q20 - M0)
        out[(b, "M")] = M
    return out


def hinge_gaps_jacobian(model: Model, q, contact_bits=()):
    """Linearised compatibility matrix at q: rows are the 12 hinge-gap components of
    Eq. (12) (and theta_i1 - theta_i2 for each bit in ``contact_bits``), columns the 15
    unknowns. Its null space, less the rigid rotation, gives the zero modes N0 of a
    pin-jointed version of the structure (the paper's Appendix D)."""
    def gaps(qq):
        x = vertices(qq, _cpu(model.P))
        g = [x[(a, i)] - x[(b, j)] for a, i, b, j in HINGE_VERTICES]
        g = jnp.concatenate(g)
        extra = [qq[IT1[b]] - qq[IT2[b]] for b in contact_bits]
        return jnp.concatenate([g, jnp.array(extra)]) if extra else g
    return np.asarray(jax.jacfwd(gaps)(_cpu(q)))
