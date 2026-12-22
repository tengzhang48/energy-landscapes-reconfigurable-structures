"""Discrete elastic rod with an anisotropic cross-section (a narrow ribbon), in JAX.

The rod of Bergou et al. (2008, 2010) as written in Huang, Yu, Vella, Hsia and
Liu, J. Mech. Phys. Solids 190, 105721 (2024), Section 3.2, Eqs. (8)-(13):
nodes with positions, edges with a material frame, and stretching, bending
(two bending stiffnesses) and twisting energies. Forces and Hessians come from
automatic differentiation.

Kinematics (the exact description used here)
--------------------------------------------
- Nodes x_0 .. x_{N-1}; edges e^i = x_{i+1} - x_i, i = 0 .. N-2; unit tangents
  t^i = e^i / |e^i|.
- A fixed reference field gives each edge a reference tangent tbar^i and a unit
  vector dbar_1^i normal to it (default: tbar = e_x, dbar_1 = e_z, the straight
  ribbon lying in the x-y plane).
- Reference frame of edge i in the current configuration:
  d_1^i = P(tbar^i -> t^i) dbar_1^i,  d_2^i = t^i x d_1^i,
  where P(a -> b) is the rotation about a x b that takes a to b (parallel
  transport): P v = (a.b) v + (a x b) x v + ((a x b).v) (a x b) / (1 + a.b).
  This is a smooth function of t^i except at t^i = -tbar^i, so the energy is a
  single-valued smooth function of the unknowns (no history, unlike time-parallel
  transport), as minimisation, saddle search and continuation need.
- Material frame (Eq. 9 of the paper): m_1^i = cos(theta^i) d_1^i + sin(theta^i) d_2^i,
  m_2^i = -sin(theta^i) d_1^i + cos(theta^i) d_2^i, m_3^i = t^i; right-handed.
- m_1 is the surface normal (thickness direction) and m_2 the width direction.
  With the default reference field and theta = 0: (m_1, m_2, m_3) = (e_z, -e_y, e_x),
  the clamped frame of the paper's Eq. (7).
- Curvature binormal at interior node i (1 .. N-2):
  kb_i = 2 t^{i-1} x t^i / (1 + t^{i-1} . t^i).
- Material curvatures, as components of the Darboux vector (paper's Eq. 3):
  kappa_1,i = kb_i . (m_1^{i-1} + m_1^i) / (2 dl_i)   rotation about the surface normal
                                                     (bending in the plane of the ribbon);
  kappa_2,i = kb_i . (m_2^{i-1} + m_2^i) / (2 dl_i)   rotation about the width direction
                                                     (bending out of the plane of the ribbon).
  kappa_1 is resisted by EI1 = E W^3 h / 12 and kappa_2 by EI2 = E W h^3 / 12, as
  in the paper's Eqs. (3)-(5). (The paper uses two labellings of the frame: on p. 5
  and in Eq. 12, the convention of Bergou et al., m_1 is the width direction; in
  Eq. 7, Fig. 1A and the definition of S (p. 3) m_1 is the surface normal, and
  Eqs. 3-5 are written for that choice. Here m_1 is the normal, as in Eq. 7.)
- Reference twist m_i: the signed angle, about t^i, from P(t^{i-1} -> t^i) d_1^{i-1}
  to d_1^i. Twist tau_i = (theta^i - theta^{i-1} + m_i) / dl_i.
- dl_i = (|ebar^{i-1}| + |ebar^i|) / 2 (Voronoi length of the undeformed rod);
  stretch eps^i = |e^i| / |ebar^i| - 1.

Energy (paper's Eq. 11):
  E = sum_i 1/2 EA (eps^i)^2 |ebar^i|
      + sum_i 1/2 (EI1 kappa_1,i^2 + EI2 kappa_2,i^2 + GJ tau_i^2) dl_i.
The rod is naturally straight (no natural curvature or twist).

Unknowns are ordered as in the paper's Eq. (10): q = [x_0, theta^0, x_1, theta^1,
..., x_{N-2}, theta^{N-2}, x_{N-1}], 4N - 1 numbers. Each node term couples 11
consecutive entries of q, so the Hessian is banded (half-bandwidth 10).

References: M. Bergou, M. Wardetzky, S. Robinson, B. Audoly, E. Grinspun, ACM
Trans. Graph. 27, 63 (2008); M. Bergou, B. Audoly, E. Vouga, M. Wardetzky,
E. Grinspun, ACM Trans. Graph. 29, 116 (2010); W. Huang, T. Yu, D. Vella,
K. J. Hsia, M. Liu, J. Mech. Phys. Solids 190, 105721 (2024).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax
import jax.numpy as jnp

E_X = np.array([1.0, 0.0, 0.0])
E_Y = np.array([0.0, 1.0, 0.0])
E_Z = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# Small vector helpers (batched over leading axes)
# ---------------------------------------------------------------------------

def _dot(a, b):
    return jnp.sum(a * b, axis=-1)


def transport(a, b, v):
    """Parallel transport of v from unit vector a to unit vector b.

    The rotation about a x b that takes a to b, applied to v; smooth (rational)
    in a and b except at b = -a, and the identity at b = a.
    """
    w = jnp.cross(a, b)
    c = _dot(a, b)[..., None]
    return c * v + jnp.cross(w, v) + (_dot(w, v)[..., None] / (1.0 + c)) * w


def signed_angle(u, v, axis):
    """Angle from u to v about ``axis`` (all perpendicular to axis), in (-pi, pi]."""
    return jnp.arctan2(_dot(jnp.cross(u, v), axis), _dot(u, v))


# ---------------------------------------------------------------------------
# Packing of the unknowns (paper's Eq. 10)
# ---------------------------------------------------------------------------

def n_dof(n_nodes: int) -> int:
    return 4 * n_nodes - 1


def unpack(q, n_nodes: int):
    """Positions (N, 3) and edge angles theta (N-1,) from q (4N-1,)."""
    body = q[:-3].reshape(n_nodes - 1, 4)
    x = jnp.concatenate([body[:, :3], q[-3:][None, :]], axis=0)
    return x, body[:, 3]


def pack(x, theta):
    """q = [x_0, theta^0, ..., x_{N-2}, theta^{N-2}, x_{N-1}]."""
    x = jnp.asarray(x)
    body = jnp.concatenate([x[:-1], jnp.asarray(theta)[:, None]], axis=1)
    return jnp.concatenate([body.ravel(), x[-1]])


def position_index(i: int) -> np.ndarray:
    """Indices in q of the coordinates of node i."""
    return 4 * i + np.arange(3)


def theta_index(i: int) -> int:
    """Index in q of the angle of edge i."""
    return 4 * i + 3


# ---------------------------------------------------------------------------
# The rod
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RibbonRod:
    """A naturally straight discrete elastic rod with a rectangular cross-section.

    ``n_nodes`` nodes, rest length ``length`` (uniform edges), stiffnesses EA,
    EI1 (rotation about the surface normal m_1, in-plane bending), EI2 (rotation
    about the width direction m_2, out-of-plane bending) and GJ. The reference
    field (tbar, dbar1) defaults to e_x and e_z on every edge.
    """
    n_nodes: int
    length: float
    EA: float
    EI1: float
    EI2: float
    GJ: float
    tbar: np.ndarray | None = None
    dbar1: np.ndarray | None = None

    @staticmethod
    def from_material(n_nodes, length, width, thickness, E, GJ=None, nu=None, lam=1.0 / 3.0):
        """Stiffnesses of the paper's Eq. (5): EA = E W h, EI1 = E W^3 h / 12,
        EI2 = E W h^3 / 12, GJ = lam G W h^3 (given directly, or from nu)."""
        EA = E * width * thickness
        EI1 = E * width ** 3 * thickness / 12.0
        EI2 = E * width * thickness ** 3 / 12.0
        if GJ is None:
            G = E / (2.0 * (1.0 + nu))
            GJ = lam * G * width * thickness ** 3
        return RibbonRod(n_nodes, length, EA, EI1, EI2, GJ)

    # -- geometry of the undeformed rod ------------------------------------
    @property
    def edge_length(self) -> float:
        return self.length / (self.n_nodes - 1)

    @property
    def n_dof(self) -> int:
        return n_dof(self.n_nodes)

    def reference_field(self):
        ne = self.n_nodes - 1
        tb = np.tile(E_X, (ne, 1)) if self.tbar is None else np.asarray(self.tbar, float)
        db = np.tile(E_Z, (ne, 1)) if self.dbar1 is None else np.asarray(self.dbar1, float)
        return tb, db

    def straight(self, direction=E_X, normal=E_Z):
        """q of the straight rod from the origin along ``direction`` with m_1 = ``normal``."""
        s = np.linspace(0.0, self.length, self.n_nodes)
        x = s[:, None] * np.asarray(direction, float)[None, :]
        th = self.theta_from_frames(x, np.tile(np.asarray(normal, float), (self.n_nodes - 1, 1)))
        return pack(x, th)

    # -- kinematics ----------------------------------------------------------
    def frames(self, q):
        """Edge tangents and frames: dict of t, d1, d2, m1, m2 (each (N-1, 3)) and lengths."""
        x, th = unpack(q, self.n_nodes)
        tb, db = self.reference_field()
        e = x[1:] - x[:-1]
        le = jnp.sqrt(_dot(e, e))
        t = e / le[:, None]
        d1 = transport(jnp.asarray(tb), t, jnp.asarray(db))
        d2 = jnp.cross(t, d1)
        c, s = jnp.cos(th)[:, None], jnp.sin(th)[:, None]
        m1 = c * d1 + s * d2
        m2 = -s * d1 + c * d2
        return dict(x=x, theta=th, e=e, le=le, t=t, d1=d1, d2=d2, m1=m1, m2=m2)

    def strains(self, q):
        """Stretch eps (N-1,), curvatures kappa1, kappa2 and twist tau (N-2,) at interior nodes."""
        f = self.frames(q)
        t, d1, m1, m2, th = f["t"], f["d1"], f["m1"], f["m2"], f["theta"]
        lbar = self.edge_length
        dl = lbar                                  # uniform edges: Voronoi length = edge length
        eps = f["le"] / lbar - 1.0
        ta, tb_ = t[:-1], t[1:]
        kb = 2.0 * jnp.cross(ta, tb_) / (1.0 + _dot(ta, tb_))[:, None]
        k1 = _dot(kb, 0.5 * (m1[:-1] + m1[1:])) / dl
        k2 = _dot(kb, 0.5 * (m2[:-1] + m2[1:])) / dl
        u = transport(ta, tb_, d1[:-1])
        mref = signed_angle(u, d1[1:], tb_)
        tau = (th[1:] - th[:-1] + mref) / dl
        return dict(eps=eps, kappa1=k1, kappa2=k2, tau=tau, ref_twist=mref)

    def energy_terms(self, q):
        s = self.strains(q)
        lbar = self.edge_length
        return dict(stretch=0.5 * self.EA * jnp.sum(s["eps"] ** 2) * lbar,
                    bend1=0.5 * self.EI1 * jnp.sum(s["kappa1"] ** 2) * lbar,
                    bend2=0.5 * self.EI2 * jnp.sum(s["kappa2"] ** 2) * lbar,
                    twist=0.5 * self.GJ * jnp.sum(s["tau"] ** 2) * lbar)

    def energy(self, q):
        """Elastic energy of the rod at q (4N-1,)."""
        e = self.energy_terms(q)
        return e["stretch"] + e["bend1"] + e["bend2"] + e["twist"]

    # -- frames <-> angles ---------------------------------------------------
    def theta_from_frames(self, x, m1):
        """Edge angles theta that give the material normals ``m1`` (N-1, 3) on the
        centreline ``x`` (N, 3). The angles are unwrapped along the rod so that
        each node's twist angle theta^i - theta^{i-1} + m_i lies in (-pi, pi]."""
        x = jnp.asarray(x)
        m1 = jnp.asarray(m1)
        tb, db = self.reference_field()
        e = x[1:] - x[:-1]
        t = e / jnp.sqrt(_dot(e, e))[:, None]
        d1 = transport(jnp.asarray(tb), t, jnp.asarray(db))
        d2 = jnp.cross(t, d1)
        m1p = m1 - _dot(m1, t)[:, None] * t             # tolerate small non-orthogonality
        th = np.asarray(jnp.arctan2(_dot(m1p, d2), _dot(m1p, d1)))
        u = transport(t[:-1], t[1:], d1[:-1])
        mref = np.asarray(signed_angle(u, d1[1:], t[1:]))
        out = th.copy()
        for i in range(1, len(th)):
            raw = th[i] - out[i - 1] + mref[i - 1]
            out[i] = th[i] - 2.0 * np.pi * np.round(raw / (2.0 * np.pi))
        return jnp.asarray(out)

    def with_reference(self, q):
        """A copy of this rod whose reference field is the current configuration
        (tbar = t, dbar1 = m_1), and the unknowns q' in it (theta' = 0 up to
        unwrapping). The energy is unchanged: the reference field is a gauge."""
        f = self.frames(q)
        rod = RibbonRod(self.n_nodes, self.length, self.EA, self.EI1, self.EI2, self.GJ,
                        tbar=np.asarray(f["t"]), dbar1=np.asarray(f["m1"]))
        th = rod.theta_from_frames(f["x"], f["m1"])
        return rod, pack(f["x"], th)


# ---------------------------------------------------------------------------
# Clamped ends
# ---------------------------------------------------------------------------

def rotation_y(alpha):
    """Rotation by ``alpha`` about +e_y (right-hand rule): e_x -> (cos a, 0, -sin a)."""
    c, s = jnp.cos(alpha), jnp.sin(alpha)
    return jnp.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass(frozen=True)
class ClampedEnds:
    """Both end edges clamped, as in the paper's discrete model (Section 3.2).

    The first two nodes, the last two nodes and the angles of the first and last
    edges are prescribed: the left end at p0 with frame R0 (R0 e_x the tangent,
    R0 e_z the surface normal m_1), the right end at pN with frame RN. All other
    entries of q are unknown. ``free_index`` lists the unknowns in q, in order.
    """
    rod: RibbonRod

    @property
    def fixed_index(self) -> np.ndarray:
        N = self.rod.n_nodes
        idx = list(position_index(0)) + [theta_index(0)] + list(position_index(1))
        idx += list(position_index(N - 2)) + [theta_index(N - 2)] + list(position_index(N - 1))
        return np.array(sorted(idx))

    @property
    def free_index(self) -> np.ndarray:
        return np.setdiff1d(np.arange(self.rod.n_dof), self.fixed_index)

    @property
    def n_free(self) -> int:
        return self.free_index.size

    def end_values(self, p0, R0, pN, RN):
        """Values of the prescribed entries of q (in the order of ``fixed_index``)."""
        rod = self.rod
        N, l = rod.n_nodes, rod.edge_length
        p0, pN = jnp.asarray(p0, float), jnp.asarray(pN, float)
        x0, x1 = p0, p0 + l * R0[:, 0]
        xb, xa = pN, pN - l * RN[:, 0]
        tb, db = rod.reference_field()
        th0 = _clamp_angle(R0[:, 0], R0[:, 2], tb[0], db[0])
        thN = _clamp_angle(RN[:, 0], RN[:, 2], tb[-1], db[-1])
        vals = {}
        for k, v in zip(position_index(0), x0):
            vals[int(k)] = v
        vals[theta_index(0)] = th0
        for k, v in zip(position_index(1), x1):
            vals[int(k)] = v
        for k, v in zip(position_index(N - 2), xa):
            vals[int(k)] = v
        vals[theta_index(N - 2)] = thN
        for k, v in zip(position_index(N - 1), xb):
            vals[int(k)] = v
        return jnp.stack([vals[int(k)] for k in self.fixed_index])

    def assemble(self, u, fixed_values):
        """Full q from the unknowns u and the prescribed values."""
        q = jnp.zeros(self.rod.n_dof, dtype=jnp.result_type(u, fixed_values))
        q = q.at[jnp.asarray(self.free_index)].set(u)
        return q.at[jnp.asarray(self.fixed_index)].set(fixed_values)


def _clamp_angle(t, n, tbar, dbar1):
    """theta of an edge with tangent t whose material normal must be n."""
    d1 = transport(jnp.asarray(tbar), t, jnp.asarray(dbar1))
    d2 = jnp.cross(t, d1)
    return jnp.arctan2(_dot(n, d2), _dot(n, d1))


def mid_values(rod: RibbonRod, q):
    """Midpoint height z(L/2), the midpoint normal m_1(L/2) and its y component.

    With an even number of nodes the midpoint s = L/2 is the middle of edge
    N/2 - 1: z(L/2) is the mean of its two nodes and m_1(L/2) that edge's normal.
    With an odd number it is node (N-1)/2, and m_1 is the mean of the two edges.
    """
    f = rod.frames(q)
    N = rod.n_nodes
    if N % 2 == 0:
        j = N // 2 - 1
        z = 0.5 * (f["x"][j, 2] + f["x"][j + 1, 2])
        n = f["m1"][j]
    else:
        j = (N - 1) // 2
        z = f["x"][j, 2]
        n = f["m1"][j - 1] + f["m1"][j]
        n = n / jnp.linalg.norm(n)
    return dict(z_mid=z, m1_mid=n, m1y_mid=n[1])


def banded_plan(n_unknowns: int, half_bandwidth: int = 10):
    """Sparse-Hessian plan for unknowns that couple only within ``half_bandwidth``
    positions (one unknown per pseudo-node), for :class:`reconfig.jax.SparseHessian`."""
    from ..jax import plan_sparse_hessian
    w = half_bandwidth + 1
    starts = np.arange(-half_bandwidth, n_unknowns)
    elems = starts[:, None] + np.arange(w)[None, :]
    return plan_sparse_hessian([elems], n_unknowns, dof=1)
