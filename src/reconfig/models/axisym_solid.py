"""Axisymmetric finite-strain solids with a pressurised cavity.

A body of revolution is meshed in its meridian plane (r, z) with 4-node
bilinear quadrilaterals. The unknowns are the nodal displacements (u_r, u_z)
of the free degrees of freedom. The energy is a JAX function, so forces and
stiffness come from automatic differentiation.

Material: the Gent model, W = -(mu J_m / 2) ln(1 - (I1_bar - 3) / J_m), on
the isochoric invariant I1_bar = J^(-2/3) I1 (neo-Hookean, W = mu/2 (I1_bar - 3),
when ``Jm`` is None), plus a volumetric energy (kappa/2) (ln J_bar)^2 per
element, where J_bar is the element's volume ratio (current over reference
volume). Using one volume ratio per element is the mean-dilatation (Q1/P0)
element: the volume change is constant in each element, as the pressure is
in a hybrid element with constant pressure, so the element does not lock when
kappa >> mu. As kappa/mu grows the model tends to the incompressible one.

Pressure: a cavity is bounded by one or more surface profiles, each a chain of
boundary nodes from the axis to an end node (the wetted faces). Each profile is
closed by the fixed horizontal plane through the reference position of its end
node, joined to the end node by a vertical cylinder: the volume of a profile is
-int pi r^2 dz along it plus pi r_e^2 (z_e - Z_e), with (r_e, z_e) the end node
and Z_e its reference height. The cavity volume is a signed sum of profile
volumes. With this closure the derivative of the volume with respect to the
vertical displacement of every node, the end node included, is the consistent
nodal load of a unit pressure on the face alone; the radial derivative at the
end node has in addition the term 2 pi r_e (z_e - Z_e) of the cylinder, which
vanishes when the end node is held in z (and is of second order otherwise).
The loaded structure has the potential E(u) - p V(u).

(A closure by the horizontal plane through the end node's current position
would put the pressure of the closing disk, p pi r_e^2, on the end node
whenever it is free in z, cancelling the whole vertical pressure force of the
face there.)

References: J. C. Simo, R. L. Taylor, K. S. Pister, Comput. Methods Appl.
Mech. Eng. 51, 177 (1985), doi:10.1016/0045-7825(85)90033-7 (mean dilatation
and the Q1/P0 element); A. N. Gent, Rubber Chem. Technol. 69, 59 (1996),
doi:10.5254/1.3538357 (the Gent model).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
import scipy.sparse as sp

from .. import jax as _rjax  # noqa: F401  (turns on 64-bit JAX)
import jax
import jax.numpy as jnp

_G = 1.0 / np.sqrt(3.0)
GAUSS = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])   # 2 x 2 points, weight 1 each


def _shape(xi, eta):
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dN = 0.25 * np.array([[-(1 - eta), -(1 - xi)], [(1 - eta), -(1 + xi)],
                          [(1 + eta), (1 + xi)], [-(1 + eta), (1 - xi)]])
    return N, dN


N_GP = np.array([_shape(*g)[0] for g in GAUSS])       # (4 points, 4 nodes)
DN_GP = np.array([_shape(*g)[1] for g in GAUSS])      # (4 points, 4 nodes, 2)


@dataclass
class AxisymMesh:
    """Meridian mesh of a body of revolution.

    X: (n, 2) reference coordinates (r, z); quads: (m, 4) node indices,
    counter-clockwise; material: (m,) index into the material list; fixed:
    (n, 2) True where a displacement component is held at zero; surfaces:
    profiles (node chains from the axis to an end node); nodes: named nodes.
    """

    X: np.ndarray
    quads: np.ndarray
    material: np.ndarray
    fixed: np.ndarray
    surfaces: dict = field(default_factory=dict)
    nodes: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.X.shape[0]


class AxisymSolid:
    """Energy, cavity volume and their derivatives for an :class:`AxisymMesh`.

    Parameters
    ----------
    mesh : the mesh.
    materials : list of (mu, Jm) per material index; Jm = None for neo-Hookean.
    kappa_ratio : bulk modulus over shear modulus, the same for every material.
    cavity : list of (surface name, sign); the cavity volume is the signed sum
        of the volumes under the named profiles.
    """

    def __init__(self, mesh: AxisymMesh, materials, kappa_ratio: float = 1e4, cavity=()):
        self.mesh = mesh
        X = np.asarray(mesh.X, float)
        n = X.shape[0]
        self.n = n
        free = ~np.asarray(mesh.fixed, bool).ravel()
        self.free = np.where(free)[0]                       # free dofs (full numbering 2 i + c)
        self.n_free = self.free.size
        self.free_index = -np.ones(2 * n, int)
        self.free_index[self.free] = np.arange(self.n_free)
        Q = np.asarray(mesh.quads, int)
        self.Q = Q
        Xe = X[Q]                                            # (m, 4, 2)
        Jr = np.einsum("eai,gaj->egij", Xe, DN_GP)           # dX/dxi at Gauss points
        det = Jr[..., 0, 0] * Jr[..., 1, 1] - Jr[..., 0, 1] * Jr[..., 1, 0]
        if np.any(det <= 0):
            raise ValueError("an element is inverted or degenerate (reference Jacobian <= 0)")
        Jinv = np.linalg.inv(Jr)
        dNdX = np.einsum("gak,egkj->egaj", DN_GP, Jinv)      # (m, 4, 4, 2)
        Rg = np.einsum("ga,ea->eg", N_GP, Xe[..., 0])
        if np.any(Rg <= 0):
            raise ValueError("a Gauss point lies on or across the axis")
        dV0 = 2.0 * np.pi * Rg * det                         # weights are 1
        mat = np.asarray(mesh.material, int)
        mu = np.array([materials[k][0] for k in mat], float)
        jm = [materials[k][1] for k in mat]
        self.neo = all(j is None for j in jm)
        if not self.neo and any(j is None for j in jm):
            raise ValueError("mixing neo-Hookean and Gent materials is not supported")
        Jm = np.array([1.0 if j is None else j for j in jm], float)
        self.consts = dict(dNdX=jnp.asarray(dNdX), Rg=jnp.asarray(Rg), dV0=jnp.asarray(dV0),
                           mu=jnp.asarray(mu), Jm=jnp.asarray(Jm), kappa=jnp.asarray(kappa_ratio * mu))
        self.kappa_ratio = float(kappa_ratio)
        self.Ve = dV0.sum(axis=1)
        self.X = jnp.asarray(X)
        # element dofs in full numbering
        self.edofs = np.stack([2 * Q[:, a] + c for a in range(4) for c in range(2)], axis=1)   # (m, 8)
        # cavity segments
        segs, signs, ends, esigns = [], [], [], []
        for name, s in cavity:
            chain = np.asarray(mesh.surfaces[name], int)
            segs.append(np.stack([chain[:-1], chain[1:]], axis=1))
            signs.append(np.full(len(chain) - 1, float(s)))
            ends.append(int(chain[-1]))
            esigns.append(float(s))
        self.has_cavity = bool(segs)
        if segs:
            self.segs = np.concatenate(segs)
            self.seg_sign = jnp.asarray(np.concatenate(signs))
            self.sdofs = np.stack([2 * self.segs[:, 0], 2 * self.segs[:, 0] + 1,
                                   2 * self.segs[:, 1], 2 * self.segs[:, 1] + 1], axis=1)
            # closure of each profile: the fixed plane through the end node's reference height
            self.ends = np.asarray(ends, int)
            self.end_sign = jnp.asarray(esigns)
            self.end_zref = jnp.asarray(X[self.ends, 1])
            self.enddofs = np.stack([2 * self.ends, 2 * self.ends + 1], axis=1)
        self._build()
        self.V_ref = float(self._volume_abs(jnp.zeros(self.n_free))) if self.has_cavity else 0.0

    # ------------------------------------------------------------------ building blocks
    def _w(self, Ib, mu, Jm):
        if self.neo:
            return 0.5 * mu * (Ib - 3.0), jnp.ones_like(Ib, bool)
        arg = 1.0 - (Ib - 3.0) / Jm
        ok = arg > 0
        return -0.5 * mu * Jm * jnp.log(jnp.where(ok, arg, 1.0)), ok

    def _element_energy(self, xe, dNdX, Rg, dV0, mu, Jm, kappa):
        F2 = jnp.einsum("ai,gaj->gij", xe, dNdX)
        rg = jnp.asarray(N_GP) @ xe[:, 0]
        F33 = rg / Rg
        detF2 = F2[:, 0, 0] * F2[:, 1, 1] - F2[:, 0, 1] * F2[:, 1, 0]
        J = detF2 * F33
        I1 = jnp.sum(F2 ** 2, axis=(1, 2)) + F33 ** 2
        okJ = J > 0
        Ib = jnp.where(okJ, J, 1.0) ** (-2.0 / 3.0) * I1
        W, okW = self._w(Ib, mu, Jm)
        V0 = jnp.sum(dV0)
        Jbar = jnp.sum(J * dV0) / V0
        okb = Jbar > 0
        lnJ = jnp.log(jnp.where(okb, Jbar, 1.0))
        E = jnp.sum(W * dV0) + V0 * 0.5 * kappa * lnJ ** 2
        return jnp.where(jnp.all(okJ & okW) & okb, E, jnp.inf)

    @staticmethod
    def _segment_volume(xs):
        """Volume of revolution under a straight segment (ra, za)-(rb, zb): -pi/3 (ra^2 + ra rb + rb^2)(zb - za)."""
        ra, za, rb, zb = xs[0], xs[1], xs[2], xs[3]
        return -np.pi / 3.0 * (ra * ra + ra * rb + rb * rb) * (zb - za)

    def full_x(self, q):
        """Current nodal coordinates (n, 2) for free displacements q."""
        u = jnp.zeros(2 * self.n, q.dtype).at[self.free].set(q)
        return self.X + u.reshape(self.n, 2)

    def _energy(self, q):
        x = self.full_x(q)
        xe = x[self.Q]
        c = self.consts
        e = jax.vmap(self._element_energy)(xe, c["dNdX"], c["Rg"], c["dV0"], c["mu"], c["Jm"], c["kappa"])
        return jnp.sum(e)

    @staticmethod
    def _slab_volume(xe, zref):
        """Volume of the disk of radius r_e between the fixed plane z = Z_e and the end node: pi r_e^2 (z_e - Z_e)."""
        return np.pi * xe[0] * xe[0] * (xe[1] - zref)

    def _volume_abs(self, q):
        x = self.full_x(q).ravel()
        xs = x[self.sdofs]
        v = jnp.sum(self.seg_sign * jax.vmap(self._segment_volume)(xs))
        return v + jnp.sum(self.end_sign * jax.vmap(self._slab_volume)(x[self.enddofs], self.end_zref))

    def _build(self):
        self.energy = jax.jit(self._energy)
        self.grad_energy = jax.jit(jax.grad(self._energy))
        if self.has_cavity:
            self.volume = jax.jit(lambda q: self._volume_abs(q) - self.V_ref)
            self.grad_volume = jax.jit(jax.grad(self._volume_abs))
        c = self.consts
        he = jax.hessian(self._element_energy)

        def elem_hess(q):
            x = self.full_x(q)
            xe = x[self.Q]
            H = jax.vmap(he)(xe, c["dNdX"], c["Rg"], c["dV0"], c["mu"], c["Jm"], c["kappa"])
            return H.reshape(H.shape[0], 8, 8)

        self._elem_hess = jax.jit(elem_hess)
        if self.has_cavity:
            hv = jax.hessian(self._segment_volume)

            def seg_hess(q):
                x = self.full_x(q).ravel()
                return self.seg_sign[:, None, None] * jax.vmap(hv)(x[self.sdofs])

            self._seg_hess = jax.jit(seg_hess)
            hs = jax.hessian(self._slab_volume)

            def slab_hess(q):
                x = self.full_x(q).ravel()
                return self.end_sign[:, None, None] * jax.vmap(hs)(x[self.enddofs], self.end_zref)

            self._slab_hess = jax.jit(slab_hess)
        # sparsity pattern on the free dofs
        r = self.free_index[self.edofs[:, :, None].repeat(8, 2)]
        cc = self.free_index[self.edofs[:, None, :].repeat(8, 1)]
        self._ekeep = (r >= 0) & (cc >= 0)
        self._erows, self._ecols = r[self._ekeep], cc[self._ekeep]
        if self.has_cavity:
            r = self.free_index[self.sdofs[:, :, None].repeat(4, 2)]
            cc = self.free_index[self.sdofs[:, None, :].repeat(4, 1)]
            self._skeep = (r >= 0) & (cc >= 0)
            self._srows, self._scols = r[self._skeep], cc[self._skeep]
            r = self.free_index[self.enddofs[:, :, None].repeat(2, 2)]
            cc = self.free_index[self.enddofs[:, None, :].repeat(2, 1)]
            self._ekeep2 = (r >= 0) & (cc >= 0)
            self._e2rows, self._e2cols = r[self._ekeep2], cc[self._ekeep2]

    # ------------------------------------------------------------------ public API
    def hessian(self, q, p: float = 0.0) -> sp.csc_matrix:
        """Exact sparse Hessian of E(q) - p V(q) on the free dofs."""
        q = jnp.asarray(q, jnp.float64)
        vals = np.asarray(self._elem_hess(q))[self._ekeep]
        rows, cols = self._erows, self._ecols
        if self.has_cavity and p != 0.0:
            sv = np.asarray(self._seg_hess(q))[self._skeep]
            ev = np.asarray(self._slab_hess(q))[self._ekeep2]
            vals = np.concatenate([vals, -p * sv, -p * ev])
            rows = np.concatenate([rows, self._srows, self._e2rows])
            cols = np.concatenate([cols, self._scols, self._e2cols])
        H = sp.coo_matrix((vals, (rows, cols)), shape=(self.n_free, self.n_free)).tocsc()
        return ((H + H.T) * 0.5).tocsc()

    def element_energies(self, q) -> np.ndarray:
        """Elastic energy of each element (m,)."""
        x = self.full_x(jnp.asarray(q, jnp.float64))
        c = self.consts
        return np.asarray(jax.vmap(self._element_energy)(x[self.Q], c["dNdX"], c["Rg"], c["dV0"], c["mu"],
                                                          c["Jm"], c["kappa"]))

    def node_disp(self, q, node: int) -> np.ndarray:
        """Displacement (u_r, u_z) of one node."""
        u = np.zeros(2 * self.n)
        u[self.free] = np.asarray(q)
        return u[2 * node: 2 * node + 2]

    def dof(self, node: int, comp: int) -> int:
        """Index in q of a node's displacement component (raises if it is fixed)."""
        k = int(self.free_index[2 * node + comp])
        if k < 0:
            raise ValueError("this displacement component is fixed")
        return k


# ---------------------------------------------------------------------- meshes
def _cap_block(R, eta, y_base, nt, ns, center=0.0):
    """Nodes (ns+1, nt+1, 2) of a spherical cap of mid radius R and thickness R/eta, centre (0, center),
    cut by the plane z = y_base; index i runs from the pole (i = 0) to the base, j from the inner face (j = 0)
    to the outer face (j = nt)."""
    zeta = -0.5 + np.arange(nt + 1) / nt
    r = R * (1.0 + zeta / eta)
    cosb = (y_base - center) / r
    if np.any(np.abs(cosb) >= 1.0):
        raise ValueError("the base plane does not cut every layer of the cap")
    phib = np.arccos(cosb)
    s = np.arange(ns + 1) / ns
    phi = s[:, None] * phib[None, :]
    P = np.empty((ns + 1, nt + 1, 2))
    P[..., 0] = r[None, :] * np.sin(phi)
    P[..., 1] = center + r[None, :] * np.cos(phi)
    P[0, :, 0] = 0.0
    return P


def _quads_of_block(ids):
    """Quads of a structured block of node ids (ni, nj): (i, j), (i+1, j), (i+1, j+1), (i, j+1)."""
    a = ids[:-1, :-1].ravel()
    b = ids[1:, :-1].ravel()
    c = ids[1:, 1:].ravel()
    d = ids[:-1, 1:].ravel()
    return np.stack([a, b, c, d], axis=1)


def _orient(X, quads):
    """Make every quad counter-clockwise in the (r, z) plane."""
    P = X[quads]
    area2 = np.sum(P[:, :, 0] * np.roll(P[:, :, 1], -1, axis=1) - np.roll(P[:, :, 0], -1, axis=1) * P[:, :, 1], axis=1)
    quads = quads.copy()
    neg = area2 < 0
    quads[neg] = quads[neg][:, ::-1]
    return quads


def _ring_block(x_top, y_top, t_ring, nr):
    """Nodes (len(x_top), nr+1, 2) of a rectangular ring under the plane z = y_top; k = 0 is the top face."""
    k = np.arange(nr + 1) / nr
    P = np.empty((len(x_top), nr + 1, 2))
    P[..., 0] = np.asarray(x_top)[:, None]
    P[..., 1] = y_top - t_ring * k[None, :]
    return P


def _extend(x0, x1, h):
    """Points from x0 (excluded) to x1 (included) with spacing about h."""
    m = max(1, int(round((x1 - x0) / h)))
    return x0 + (x1 - x0) * np.arange(1, m + 1) / m


class _Builder:
    def __init__(self):
        self.X = []
        self.n = 0

    def add(self, P, shared=None):
        """Add a block of nodes (ni, nj, 2); ``shared`` maps (i, j) -> existing id for nodes already present."""
        ni, nj = P.shape[:2]
        ids = -np.ones((ni, nj), int)
        if shared:
            for (i, j), nid in shared.items():
                ids[i, j] = nid
        new = ids < 0
        cnt = int(new.sum())
        ids[new] = self.n + np.arange(cnt)
        self.X.append(P[new])
        self.n += cnt
        return ids

    def coords(self):
        return np.concatenate(self.X, axis=0)


def spherical_cap_mesh(eta: float, theta_deg: float, *, R: float = 1.0, nt: int = 4, aspect: float = 1.0,
                       base: str = "clamped", ring: bool = True, t_ring: float | None = None,
                       w_ring: float | None = None) -> AxisymMesh:
    """A spherical cap loaded on its convex face (Fig. 1 of Gorissen et al. 2020).

    The cap has mid-surface radius R, thickness R/eta, polar angle theta, and
    its base in the plane z = R cos(theta) (their Eqs. S1f, S1h). With
    ``ring`` a ring of thickness ``t_ring`` (default R/30) runs under the base
    from the inner corner to ``w_ring`` (default R/10) beyond the outer corner
    (their Eqs. S6a-S6c). ``nt`` elements through the thickness; elements of
    about ``aspect`` times their thickness along the arc.

    base = "clamped": the bottom face of the ring (or, without ring, the base
    face of the cap) is fixed. base = "roller": only u_z = 0 at the outer base
    corner. base = "roller_ring_bottom": only u_z = 0 at the ring's bottom node
    below the outer corner. u_r = 0 on the axis in every case.

    Surfaces: "outer" (convex face, pole to outer base corner), "inner".
    Nodes: "pole_outer", "pole_mid", "pole_inner", "corner_outer", "corner_inner".
    """
    th = np.deg2rad(theta_deg)
    yb = R * np.cos(th)
    t = R / eta
    h = t / nt
    ns = max(4, int(round(R * th / (aspect * h))))
    b = _Builder()
    P = _cap_block(R, eta, yb, nt, ns)
    cap = b.add(P)
    quads = [_quads_of_block(cap)]
    mats = [np.zeros(len(quads[0]), int)]
    base_ids = cap[-1, :]                      # inner corner (j=0) to outer corner (j=nt)
    ring_bottom = None
    if ring:
        t_ring = R / 30.0 if t_ring is None else t_ring
        w_ring = R / 10.0 if w_ring is None else w_ring
        x_base = P[-1, :, 0]
        x_top = np.concatenate([x_base, _extend(x_base[-1], x_base[-1] + w_ring, h)])
        nr = max(1, int(round(t_ring / h)))
        RP = _ring_block(x_top, yb, t_ring, nr)
        shared = {(j, 0): int(base_ids[j]) for j in range(nt + 1)}
        rid = b.add(RP, shared)
        quads.append(_quads_of_block(rid))
        mats.append(np.zeros(len(quads[-1]), int))
        ring_bottom = rid[:, -1]
    X = b.coords()
    Q = _orient(X, np.concatenate(quads))
    fixed = np.zeros((b.n, 2), bool)
    fixed[np.abs(X[:, 0]) < 1e-14 * R, 0] = True
    if base == "clamped":
        fixed[ring_bottom if ring else base_ids] = True
    elif base == "roller":
        fixed[base_ids[-1], 1] = True
    elif base == "roller_ring_bottom":
        if not ring:
            raise ValueError("roller_ring_bottom needs the ring")
        fixed[ring_bottom[nt], 1] = True          # the ring's bottom node directly below the outer corner
    else:
        raise ValueError("base must be 'clamped', 'roller' or 'roller_ring_bottom'")
    mid = nt // 2
    if nt % 2:
        raise ValueError("use an even nt so that a node lies on the mid-surface at the pole")
    return AxisymMesh(X, Q, np.concatenate(mats), fixed,
                      surfaces=dict(outer=cap[:, -1].copy(), inner=cap[:, 0].copy()),
                      nodes=dict(pole_outer=int(cap[0, -1]), pole_mid=int(cap[0, mid]), pole_inner=int(cap[0, 0]),
                                 corner_outer=int(base_ids[-1]), corner_inner=int(base_ids[0])),
                      info=dict(kind="cap", R=R, eta=eta, theta=theta_deg, nt=nt, ns=ns, base=base, ring=ring,
                                y_base=yb, n_ring_layers=(nr if ring else 0)))


def actuator_geometry(R_i, eta_i, theta_i_deg, eta_o, theta_o_deg):
    """R_o and the centre offset Delta from their Eqs. S3a, S3b."""
    ti, to = np.deg2rad(theta_i_deg), np.deg2rad(theta_o_deg)
    num = (1 + 1 / (2 * eta_i)) ** 2 - np.cos(ti) ** 2
    den = (1 - 1 / (2 * eta_o)) ** 2 - np.cos(to) ** 2
    Ro = R_i * np.sqrt(num / den)
    Delta = R_i * (np.cos(ti) - np.cos(to) * np.sqrt(num / den))
    return float(Ro), float(Delta)


def actuator_mesh(eta_i: float, theta_i_deg: float, eta_o: float, theta_o_deg: float, *, R_i: float = 1.0,
                  h: float | None = None, nt_min: int = 4, t_ring: float | None = None,
                  w_ring: float | None = None, aspect: float = 1.0, joint: str = "bond") -> AxisymMesh:
    """Two caps joined at the base (Figs. S1, S2 of Gorissen et al. 2020).

    The inner cap (material 0) carries the ring of their Eqs. S6a-S6c; the outer
    cap (material 1), with R_o and Delta from Eqs. S3a-S3b, rests on the ring's
    top face between its inner and outer base corners and shares those nodes
    (joint = "bond", a perfect bond), or shares only point 6 with the inner cap
    (joint = "point6", the line contact of their Fig. S1; the rest of its base is
    free, without contact). Element size ``h`` (default: the thinner cap's
    thickness over ``nt_min``) through the thickness, ``aspect`` times ``h`` along
    the arcs. Supports: u_r = 0 on the axis, u_z = 0 at the contact point of the
    two caps (their point 6). Surfaces "inner_outer" (outer face of the
    inner cap) and "outer_inner" (inner face of the outer cap) both run from the
    axis to point 6.
    """
    Ro, Delta = actuator_geometry(R_i, eta_i, theta_i_deg, eta_o, theta_o_deg)
    yb = R_i * np.cos(np.deg2rad(theta_i_deg))
    ti, to = R_i / eta_i, Ro / eta_o
    h = min(ti, to) / nt_min if h is None else h
    nti, nto = max(2, int(round(ti / h))), max(2, int(round(to / h)))
    nti += nti % 2
    nto += nto % 2
    t_ring = R_i / 30.0 if t_ring is None else t_ring
    w_ring = R_i / 10.0 if w_ring is None else w_ring
    b = _Builder()
    th_i = np.deg2rad(theta_i_deg)
    nsi = max(4, int(round(R_i * th_i / (aspect * h))))
    Pi = _cap_block(R_i, eta_i, yb, nti, nsi)
    cap_i = b.add(Pi)
    phib_o = np.arccos((yb - Delta) / Ro)
    nso = max(4, int(round(Ro * phib_o / (aspect * h))))
    Po = _cap_block(Ro, eta_o, yb, nto, nso, center=Delta)
    x6_i, x6_o = Pi[-1, -1, 0], Po[-1, 0, 0]
    if abs(x6_i - x6_o) > 1e-9 * R_i:
        raise ValueError("the two caps do not meet at point 6")
    cap_o = b.add(Po, {(nso, 0): int(cap_i[-1, -1])})
    quads = [_quads_of_block(cap_i), _quads_of_block(cap_o)]
    mats = [np.zeros(len(quads[0]), int), np.ones(len(quads[1]), int)]
    x_top = np.concatenate([Pi[-1, :, 0], Po[-1, 1:, 0]])
    if Po[-1, -1, 0] >= x6_i + w_ring:
        raise ValueError("the outer cap's base is wider than the ring")
    x_top = np.concatenate([x_top, _extend(x_top[-1], x6_i + w_ring, h)])
    nr = max(1, int(round(t_ring / h)))
    RP = _ring_block(x_top, yb, t_ring, nr)
    shared = {(j, 0): int(cap_i[-1, j]) for j in range(nti + 1)}
    if joint == "bond":
        shared.update({(nti + j, 0): int(cap_o[-1, j]) for j in range(1, nto + 1)})
    elif joint != "point6":
        raise ValueError("joint must be 'bond' or 'point6'")
    rid = b.add(RP, shared)
    quads.append(_quads_of_block(rid))
    mats.append(np.zeros(len(quads[-1]), int))
    X = b.coords()
    Q = _orient(X, np.concatenate(quads))
    fixed = np.zeros((b.n, 2), bool)
    fixed[np.abs(X[:, 0]) < 1e-14 * R_i, 0] = True
    p6 = int(cap_i[-1, -1])
    fixed[p6, 1] = True
    return AxisymMesh(X, Q, np.concatenate(mats), fixed,
                      surfaces=dict(inner_outer=cap_i[:, -1].copy(), outer_inner=cap_o[:, 0].copy()),
                      nodes=dict(pole_i_outer=int(cap_i[0, -1]), pole_i_mid=int(cap_i[0, nti // 2]),
                                 pole_i_inner=int(cap_i[0, 0]), pole_o_outer=int(cap_o[0, -1]),
                                 pole_o_mid=int(cap_o[0, nto // 2]), pole_o_inner=int(cap_o[0, 0]), point6=p6),
                      info=dict(kind="actuator", R_i=R_i, R_o=Ro, Delta=Delta, eta_i=eta_i, theta_i=theta_i_deg,
                                eta_o=eta_o, theta_o=theta_o_deg, h=h, nti=nti, nto=nto, nsi=nsi, nso=nso,
                                aspect=aspect, joint=joint, ring_top=rid[:, 0].copy(),
                                y_base=yb, ring_bottom=float(yb - t_ring), n_ring_layers=nr,
                                cap_i=cap_i, cap_o=cap_o, ring=rid))


def thick_sphere_mesh(A: float, B: float, nt: int = 4, ns: int = 16) -> AxisymMesh:
    """Quarter meridian of a thick spherical shell, inner radius A, outer radius B, for checks.

    Symmetry: u_r = 0 on the axis, u_z = 0 on the equatorial plane. Surface
    "inner" runs from the pole to the equator. The mesh is the upper half of
    the shell, so its cavity term is the volume under "inner", half the
    cavity (sign +1); the whole cavity is twice that.
    """
    b = _Builder()
    r = A + (B - A) * np.arange(nt + 1) / nt
    phi = 0.5 * np.pi * np.arange(ns + 1) / ns
    P = np.empty((ns + 1, nt + 1, 2))
    P[..., 0] = r[None, :] * np.sin(phi)[:, None]
    P[..., 1] = r[None, :] * np.cos(phi)[:, None]
    P[0, :, 0] = 0.0
    P[-1, :, 1] = 0.0
    ids = b.add(P)
    X = b.coords()
    Q = _orient(X, _quads_of_block(ids))
    fixed = np.zeros((b.n, 2), bool)
    fixed[np.abs(X[:, 0]) < 1e-14, 0] = True
    fixed[np.abs(X[:, 1]) < 1e-14, 1] = True
    return AxisymMesh(X, Q, np.zeros(len(Q), int), fixed, surfaces=dict(inner=ids[:, 0].copy(),
                      outer=ids[:, -1].copy()), nodes=dict(pole_inner=int(ids[0, 0]), pole_outer=int(ids[0, -1])),
                      info=dict(kind="sphere", A=A, B=B, nt=nt, ns=ns))
