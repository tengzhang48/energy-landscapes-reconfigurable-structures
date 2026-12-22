"""Axisymmetric shell of revolution with a spherical rest shape: the energy of Knoche and Kierfeld (2011), discretised.

The continuum model (S. Knoche and J. Kierfeld, Phys. Rev. E 84, 046608, 2011,
doi:10.1103/PhysRevE.84.046608; Eqs. 3 to 7, 14, 33). A closed shell of rest
radius R0 is parametrised by the arc length s0 in [0, pi R0] of its rest
meridian, r0 = R0 sin(s0/R0), z0 = R0 (1 - cos(s0/R0)). An axisymmetric,
torsionless deformation moves the material point s0 to (r, z); psi is the slope
angle of the deformed meridian, (dr, dz) = lambda_s (cos psi, sin psi) ds0. The
strains are

    e_s = lambda_s - 1,  e_phi = r / r0 - 1,
    K_s = d psi / ds0 - d psi0 / ds0,  K_phi = (sin psi - sin psi0) / r0,

and the energy per rest area is

    w = 1/2 Y/(1 - nu^2) (e_s^2 + 2 nu e_s e_phi + e_phi^2) + 1/2 E_B (K_s^2 + 2 nu K_s K_phi + K_phi^2),

with Y = E H0 the surface Young modulus and E_B the bending modulus. The stored
energy is F = int 2 pi r0 w ds0 and the enclosed volume V = int pi r^2 dz.

The discretisation. Nodes at s0_i = i h, h = pi R0 / N, i = 0..N, carry (r_i, z_i);
r_0 = r_N = 0 (the poles stay on the axis) and z_0 = 0 (this removes the rigid
translation along the axis; the energy and the volume do not depend on it, so
the Hessian on the remaining unknowns has the same negative eigenvalues as the
full one, without its zero). The rest shape is the polygon inscribed in the
rest meridian, and every rest quantity is that of this polygon, so the rest
polygon is free of strain exactly:

- stretching lives on the segments: e_s from the segment length over its rest
  length 2 R0 sin(h/2), e_phi from the mean of the two nodal radii over its
  rest value; both at the segment midpoint, weighted by the rest area of the
  frustum, 2 pi rbar0 l0;
- bending lives at the nodes: K_s from the turning angle between the two
  segments at the node, minus its rest value h/R0, over the rest length l0;
  K_phi from the mean of the two segment angles (whose rest value is s0_i/R0
  exactly) as (sin psi_i - sin psi0_i) / r0_i; both at the node, weighted by the
  rest area of the node's half-segments. The coupling terms 2 nu e_s e_phi and
  2 nu K_s K_phi therefore multiply quantities taken at the same place.
- at a pole the meridian continues as its mirror image, so the turning angle
  there is twice the angle of the first (last) segment and K_phi = K_s (the two
  principal curvatures of a smooth surface of revolution are equal on the axis).
- the volume is that of the stack of frustums, sum pi/3 dz (r_a^2 + r_a r_b + r_b^2),
  exact for the polygon of revolution.

The scheme is of second order in h (verification/axisym_shell). Units are free;
the paper's are R0 = 1 and Y = 1, so that E_B is the reduced bending modulus
E_B/(E H0 R0^2) of its Eq. 29.

The unknowns q are the displacements of the free coordinates from the rest
polygon: q = (r_1 .. r_{N-1}, z_1 .. z_N) - rest. The object has the interface
of :mod:`reconfig.volume_control`: ``energy``, ``grad_energy``, ``volume`` (the
enclosed volume, not its change), ``grad_volume`` and ``hessian(q, p)`` (sparse
Hessian of E - p V, assembled from 10 Hessian-vector products: the energy
couples nodes at most two apart, so nodes five apart share a colour).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import jax as _rjax  # noqa: F401  (turns on 64-bit JAX)
import jax
import jax.numpy as jnp


class AxisymShell:
    """Closed axisymmetric shell with a spherical rest shape (Knoche and Kierfeld 2011), N segments per meridian."""

    def __init__(self, N: int, EB: float, nu: float = 0.5, R0: float = 1.0, Y: float = 1.0):
        self.N = int(N)
        self.EB = float(EB)
        self.nu = float(nu)
        self.R0 = float(R0)
        self.Y = float(Y)
        N = self.N
        h = np.pi / N
        self.h = h
        self.s0 = R0 * h * np.arange(N + 1)
        th = h * np.arange(N + 1)
        r0 = R0 * np.sin(th)
        r0[0] = r0[-1] = 0.0
        z0 = R0 * (1.0 - np.cos(th))
        self.r0, self.z0 = r0, z0
        self.l0 = 2.0 * R0 * np.sin(h / 2.0)                     # rest length of every segment
        self.rbar0 = 0.5 * (r0[:-1] + r0[1:])                     # rest radius at segment midpoints
        self.A_seg = 2.0 * np.pi * self.rbar0 * self.l0           # rest area of each frustum
        A_node = np.zeros(N + 1)
        A_node[:-1] += np.pi * self.l0 / 2.0 * (r0[:-1] + self.rbar0)
        A_node[1:] += np.pi * self.l0 / 2.0 * (r0[1:] + self.rbar0)
        self.A_node = A_node                                     # rest area of each node's half-segments
        self.psi0_node = th[1:-1]                                 # rest value of the mean segment angle at nodes
        self.n_free = 2 * N - 1
        self.q_rest = np.zeros(self.n_free)
        self.V0 = float(self._volume_x(jnp.asarray(r0), jnp.asarray(z0)))
        self.A0 = float(np.sum(self.A_seg))
        self._build()

    # ------------------------------------------------------------------ geometry
    def full_x(self, q):
        """Nodal (r, z) of the state q (JAX arrays)."""
        N = self.N
        q = jnp.asarray(q)
        r = jnp.asarray(self.r0).at[1:N].add(q[: N - 1])
        z = jnp.asarray(self.z0).at[1:].add(q[N - 1:])
        return r, z

    def q_of(self, r, z):
        """The unknowns q of nodal coordinates (r, z); z is shifted so that z_0 = 0, r_0 and r_N must be 0."""
        r = np.asarray(r, float)
        z = np.asarray(z, float) - float(z[0])
        return np.concatenate([r[1:-1] - self.r0[1:-1], z[1:] - self.z0[1:]])

    def shape(self, q):
        r, z = self.full_x(q)
        return np.asarray(r), np.asarray(z)

    @staticmethod
    def _volume_x(r, z):
        dz = z[1:] - z[:-1]
        return jnp.sum(jnp.pi / 3.0 * dz * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2))

    def _strains_x(self, r, z):
        """e_s, e_phi on segments; K_s, K_phi on nodes (poles included); segment angles psi."""
        dr = r[1:] - r[:-1]
        dz = z[1:] - z[:-1]
        ell = jnp.sqrt(dr ** 2 + dz ** 2)
        es = ell / self.l0 - 1.0
        ephi = 0.5 * (r[:-1] + r[1:]) / jnp.asarray(self.rbar0) - 1.0
        psi = jnp.unwrap(jnp.arctan2(dz, dr))                    # continuous segment angles, psi[0] near 0
        dpsi = psi[1:] - psi[:-1]                                # turning angle at interior nodes
        h = self.h
        Ks_in = (dpsi - h) / self.l0
        Kphi_in = (jnp.sin(0.5 * (psi[1:] + psi[:-1])) - jnp.sin(jnp.asarray(self.psi0_node))) / jnp.asarray(self.r0[1:-1])
        Ks_s = (2.0 * psi[0] - h) / self.l0                      # south pole: mirror image of the first segment
        Ks_n = (2.0 * (jnp.pi - psi[-1]) - h) / self.l0          # north pole
        Ks = jnp.concatenate([Ks_s[None], Ks_in, Ks_n[None]])
        Kphi = jnp.concatenate([Ks_s[None], Kphi_in, Ks_n[None]])
        return es, ephi, Ks, Kphi, psi, ell

    def _energy_x(self, r, z, EB):
        es, ephi, Ks, Kphi, _, _ = self._strains_x(r, z)
        nu = self.nu
        ws = 0.5 * self.Y / (1.0 - nu ** 2) * (es ** 2 + 2.0 * nu * es * ephi + ephi ** 2)
        wb = 0.5 * EB * (Ks ** 2 + 2.0 * nu * Ks * Kphi + Kphi ** 2)
        return jnp.sum(jnp.asarray(self.A_seg) * ws) + jnp.sum(jnp.asarray(self.A_node) * wb)

    def _energy_parts_x(self, r, z, EB):
        es, ephi, Ks, Kphi, _, _ = self._strains_x(r, z)
        nu = self.nu
        ws = 0.5 * self.Y / (1.0 - nu ** 2) * (es ** 2 + 2.0 * nu * es * ephi + ephi ** 2)
        wb = 0.5 * EB * (Ks ** 2 + 2.0 * nu * Ks * Kphi + Kphi ** 2)
        return jnp.sum(jnp.asarray(self.A_seg) * ws), jnp.sum(jnp.asarray(self.A_node) * wb)

    def _energy_q(self, q, EB):
        r, z = self.full_x(q)
        return self._energy_x(r, z, EB)

    def _volume_q(self, q):
        r, z = self.full_x(q)
        return self._volume_x(r, z)

    # ------------------------------------------------------------------ compiled functions
    def _build(self):
        self._E = jax.jit(self._energy_q)
        self._gE = jax.jit(jax.grad(self._energy_q))
        self._V = jax.jit(self._volume_q)
        self._gV = jax.jit(jax.grad(self._volume_q))
        self._Ex = jax.jit(self._energy_x)
        self._parts = jax.jit(lambda q, EB: self._energy_parts_x(*self.full_x(q), EB))

        def hvp_E(q, v, EB):
            return jax.jvp(lambda x: jax.grad(self._energy_q)(x, EB), (q,), (v,))[1]

        def hvp_V(q, v):
            return jax.jvp(jax.grad(self._volume_q), (q,), (v,))[1]

        self._hvpE = jax.jit(jax.vmap(hvp_E, in_axes=(None, 0, None)))
        self._hvpV = jax.jit(jax.vmap(hvp_V, in_axes=(None, 0)))
        # colouring: dof k belongs to node node_of[k]; nodes at most 2 apart interact
        N = self.N
        node_of = np.concatenate([np.arange(1, N), np.arange(1, N + 1)])
        comp_of = np.concatenate([np.zeros(N - 1, int), np.ones(N, int)])
        color = (node_of % 5) + 5 * comp_of
        P = np.zeros((10, self.n_free))
        P[color, np.arange(self.n_free)] = 1.0
        self._probes = jnp.asarray(P)
        rows, cols = np.nonzero(np.abs(node_of[:, None] - node_of[None, :]) <= 2)
        self._rows = rows
        self._cols = cols
        self._col_color = color[self._cols]

    def energy(self, q):
        return self._E(jnp.asarray(q, dtype=jnp.float64), self.EB)

    def grad_energy(self, q):
        return self._gE(jnp.asarray(q, dtype=jnp.float64), self.EB)

    def volume(self, q):
        return self._V(jnp.asarray(q, dtype=jnp.float64))

    def grad_volume(self, q):
        return self._gV(jnp.asarray(q, dtype=jnp.float64))

    def energy_parts(self, q):
        """(stretching energy, bending energy)."""
        a, b = self._parts(jnp.asarray(q, dtype=jnp.float64), self.EB)
        return float(a), float(b)

    def energy_full(self, r, z):
        """Energy of arbitrary nodal coordinates (for the translation check)."""
        return float(self._Ex(jnp.asarray(r), jnp.asarray(z), self.EB))

    def hessian(self, q, p: float = 0.0) -> sp.csc_matrix:
        """Sparse Hessian of E - p V at q (exact, from 10 Hessian-vector products each)."""
        q = jnp.asarray(q, dtype=jnp.float64)
        HE = np.asarray(self._hvpE(q, self._probes, self.EB))       # (10, n)
        HV = np.asarray(self._hvpV(q, self._probes))
        Hc = HE - p * HV
        vals = Hc[self._col_color, self._rows]
        H = sp.coo_matrix((vals, (self._rows, self._cols)), shape=(self.n_free, self.n_free)).tocsc()
        return 0.5 * (H + H.T)

    def hessian_dense(self, q, p: float = 0.0) -> np.ndarray:
        """Dense Hessian of E - p V by automatic differentiation (for checks)."""
        q = jnp.asarray(q, dtype=jnp.float64)
        HE = jax.hessian(self._energy_q)(q, self.EB)
        HV = jax.hessian(self._volume_q)(q)
        return np.asarray(HE - p * HV)

    # ------------------------------------------------------------------ output
    def strains(self, q):
        """Dict of e_s, e_phi (segments), K_s, K_phi (nodes), segment angles psi, segment lengths."""
        r, z = self.full_x(q)
        es, ephi, Ks, Kphi, psi, ell = self._strains_x(r, z)
        return dict(es=np.asarray(es), ephi=np.asarray(ephi), Ks=np.asarray(Ks), Kphi=np.asarray(Kphi),
                    psi=np.asarray(psi), ell=np.asarray(ell))

    def meridional_curvature(self, q):
        """kappa_s = d psi / ds at the interior nodes (turning angle over the mean of the two deformed segment
        lengths), with the rest arc length s0 of the nodes."""
        st = self.strains(q)
        dpsi = np.diff(st["psi"])
        ds = 0.5 * (st["ell"][1:] + st["ell"][:-1])
        return self.s0[1:-1], dpsi / ds

    def edge_curvature(self, q):
        """Largest kappa_s (the rim of a dimple) and where: nodal maximum, and the vertex of the parabola through
        the largest nodal value and its two neighbours (in s0)."""
        s, k = self.meridional_curvature(q)
        j = int(np.argmax(k))
        out = dict(kappa_node=float(k[j]), s0_node=float(s[j]), j=j + 1)
        if 0 < j < len(k) - 1:
            y0, y1, y2 = k[j - 1], k[j], k[j + 1]
            den = y0 - 2 * y1 + y2
            t = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            out["kappa_fit"] = float(y1 - 0.25 * (y0 - y2) * t)
            out["s0_fit"] = float(s[j] + t * (s[1] - s[0]))
        else:
            out["kappa_fit"], out["s0_fit"] = out["kappa_node"], out["s0_node"]
        return out

    def self_intersects(self, q) -> bool:
        """True when two non-adjacent segments of the meridian (or of the meridian and its mirror image across
        the axis) cross."""
        r, z = self.shape(q)
        return bool(meridian_crossings(r, z))


def meridian_crossings(r, z, tol: float = 0.0):
    """Crossings of the surface of revolution with itself, from its meridian (r, z) from pole to pole: pairs (i, j)
    of crossing, non-adjacent segments of the closed curve made of the meridian and its mirror image across the axis
    (segment indices over that closed curve; the mirror segments are numbered after the meridian's). A node with
    r < 0 also counts, as (-1, -1)."""
    r = np.asarray(r, float)
    z = np.asarray(z, float)
    out = []
    if np.any(r[1:-1] < -tol):
        out.append((-1, -1))
    P = np.concatenate([np.column_stack([r, z]), np.column_stack([-r[::-1], z[::-1]])[1:-1]])
    a = P
    b = np.roll(P, -1, axis=0)
    n = len(a)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    for i in range(n):
        cand = np.nonzero((lo[i + 2:, 0] <= hi[i, 0]) & (hi[i + 2:, 0] >= lo[i, 0])
                          & (lo[i + 2:, 1] <= hi[i, 1]) & (hi[i + 2:, 1] >= lo[i, 1]))[0] + i + 2
        for j in cand:
            if i == 0 and j == n - 1:
                continue                     # adjacent across the closing node
            d1 = _orient(a[i], b[i], a[j])
            d2 = _orient(a[i], b[i], b[j])
            d3 = _orient(a[j], b[j], a[i])
            d4 = _orient(a[j], b[j], b[i])
            if d1 * d2 < 0 and d3 * d4 < 0:
                out.append((i, j))
    return out


def _orient(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def sphere_branch(p: float, nu: float = 0.5, R0: float = 1.0, Y: float = 1.0):
    """Closed form of the spherical branch (Eqs. 31, 32): radius, volume, energy and stretch at pressure p.

    R solves R^2 - 2 Y/(p (1 - nu)) (R - R0) = 0; the energy is 4 pi R0^2 Y (R/R0 - 1)^2 / (1 - nu)
    (both strains equal R/R0 - 1, no bending)."""
    if p == 0.0:
        R = R0
    else:
        a = Y / (p * (1.0 - nu))
        R = a + np.sqrt(a * a - 2.0 * a * R0) if p < 0 else a - np.sqrt(a * a - 2.0 * a * R0)
    lam = R / R0
    return dict(R=R, V=4.0 * np.pi / 3.0 * R ** 3, F=4.0 * np.pi * R0 ** 2 * Y * (lam - 1.0) ** 2 / (1.0 - nu),
                lam=lam)


def sphere_pressure(lam: float, nu: float = 0.5, R0: float = 1.0, Y: float = 1.0) -> float:
    """Pressure of the spherical branch at stretch lam = R/R0 (Eq. 31 solved for p)."""
    return 2.0 * Y * (lam - 1.0) / ((1.0 - nu) * R0 * lam ** 2)
