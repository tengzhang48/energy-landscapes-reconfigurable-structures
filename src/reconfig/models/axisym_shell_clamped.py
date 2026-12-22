"""Open hemispherical shell clamped at its equator, on the meridian-discretised energy of Knoche and
Kierfeld (2011), with a dimple defect in the stress-free shape and the pressure as an enthalpy.

The continuum energy is that of :mod:`reconfig.models.axisym_shell` (S. Knoche and J. Kierfeld,
Phys. Rev. E 84, 046608, 2011, doi:10.1103/PhysRevE.84.046608; Eqs. 3 to 7): a Hookean shell
(surface Young modulus Y, bending modulus EB, Poisson ratio nu) with the strains

    e_s = lambda_s - 1,  e_phi = r / r0 - 1,
    K_s = d psi / ds0 - d psi0 / ds0,  K_phi = (sin psi - sin psi0) / r0,

per rest area

    w = 1/2 Y/(1 - nu^2) (e_s^2 + 2 nu e_s e_phi + e_phi^2) + 1/2 EB (K_s^2 + 2 nu K_s K_phi + K_phi^2).

The shell here is OPEN: the meridian runs from the north pole (s0 = 0) to the equator (s0 = L0), the
edge is clamped, and the pressure p acts on the shell as a live load, written with the volume V
enclosed between the shell and the plane of the equator (the edge does not move, so the closing
plane contributes a constant virtual work): the potential at pressure p is G = E + p V, with p > 0
the depressurisation of the inside (the load that buckles the dome inward).

The stress-free shape is a hemisphere of radius R carrying an inward dimple at the pole (the
"geometric defect" of Abbasi, Yan and Reis 2021, Eq. 2): the rest radius at polar angle beta is
R + wI(beta) with

    wI(beta) = -delta (1 - beta^2 / beta0^2)^2  for beta <= beta0,   0 beyond,

with delta the amplitude and beta0 the half angular width. The nodes are placed at equal REST arc
length along this meridian and every rest quantity (segment lengths, rest angles, rest turning
angles, rest areas) is that of the inscribed polygon, so the rest state is free of strain exactly,
with or without the defect.

Boundary conditions. The pole stays on the axis (r = 0 at node 0) and the meridian continues there
as its mirror image (smoothness at the pole, K_phi = K_s). The equatorial edge is clamped: the last
two nodes are held at their rest position, which fixes the edge point and the direction of the last
segment (a clamped condition applied to the discrete curve; the true clamped solution displaces the
penultimate node by O(h^2), the same order as the scheme, checked by refinement). The axial
position z_0 of the pole is free: without a probe it is an unknown, with a probe it is the imposed
coordinate (the probe pushes the pole along the axis, radially inward at the pole, and
F = -dG/dz_0 is the probe force).

Interface convention: the methods ``hessian(q, pi)`` and the branch solvers take the API
parameter ``pi`` of the E - pi V form used by :mod:`reconfig.volume_control`; a depressurisation
p > 0 here corresponds to pi = -p (the example passes the negated value).

The unknowns q are, in this order, the free coordinates relative to the rest polygon:
q = (r_1 .. r_{N-2}, z_0, z_1 .. z_{N-2}), of size 2N - 3. The object has the interface of
:mod:`reconfig.volume_control` (energy, grad_energy, volume, grad_volume, hessian) with the
potential E - p V.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import jax as _rjax  # noqa: F401  (turns on 64-bit JAX)
import jax
import jax.numpy as jnp


def defect_depth(beta, delta, beta0):
    """Inward depth of the dimple rest shape at polar angle beta (Eq. 2, positive inward)."""
    b = np.asarray(beta, float)
    inner = np.where(b <= beta0, (1.0 - (b / beta0) ** 2) ** 2, 0.0)
    return delta * inner


class ClampedDomeShell:
    """Open hemisphere (with optional dimple defect at the pole), clamped at the equator, N segments
    on the meridian from the pole to the edge."""

    def __init__(self, N: int, EB: float, nu: float = 0.5, R: float = 1.0, Y: float = 1.0,
                 delta: float = 0.0, beta0: float | None = None):
        self.N = int(N)
        self.EB = float(EB)
        self.nu = float(nu)
        self.R = float(R)
        self.Y = float(Y)
        self.delta = float(delta)
        self.beta0 = float("inf") if beta0 is None else float(beta0)
        N = self.N
        # ---- rest shape: hemisphere of radius R with the inward dimple, equal rest arc length
        b = np.linspace(0.0, 0.5 * np.pi, 20001)
        rad = self.R - defect_depth(b, self.delta, self.beta0)
        r = rad * np.sin(b)
        z = rad * np.cos(b)
        ds = np.hypot(np.diff(r), np.diff(z))
        s = np.concatenate([[0.0], np.cumsum(ds)])
        L0 = s[-1]
        self.L0 = L0
        self.s0 = np.linspace(0.0, L0, N + 1)
        beta = np.interp(self.s0, s, b)
        rad = self.R - defect_depth(beta, self.delta, self.beta0)
        r0 = rad * np.sin(beta)
        z0 = rad * np.cos(beta)
        r0[0] = 0.0
        self.beta = beta
        self.r0, self.z0 = r0, z0
        # ---- rest quantities of the inscribed polygon
        dr, dz = np.diff(r0), np.diff(z0)
        self.l0 = np.hypot(dr, dz)                                    # rest segment lengths
        lbar0 = np.empty(N + 1)                                       # mean rest length at nodes
        lbar0[0], lbar0[-1] = self.l0[0], self.l0[-1]
        lbar0[1:-1] = 0.5 * (self.l0[:-1] + self.l0[1:])
        self.lbar0 = lbar0
        psi0 = np.unwrap(np.arctan2(dz, dr))                          # rest segment angles
        self.psi0 = psi0
        self.dpsi0 = psi0[1:] - psi0[:-1]                             # rest turning at nodes 1..N
        self.rbar0 = 0.5 * (r0[:-1] + r0[1:])
        self.A_seg = 2.0 * np.pi * self.rbar0 * self.l0               # rest area of each frustum
        A_node = np.zeros(N + 1)
        A_node[:-1] += np.pi * self.l0 / 2.0 * (r0[:-1] + self.rbar0)
        A_node[1:] += np.pi * self.l0 / 2.0 * (r0[1:] + self.rbar0)
        self.A_node = A_node
        # bending acts on nodes 0 (pole) .. N-1 (the clamp node N carries no unknown); the mean rest
        # segment angle psi0_node[j] is that at node j+1 (nodes 1..N-1)
        self.psi0_node = 0.5 * (psi0[1:] + psi0[:-1])
        # ---- unknowns q = (r_1..r_{N-2}, z_0..z_{N-2});  nodes N-1 and N clamped, r_0 = 0
        self.n_free = 2 * N - 3
        self.i_z0 = N - 2                                             # index of z_0 in q
        self.q_rest = np.zeros(self.n_free)
        self.V0 = float(self._volume_x(jnp.asarray(r0), jnp.asarray(z0)))
        self.A0 = float(np.sum(self.A_seg))
        self._build()

    # ------------------------------------------------------------------ geometry
    def full_x(self, q):
        """Nodal (r, z) of the state q (JAX arrays, full N+1 nodes; nodes N-1, N at rest)."""
        N = self.N
        q = jnp.asarray(q)
        r = jnp.asarray(self.r0).at[1:N - 1].add(q[: N - 2])
        z = jnp.asarray(self.z0).at[: N - 1].add(q[N - 2:])
        return r, z

    def q_of(self, r, z):
        """The unknowns q of nodal coordinates (r, z); the coordinates of nodes N-1 and N and r_0 are
        discarded (they are the clamped ones)."""
        r = np.asarray(r, float)
        z = np.asarray(z, float)
        m = self.N - 1
        return np.concatenate([r[1:m] - self.r0[1:m], z[:m] - self.z0[:m]])

    def shape(self, q):
        r, z = self.full_x(q)
        return np.asarray(r), np.asarray(z)

    @staticmethod
    def _volume_x(r, z):
        dz = z[:-1] - z[1:]                                           # pole above equator
        return jnp.sum(jnp.pi / 3.0 * dz * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2))

    def _strains_x(self, r, z):
        """e_s, e_phi on the N segments; K_s, K_phi on the nodes 0..N-1 (pole included); psi."""
        dr = r[1:] - r[:-1]
        dz = z[1:] - z[:-1]
        ell = jnp.sqrt(dr ** 2 + dz ** 2)
        es = ell / jnp.asarray(self.l0) - 1.0
        ephi = 0.5 * (r[:-1] + r[1:]) / jnp.asarray(self.rbar0) - 1.0
        psi = jnp.unwrap(jnp.arctan2(dz, dr))                         # psi[0] near -pi/2 (down)
        # pole (node 0): the meridian continues as its mirror image across the axis
        Ks_p = 2.0 * (psi[0] - jnp.asarray(self.psi0)[0]) / jnp.asarray(self.lbar0)[0]
        dpsi = psi[1:-1] - psi[:-2]                                   # turning at nodes 1..N-2
        Ks_in = (dpsi - jnp.asarray(self.dpsi0)[:-1]) / jnp.asarray(self.lbar0)[1:-2]
        Ks_e = ((psi[-1] - psi[-2]) - jnp.asarray(self.dpsi0)[-1]) / jnp.asarray(self.lbar0)[-2]
        Ks = jnp.concatenate([Ks_p[None], Ks_in, Ks_e[None]])
        sm = 0.5 * (psi[1:] + psi[:-1])                               # mean segment angle at nodes 1..N-1
        Kphi_in = (jnp.sin(sm[:-1]) - jnp.sin(jnp.asarray(self.psi0_node)[:-1])) / jnp.asarray(self.r0)[1:-2]
        Kphi_e = (jnp.sin(sm[-1]) - jnp.sin(jnp.asarray(self.psi0_node)[-1])) / jnp.asarray(self.r0)[-2]
        Kphi = jnp.concatenate([Ks_p[None], Kphi_in, Kphi_e[None]])   # K_phi = K_s at the pole only
        return es, ephi, Ks, Kphi, psi, ell

    def _energy_x(self, r, z):
        es, ephi, Ks, Kphi, _, _ = self._strains_x(r, z)
        nu = self.nu
        ws = 0.5 * self.Y / (1.0 - nu ** 2) * (es ** 2 + 2.0 * nu * es * ephi + ephi ** 2)
        wb = 0.5 * self.EB * (Ks ** 2 + 2.0 * nu * Ks * Kphi + Kphi ** 2)
        return (jnp.sum(jnp.asarray(self.A_seg) * ws)
                + jnp.sum(jnp.asarray(self.A_node[:-1]) * wb))

    def _energy_parts_x(self, r, z):
        es, ephi, Ks, Kphi, _, _ = self._strains_x(r, z)
        nu = self.nu
        ws = 0.5 * self.Y / (1.0 - nu ** 2) * (es ** 2 + 2.0 * nu * es * ephi + ephi ** 2)
        wb = 0.5 * self.EB * (Ks ** 2 + 2.0 * nu * Ks * Kphi + Kphi ** 2)
        return jnp.sum(jnp.asarray(self.A_seg) * ws), jnp.sum(jnp.asarray(self.A_node[:-1]) * wb)

    def _energy_q(self, q):
        r, z = self.full_x(q)
        return self._energy_x(r, z)

    def _volume_q(self, q):
        r, z = self.full_x(q)
        return self._volume_x(r, z)

    # ------------------------------------------------------------------ compiled functions
    def _build(self):
        self._E = jax.jit(self._energy_q)
        self._gE = jax.jit(jax.grad(self._energy_q))
        self._V = jax.jit(self._volume_q)
        self._gV = jax.jit(jax.grad(self._volume_q))
        self._parts = jax.jit(lambda q: self._energy_parts_x(*self.full_x(q)))

        def hvp_E(q, v):
            return jax.jvp(jax.grad(self._energy_q), (q,), (v,))[1]

        def hvp_V(q, v):
            return jax.jvp(jax.grad(self._volume_q), (q,), (v,))[1]

        self._hvpE = jax.jit(jax.vmap(hvp_E, in_axes=(None, 0)))
        self._hvpV = jax.jit(jax.vmap(hvp_V, in_axes=(None, 0)))
        # colouring: dof k belongs to node node_of[k]; nodes at most 2 apart interact
        N = self.N
        node_of = np.concatenate([np.arange(1, N - 1), np.arange(0, N - 1)])
        comp_of = np.concatenate([np.zeros(N - 2, int), np.ones(N - 1, int)])
        color = (node_of % 5) + 5 * comp_of
        P = np.zeros((10, self.n_free))
        P[color, np.arange(self.n_free)] = 1.0
        self._probes = jnp.asarray(P)
        rows, cols = np.nonzero(np.abs(node_of[:, None] - node_of[None, :]) <= 2)
        self._rows = rows
        self._cols = cols
        self._col_color = color[self._cols]

    def energy(self, q):
        return self._E(jnp.asarray(q, dtype=jnp.float64))

    def grad_energy(self, q):
        return self._gE(jnp.asarray(q, dtype=jnp.float64))

    def volume(self, q):
        return self._V(jnp.asarray(q, dtype=jnp.float64))

    def grad_volume(self, q):
        return self._gV(jnp.asarray(q, dtype=jnp.float64))

    def energy_parts(self, q):
        """(stretching energy, bending energy)."""
        a, b = self._parts(jnp.asarray(q, dtype=jnp.float64))
        return float(a), float(b)

    def hessian(self, q, p: float = 0.0) -> sp.csc_matrix:
        """Sparse Hessian of E - p V at q (exact, from 10 Hessian-vector products each)."""
        q = jnp.asarray(q, dtype=jnp.float64)
        HE = np.asarray(self._hvpE(q, self._probes))                  # (10, n)
        HV = np.asarray(self._hvpV(q, self._probes))
        Hc = HE - p * HV
        vals = Hc[self._col_color, self._rows]
        H = sp.coo_matrix((vals, (self._rows, self._cols)), shape=(self.n_free, self.n_free)).tocsc()
        return 0.5 * (H + H.T)

    def hessian_dense(self, q, p: float = 0.0) -> np.ndarray:
        """Dense Hessian of E - p V by automatic differentiation (for checks)."""
        q = jnp.asarray(q, dtype=jnp.float64)
        HE = jax.hessian(self._energy_q)(q)
        HV = jax.hessian(self._volume_q)(q)
        return np.asarray(HE - p * HV)

    # ------------------------------------------------------------------ output
    def strains(self, q):
        """Dict of e_s, e_phi (segments), K_s, K_phi (nodes 0..N-1), psi, segment lengths."""
        r, z = self.full_x(q)
        es, ephi, Ks, Kphi, psi, ell = self._strains_x(r, z)
        return dict(es=np.asarray(es), ephi=np.asarray(ephi), Ks=np.asarray(Ks), Kphi=np.asarray(Kphi),
                    psi=np.asarray(psi), ell=np.asarray(ell))

    def max_membrane_strain(self, q):
        """Largest absolute membrane strain in the state q (condition of the Hookean shell)."""
        st = self.strains(q)
        return float(max(np.max(np.abs(st["es"])), np.max(np.abs(st["ephi"]))))

    def pole_z(self, q):
        return float(np.asarray(self.full_x(q)[1][0]))

    def xi(self, q, q_ref):
        """Indentation depth: downward displacement of the pole from the reference state q_ref."""
        return float(self.pole_z(q_ref) - self.pole_z(q))
