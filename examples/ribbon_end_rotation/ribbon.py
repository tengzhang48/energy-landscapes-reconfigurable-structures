"""The clamped ribbon of Huang et al., J. Mech. Phys. Solids 190, 105721 (2024).

Paper values (Section 5, p. 9): L = 1 m, W = 0.2 m, h = 0.01 m, E = 100 MPa,
rho = 1000 kg/m^3, EI1/EI2 = 400, GJ/EI2 = 1.4562; N = 200 nodes. Loading
(Section 2 and Eq. 7): the right end is moved to (L - dL, -dW, 0) with its
frame fixed (m1 = e_z, m2 = -e_y, m3 = e_x); the left end stays at the origin
and its frame is rotated by alpha about +e_y. Units: m, N, J, s.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import reconfig.jax as rj  # noqa: F401  (64-bit JAX)
import jax
import jax.numpy as jnp

from reconfig.models.discrete_elastic_rod import (ClampedEnds, RibbonRod, banded_plan, mid_values,
                                                 pack, rotation_y, unpack)

PAPER = dict(L=1.0, W=0.2, h=0.01, E=100e6, rho=1000.0, EI1_over_EI2=400.0, GJ_over_EI2=1.4562, N=200)


def paper_rod(n_nodes: int = PAPER["N"]) -> RibbonRod:
    p = PAPER
    EI2 = p["E"] * p["W"] * p["h"] ** 3 / 12.0
    return RibbonRod(n_nodes=n_nodes, length=p["L"], EA=p["E"] * p["W"] * p["h"],
                     EI1=p["EI1_over_EI2"] * EI2, EI2=EI2, GJ=p["GJ_over_EI2"] * EI2)


@dataclass
class Ribbon:
    """The clamped ribbon as an energy of the unknowns u (free entries of q).

    ``energy(u, alpha, dL, dW)``: the three loads are arguments, so changing
    them does not recompile. ``q(u, alpha, dL, dW)`` gives the full vector.
    """
    n_nodes: int = PAPER["N"]
    rod: RibbonRod = field(init=False)

    def __post_init__(self):
        self.rod = paper_rod(self.n_nodes)
        self.clamps = ClampedEnds(self.rod)
        self.free = self.clamps.free_index
        self.n = self.free.size
        rod, clamps, L = self.rod, self.clamps, self.rod.length

        def fixed(alpha, dL, dW):
            return clamps.end_values(jnp.zeros(3), rotation_y(alpha),
                                     jnp.array([L - dL, -dW, 0.0]), jnp.eye(3))

        def q_of(u, alpha, dL, dW):
            return clamps.assemble(u, fixed(alpha, dL, dW))

        def energy(u, alpha, dL, dW):
            return rod.energy(q_of(u, alpha, dL, dW))

        self.fixed_values, self.q_of, self.energy = fixed, q_of, energy
        self.plan = banded_plan(self.n, 10)
        self.E = jax.jit(energy)
        self.G = jax.jit(jax.grad(energy))

        def mid(u, alpha, dL, dW):
            m = mid_values(rod, q_of(u, alpha, dL, dW))
            return m["z_mid"], m["m1y_mid"]

        self._mid = jax.jit(mid)

    def u_of(self, q):
        return jnp.asarray(np.asarray(q)[self.free])

    def mid(self, u, alpha, dL, dW):
        """Midpoint height z(1/2) and the y-component of the midpoint normal m1(1/2)."""
        z, ny = self._mid(jnp.asarray(u), alpha, dL, dW)
        return float(z), float(ny)

    def mode_name(self, u, alpha, dL, dW):
        z, ny = self.mid(u, alpha, dL, dW)
        return ("U+" if z > 0 else "U-") + ("S+" if ny > 0 else "S-")

    def buckled_guess(self, dL, dW, sign=+1.0):
        """A start for minimisation only: the planar first mode z ~ (1 - cos 2 pi s/L)
        with the small-slope amplitude for this end-shortening, shifted in y by the
        smooth profile -dW (3 r^2 - 2 r^3), r = s/L (zero slope at both clamps), and the
        material normal as close to e_z as the tangent allows."""
        rod = self.rod
        N, L = rod.n_nodes, rod.length
        s = np.linspace(0.0, L, N)
        r = s / L
        A = (2.0 / np.pi) * np.sqrt(dL * L)
        x = s * (1.0 - dL / L)
        z = sign * 0.5 * A * (1.0 - np.cos(2 * np.pi * r))
        y = -dW * (3 * r ** 2 - 2 * r ** 3)
        X = np.stack([x, y, z], axis=1)
        th = rod.theta_from_frames(X, np.tile([0.0, 0.0, 1.0], (N - 1, 1)))
        return self.u_of(pack(X, th))

    def random_start(self, dL, dW, sign, seed, amp_x=0.02, amp_theta=0.3, n_modes=4):
        """The buckled guess plus random low modes: positions amp_x / k and edge angles
        amp_theta / k times sin(k pi s / L), k = 1 .. n_modes, with normal random weights."""
        rng = np.random.default_rng(seed)
        N = self.rod.n_nodes
        X, th = unpack(self.q_of(self.buckled_guess(dL, dW, sign), 0.0, dL, dW), N)
        X, th = np.array(X), np.array(th)
        s = np.linspace(0.0, 1.0, N)
        se = 0.5 * (s[1:] + s[:-1])
        for k in range(1, n_modes + 1):
            X[1:-1] += np.outer(np.sin(k * np.pi * s[1:-1]), amp_x / k * rng.standard_normal(3))
            th[1:-1] += amp_theta / k * rng.standard_normal() * np.sin(k * np.pi * se[1:-1])
        return self.u_of(pack(X, th))

    # -- stable shapes and branches ---------------------------------------------
    def index(self, u, alpha, dL, dW, shift=0.0):
        """Number of Hessian eigenvalues below -shift (exact, from the inertia)."""
        from reconfig.jax.hessian import count_below, sparse_hessian
        H = sparse_hessian(self.energy, jnp.asarray(u), self.plan, (alpha, dL, dW))
        return count_below(H, -shift)

    def find_modes(self, dL, dW, alpha=0.0, seeds=range(4), signs=(+1, -1), gtol=1e-5, log=None):
        """Stable shapes from random starts (random_start for each sign and seed),
        minimised by trust-region Newton steps and checked by their index. Returns a
        dict: mode name -> (u, energy), the lowest-energy state of each name, and the
        list of all outcomes (name, energy, index, converged, steps)."""
        from reconfig.jax.newton import newton_minimize
        best, runs = {}, []
        for sign in signs:
            for seed in seeds:
                u0 = self.random_start(dL, dW, sign, seed)
                r = newton_minimize(self.energy, u0, self.plan, args=(alpha, dL, dW), gtol=gtol,
                                    radius=0.05, max_steps=2000)
                idx = self.index(r.x, alpha, dL, dW)
                name = self.mode_name(r.x, alpha, dL, dW)
                runs.append(dict(sign=sign, seed=seed, name=name, energy=r.energy, index=idx,
                                 converged=r.converged, steps=r.steps, n_grad=r.n_grad, n_hvp=r.n_hvp))
                if log:
                    log(f"  start sign {sign:+d} seed {seed}: {name} E = {r.energy:.8f} J, index {idx}, "
                        f"{r.message} in {r.steps} steps")
                if r.converged and idx == 0 and (name not in best or r.energy < best[name][1] - 1e-9):
                    best[name] = (np.asarray(r.x), r.energy)
        return best, runs

    # -- inertia (paper p. 6: lumped mass at nodes, angular mass at edges) -----
    def mass_diagonal(self, twist_inertia="polar"):
        """Diagonal mass matrix of the unknowns: node mass rho W h times the node's length
        (one edge length for interior nodes), and edge angular mass rho I times the edge
        length with I = W h (W^2 + h^2)/12 (polar moment of the rectangle, "polar") or
        W h^3/12 (thin direction only, "thin"). The paper gives no values; both are options."""
        p = PAPER
        l = self.rod.edge_length
        m_node = p["rho"] * p["W"] * p["h"] * l
        I = p["W"] * p["h"] * (p["W"] ** 2 + p["h"] ** 2) / 12.0 if twist_inertia == "polar" else p["W"] * p["h"] ** 3 / 12.0
        m_edge = p["rho"] * I * l
        full = np.full(self.rod.n_dof, m_node)
        full[3::4] = m_edge              # theta entries (every fourth, q = [x0, th0, x1, th1, ...])
        return full[self.free]
