"""Elastic model of one closed origami unit: stiff facets joined by hinges that bend and stretch.

The paper describes its structures as "stiff triangular building blocks"
connected "to stretchable hinges" (Melancon et al. 2021, p. 546) but gives no
mechanical model and no stiffness. This model is the simplest one with those
ingredients (an assumption, see SETUP.md, point 5):

- every facet has its own three nodes; its edges are springs of stiffness k_f
  per unit length (energy k_f/2 * L0 * strain^2), so a facet is stiff but not rigid;
- along every hinge (an edge shared by two facets) the two facets' copies of the
  edge are tied by a distributed zero-length spring of stiffness k_s per unit
  length and per unit area of gap: (k_s/2) * integral of |gap|^2 along the
  hinge, with the gap linear between the two ends;
- every hinge has a rotational spring of stiffness k_b per unit length:
  (k_b/2) * L0 * (fold angle - rest angle)^2. The rest angles are those of the
  flat state (the hinges are assembled flat, SI p. 20), or a blend towards the
  deployed angles (``rest`` > 0).

The volume is that of the closed surface through the mean position of each
vertex's copies (the silicone coating seals the hinges, SI p. 19). Pressure
enters as -p V.

Units: ||AB(1)|| = 1 and k_s = 1. k_s is an energy per unit hinge length and per unit gap area (N/m^2), so
energies are in k_s ||AB||^3, pressures in k_s, volumes in ||AB||^3. The two ratios that matter are
kappa = k_b / (k_s ||AB||^2) and rho = k_f / (k_s ||AB||^2).

The six rigid motions are removed by holding facet 0: its node 0 fully, node 1
in y and z, node 2 in z (a statically determinate support of one facet, which
leaves every deformation free).

Written in JAX for exact gradients and Hessians; it runs on the CPU.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from functools import cached_property  # noqa: E402

import numpy as np  # noqa: E402

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import geometry as G  # noqa: E402

CPU = jax.devices("cpu")[0]


# --- topology and the two compatible states ---------------------------------------------------------

def _star(d: G.Design):
    """Designs I and II: centre vertices A (top, bottom) and a boundary loop of 4n vertices."""
    a1, a2 = d.a1, d.a2
    b1 = np.sin(d.b1) / np.sin(d.a1 + d.b1)                    # ||AC(1)||
    b2 = d.AB2 * np.sin(d.b2) / np.sin(d.a2 + d.b2)            # ||AC(2)||
    if d.kind == "I":    # loop per sector: C1, B, C2, B'  (shared edge AB)
        rays = [(0.0, b1), (a1, 1.0), (a1 + a2, b2), (a1 + 2 * a2, 1.0)]
    else:                # Designs II: B1, C1 (= B2), C2, C1'
        rays = [(0.0, 1.0), (a1, b1), (a1 + a2, b2), (a1 + 2 * a2, b1)]
    loop = []
    for s in range(d.n):
        phi = s * 2.0 * (a1 + a2)
        loop += [(phi + t, r) for t, r in rays]
    nb = len(loop)
    At, Ab = nb, nb + 1
    facets, ftype = [], []
    types = [1, 2, 2, 1]
    for i in range(nb):
        j = (i + 1) % nb
        facets.append((At, i, j))
        facets.append((Ab, j, i))
        ftype += [types[i % 4]] * 2

    def coords(w):
        X = np.zeros((nb + 2, 3))
        for i, (t, r) in enumerate(loop):
            rr = np.sqrt(r * r - w * w)
            X[i] = (rr * np.cos(t), rr * np.sin(t), 0.0)
        X[At] = (0.0, 0.0, w)
        X[Ab] = (0.0, 0.0, -w)
        return X

    return coords, np.array(facets), np.array(ftype)


def _wedge(d: G.Design):
    """Designs III: triangle 1 = (A, B1, C1), triangle 2 = (A, C1, C2) on top of it, mirrored twice."""
    a = d.a1
    b1 = np.sin(d.b1) / np.sin(d.a1 + d.b1)                    # ||AC(1)|| = ||AB(2)||
    b2 = d.AB2 * np.sin(d.b2) / np.sin(d.a2 + d.b2)            # ||AC(2)||
    At, Ab, B1, C1, C1m, C2 = range(6)
    facets = [(At, B1, C1), (At, C1, C2), (At, C1m, B1), (At, C2, C1m),
              (Ab, C1, B1), (Ab, C2, C1), (Ab, B1, C1m), (Ab, C1m, C2)]
    ftype = [1, 2, 1, 2, 1, 2, 1, 2]

    def coords(w):
        X = np.zeros((6, 3))
        X[At], X[Ab] = (0, 0, w), (0, 0, -w)
        X[B1] = (np.sqrt(1 - w * w), 0, 0)
        r1 = np.sqrt(b1 * b1 - w * w)
        X[C1] = (r1 * np.cos(a), r1 * np.sin(a), 0)
        X[C1m] = (r1 * np.cos(a), -r1 * np.sin(a), 0)
        X[C2] = (np.sqrt(b2 * b2 - w * w), 0, 0)
        return X

    return coords, np.array(facets), np.array(ftype)


def _signed_volume(X, facets):
    a, b, c = X[facets[:, 0]], X[facets[:, 1]], X[facets[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def _frame_of_facet0(X, facets):
    """Rigid transform taking facet 0 to node 0 at the origin, node 1 on +x, node 2 in the x-y plane."""
    return _frame_of_facet0_nodes(X[facets[0]])


def _frame_of_facet0_nodes(P0):
    """The same transform from the three node positions of facet 0."""
    a, b, c = P0[0], P0[1], P0[2]
    e1 = (b - a) / np.linalg.norm(b - a)
    e3 = np.cross(e1, c - a)
    e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    R = np.stack([e1, e2, e3])
    return lambda P: (P - a) @ R.T


class Surface:
    """Facets with their own nodes, joined along shared edges by stretching and rotational springs.

    ``X_flat``: vertex coordinates of the stress-free (flat) state; ``facets``: (nf, 3) vertex ids, oriented
    outwards for a closed surface. An edge shared by two facets is a hinge; an edge of one facet is free.
    ``coords(w)``, if given, returns vertex coordinates of a reference family of configurations.
    """

    def __init__(self, X_flat, facets, kappa=1e-5, rho=1e3, rest=0.0, X_dep=None, coords=None):
        self.kappa, self.rho, self.rest = kappa, rho, rest
        self.facets = np.asarray(facets, dtype=int)
        self.X_flat = np.asarray(X_flat, float)
        self.X_dep = self.X_flat if X_dep is None else np.asarray(X_dep, float)
        self._coords = coords
        self.nv, self.nf = self.X_flat.shape[0], len(self.facets)
        self._build_hinges()

    # topology
    def _build_hinges(self):
        edges = {}
        for f, tri in enumerate(self.facets):
            for i in range(3):
                p, q = int(tri[i]), int(tri[(i + 1) % 3])
                edges.setdefault(frozenset((p, q)), []).append((f, i, (i + 1) % 3, p, q))
        H = []
        for key, lst in edges.items():
            if len(lst) == 1:
                continue                                   # a free edge
            if len(lst) != 2:
                raise ValueError(f"edge {tuple(key)} belongs to {len(lst)} facets")
            (f, fp, fq, p, q), (g, gi, gj, p2, q2) = lst
            if not (p2 == q and q2 == p):
                raise ValueError("facets are not consistently oriented")
            H.append((f, fp, fq, g, gj, gi, p, q))   # g's copy of p is at gj, of q at gi
        self.hinges = np.array(H, dtype=int).reshape(-1, 8)
        self.nh = len(H)
        X = self.X_flat
        self.L0h = np.linalg.norm(X[self.hinges[:, 6]] - X[self.hinges[:, 7]], axis=1)
        tri = self.facets
        self.L0f = np.stack([np.linalg.norm(X[tri[:, (i + 1) % 3]] - X[tri[:, i]], axis=1) for i in range(3)], axis=1)
        self.n_dof_full = self.nf * 9
        # free unknowns: all facet-node coordinates except the six held on facet 0
        fixed = [0, 1, 2, 4, 5, 8]                 # node0 xyz, node1 yz, node2 z of facet 0
        self.free = np.setdiff1d(np.arange(self.n_dof_full), fixed)
        self.n = self.free.size
        # which vertex each facet-node copy belongs to
        self.copy_vertex = self.facets.reshape(-1)
        counts = np.bincount(self.copy_vertex, minlength=self.nv)
        self._inv_counts = 1.0 / np.maximum(counts, 1)

    # coordinates
    def facet_nodes(self, X):
        """Vertex coordinates (nv, 3) -> facet-node coordinates (nf, 3, 3), in the frame of facet 0."""
        T = _frame_of_facet0(X, self.facets)
        return T(X)[self.facets]

    def pack(self, Y):
        return np.asarray(Y, float).reshape(-1)[self.free]

    def unpack_np(self, x):
        Y = np.zeros(self.n_dof_full)
        Y[self.free] = x
        return Y.reshape(self.nf, 3, 3)

    def state(self, w):
        """Unknowns of the configuration with vertex A at height w and every outer vertex moved inwards as in
        the compatible states (radius sqrt(r^2 - w^2)): compatible at w = 0 and w_c, facets distorted in
        between. A starting guess only; see rigid_facet_path for undeformed facets."""
        return self.pack(self.facet_nodes(self._coords(w)))

    @cached_property
    def x_flat(self):
        return self.pack(self.facet_nodes(self.X_flat))

    @cached_property
    def x_dep(self):
        return self.pack(self.facet_nodes(self.X_dep))

    # rest angles
    def _fold_cs(self, Y):
        """cos and sin of the fold angle of every hinge (NumPy, for the rest state)."""
        Y = np.asarray(Y)
        nrm = np.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        f, fp, fq, g, gp, gq = (self.hinges[:, k] for k in range(6))
        e = (Y[f, fq] - Y[f, fp]) + (Y[g, gq] - Y[g, gp])
        e /= np.linalg.norm(e, axis=1)[:, None]
        c = np.einsum("ij,ij->i", nrm[f], nrm[g])
        s = np.einsum("ij,ij->i", np.cross(nrm[f], nrm[g]), e)
        return c, s

    @cached_property
    def fold_flat(self):
        c, s = self._fold_cs(self.unpack_np(self.x_flat))
        return np.arctan2(np.round(s, 12), np.round(c, 12))

    @cached_property
    def fold_change_to_dep(self):
        """Fold angle at the expanded state minus that at the flat state (wrapped, continuous)."""
        c0, s0 = np.cos(self.fold_flat), np.sin(self.fold_flat)
        c, s = self._fold_cs(self.unpack_np(self.x_dep))
        return np.arctan2(s * c0 - c * s0, c * c0 + s * s0)

    def fold_deviation(self, x, prm):
        """Fold angle minus rest angle of every hinge (radians)."""
        return np.asarray(self._fns["dphi"](self._x(x), prm))

    # parameters passed to the compiled functions
    def params(self, p: float = 0.0, kappa: float | None = None, rho: float | None = None,
               rest: float | None = None):
        kappa = self.kappa if kappa is None else kappa
        rho = self.rho if rho is None else rho
        rest = self.rest if rest is None else rest
        phi0 = self.fold_flat + rest * self.fold_change_to_dep
        return jnp.asarray(np.concatenate([[kappa, rho, p], np.cos(phi0), np.sin(phi0)]), dtype=jnp.float64)

    # compiled functions
    @cached_property
    def _fns(self):
        free = jnp.asarray(self.free)
        nfull = self.n_dof_full
        nf, nh, nv = self.nf, self.nh, self.nv
        L0f = jnp.asarray(self.L0f)
        L0h = jnp.asarray(self.L0h)
        f, fp, fq, g, gp, gq = (jnp.asarray(self.hinges[:, k]) for k in range(6))
        cv = jnp.asarray(self.copy_vertex)
        inv_counts = jnp.asarray(self._inv_counts)
        tri = jnp.asarray(self.facets)

        def unpack(x):
            return jnp.zeros(nfull, dtype=x.dtype).at[free].set(x).reshape(nf, 3, 3)

        def parts(x, prm):
            return parts_nodes(unpack(x), prm)

        def parts_nodes(Y, prm):
            kappa, rho = prm[0], prm[1]
            c0, s0 = prm[3:3 + nh], prm[3 + nh:3 + 2 * nh]
            # facets: edge springs
            lf = jnp.stack([jnp.linalg.norm(Y[:, (i + 1) % 3] - Y[:, i], axis=1) for i in range(3)], axis=1)
            E_facet = 0.5 * rho * jnp.sum(L0f * ((lf - L0f) / L0f) ** 2)
            # hinges: gap springs, (1/2) int |gap|^2 ds with the gap linear along the hinge
            dp = Y[f, fp] - Y[g, gp]
            dq = Y[f, fq] - Y[g, gq]
            E_stretch = 0.5 * jnp.sum(L0h / 3.0 * (jnp.sum(dp * dp, 1) + jnp.sum(dp * dq, 1) + jnp.sum(dq * dq, 1)))
            # hinges: rotational springs
            nrm = jnp.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0])
            nrm = nrm / jnp.linalg.norm(nrm, axis=1)[:, None]
            e = (Y[f, fq] - Y[f, fp]) + (Y[g, gq] - Y[g, gp])
            e = e / jnp.linalg.norm(e, axis=1)[:, None]
            c = jnp.sum(nrm[f] * nrm[g], 1)
            s = jnp.sum(jnp.cross(nrm[f], nrm[g]) * e, 1)
            dphi = jnp.arctan2(s * c0 - c * s0, c * c0 + s * s0)
            E_bend = 0.5 * kappa * jnp.sum(L0h * dphi ** 2)
            return E_facet, E_stretch, E_bend, dphi

        def volume(x):
            return volume_nodes(unpack(x))

        def volume_nodes(Y):
            Y = Y.reshape(-1, 3)
            Xv = jax.ops.segment_sum(Y, cv, num_segments=nv) * inv_counts[:, None]
            a, b, c = Xv[tri[:, 0]], Xv[tri[:, 1]], Xv[tri[:, 2]]
            return jnp.sum(jnp.sum(a * jnp.cross(b, c), 1)) / 6.0

        def elastic(x, prm):
            Ef, Es, Eb, _ = parts(x, prm)
            return Ef + Es + Eb

        def total(x, prm):
            return elastic(x, prm) - prm[2] * volume(x)

        def terms(x, prm):
            Ef, Es, Eb, dphi = parts(x, prm)
            return jnp.stack([Ef, Es, Eb, volume(x)])

        jit = jax.jit                      # inputs are placed on the CPU by _x()
        return dict(
            E=jit(total), g=jit(jax.grad(total)), H=jit(jax.hessian(total)),
            Eel=jit(elastic), V=jit(volume), dV=jit(jax.grad(volume)), HV=jit(jax.hessian(volume)),
            terms=jit(terms), dphi=jit(lambda x, prm: parts(x, prm)[3]),
            E_nodes=jit(lambda Y, prm: sum(parts_nodes(Y, prm)[:3]) - prm[2] * volume_nodes(Y)),
            V_nodes=jit(volume_nodes),
            total=total, volume=volume, elastic=elastic,
        )

    def _x(self, x):
        return jax.device_put(np.asarray(x, dtype=np.float64), CPU)

    def E(self, x, prm):
        return float(self._fns["E"](self._x(x), prm))

    def grad(self, x, prm):
        return np.asarray(self._fns["g"](self._x(x), prm))

    def hess(self, x, prm):
        return np.asarray(self._fns["H"](self._x(x), prm))

    def volume(self, x):
        return float(self._fns["V"](self._x(x)))

    def dvolume(self, x):
        return np.asarray(self._fns["dV"](self._x(x)))

    def hvolume(self, x):
        return np.asarray(self._fns["HV"](self._x(x)))

    def terms(self, x, prm):
        """(facet stretching, hinge stretching, hinge bending, volume)."""
        return np.asarray(self._fns["terms"](self._x(x), prm))

    def energy_of_nodes(self, Y, prm):
        """Energy of unpinned facet-node coordinates (nf, 3, 3), for the rigid-motion check."""
        return float(self._fns["E_nodes"](jax.device_put(np.asarray(Y, np.float64), CPU), prm))

    def volume_of_nodes(self, Y):
        return float(self._fns["V_nodes"](jax.device_put(np.asarray(Y, np.float64), CPU)))

    def jax_energy(self, prm):
        """Energy as a JAX function of the unknowns, for the methods in reconfig.jax."""
        total = self._fns["total"]
        return lambda x: total(x, prm)

    def landscape(self, prm):
        from reconfig import Landscape
        return Landscape(lambda x: self.E(x, prm), lambda x: self.grad(x, prm), lambda x: self.hess(x, prm))

    def vertices(self, x):
        """Mean vertex positions (nv, 3) of a configuration, for drawing."""
        Y = self.unpack_np(x).reshape(-1, 3)
        Xv = np.zeros((self.nv, 3))
        np.add.at(Xv, self.copy_vertex, Y)
        return Xv * self._inv_counts[:, None]


class Unit(Surface):
    """One closed unit of a design, with its flat and expanded compatible states."""

    def __init__(self, design: G.Design, kappa: float = 1e-5, rho: float = 1e3, rest: float = 0.0):
        self.design = design
        builder = _wedge if design.kind == "III" else _star
        coords, facets, ftype = builder(design)
        X_dep = coords(design.w_c)
        if _signed_volume(X_dep, facets) < 0:      # orient every facet outwards
            facets = facets[:, ::-1].copy()
        self.ftype = ftype
        super().__init__(coords(0.0), facets, kappa, rho, rest, X_dep=X_dep, coords=coords)
        if self.nh != 3 * self.nf // 2:
            raise ValueError("the unit is not a closed surface")

    def rigid_facet_path(self, x0, x1, n):
        """n configurations from x0 to x1 in which every facet moves as a rigid body: its rotation is
        interpolated along the shortest arc (slerp) and its centroid along a straight line, between its
        placements in x0 and x1. The facets stay undeformed; the hinges open in between."""
        from scipy.spatial.transform import Rotation, Slerp
        Y0, Y1 = self.unpack_np(x0), self.unpack_np(x1)
        c0, c1 = Y0.mean(axis=1), Y1.mean(axis=1)
        out = np.zeros((n, self.nf, 3, 3))
        ss = np.linspace(0.0, 1.0, n)
        for f in range(self.nf):
            P, Q = Y0[f] - c0[f], Y1[f] - c1[f]
            U, _, Vt = np.linalg.svd(Q.T @ P)                    # Kabsch: Q = R P
            D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
            R = Rotation.from_matrix(U @ D @ Vt)
            sl = Slerp([0.0, 1.0], Rotation.concatenate([Rotation.identity(), R]))
            for i, t in enumerate(ss):
                out[i, f] = sl([t]).as_matrix()[0] @ P.T
                out[i, f] = out[i, f].T + (1 - t) * c0[f] + t * c1[f]
        res = []
        for i in range(n):
            T = _frame_of_facet0_nodes(out[i, 0])
            res.append(self.pack(T(out[i])))
        return np.array(res)


def make_unit(design: G.Design, **kw) -> Unit:
    return Unit(design, **kw)
