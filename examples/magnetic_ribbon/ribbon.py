"""The creased magnetic ribbon of Wang et al., Device 4, 100986 (2026): mesh, loading, energy.

Everything follows the authors' published code (Zenodo 10.5281/zenodo.16934736): the
Abaqus mesh of creased_ribbon_3D_01mm_m03_t18c09_1207.inp, the MATLAB generator of the
lattice and the LAMMPS input in.lat_magnetic_creased_ribbon. SETUP.md lists each value
with its source and the differences from the paper's text.

Units are the code's: length 0.1 mm, time 0.1 ms, force 1 uN, energy 1e-10 J (= 1e-4 uJ),
stress 100 Pa, density 100 kg/m^3.

The ribbon (x along its length, z up, y across) is built of seven parts between two
bonded pads: crease, left segment, crease, centre segment, crease, right segment, crease.
Segments are 0.18 mm thick (6 element layers), creases 0.09 mm (the bottom 3 layers),
the width is 0.82 mm. The x-planes are those of the authors' mesh (element length about
0.03 mm). The pads are held fixed and moved inward by the 30 % compression of the box;
only their planes next to the ribbon matter, so only these are kept.

``n_y`` elements span the width (the authors' mesh has 27). In the magnetic stage of the
authors' input the y-coordinates are frozen (``fix setforce NULL 0.0 NULL``) while x and z stay
free at every node. The field stage here assumes in addition that x and z are the same across
the width (mode "xzsym" with ``n_y`` = 1). For such width-uniform deformations a mesh with
fewer elements across the width gives exactly the same energy per width, provided the wall
strength per node is scaled by the number of nodes across the width (28 in the authors' mesh;
verification/magnetic_lattice/check_C_reduction.py). Whether the authors' x and z stay uniform
across the width is an assumption, tested at the zero-field minima only (check G: with x and z
free at every node of the 27-element ribbon, C and L relax by 40 and 36 code units, 0.8 % of
the ribbon's elastic energy, and stay minima with the same lowest modes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import reconfig.jax as rj  # noqa: F401  (64-bit JAX)
import jax
import jax.numpy as jnp

from reconfig.models import magnetic_lattice as ml

# ---- material and loading of the authors' code ---------------------------------------
G = 0.72e6 / 1e2              # shear modulus, 0.72 MPa
LAM = 10 * G                  # coefficient of (ln J)^2 / 2 (the paper calls it K = 10 G)
RHO = 2e3 / 1e2               # 2.0 g/cm^3
GRAV = 9.8e-4                 # 9.8 m/s^2
WALL = dict(z=-1.0, eps=0.25, sigma=0.10, rc=1.0)   # fix wall/lj93 zlo -1.0 0.25 0.10 1.0
COMPRESSION = 0.7             # fix deform x erate -0.0006 for 500 time units: L = 0.7 L0
INDENT = dict(K=200.0, R=10.0, z0=-11.0, z1=14.0)   # fix indent 200.0 cylinder y 0.0 v_zind 10.0, ramp(-11,14)
DT = 0.0005                   # time step, 50 ns
DAMP = 1.0                    # fix langevin damping time, 0.1 ms
B_CODE = 0.01                 # field strength of the published runs (variable bmax)
B_PAPER = 0.02                # field strength stated in the paper's methods
N_ACROSS_PUBLISHED = 28       # nodes across the ribbon width in the authors' mesh

# ---- geometry of the authors' mesh (mesh coordinates, before centring) ---------------
# (x start, x end, number of elements, element layers through the thickness)
PARTS = [(9.2, 12.6, 11, 3), (12.6, 31.3, 62, 6), (31.3, 36.4, 17, 3), (36.4, 57.1, 69, 6),
         (57.1, 62.2, 17, 3), (62.2, 80.9, 62, 6), (80.9, 84.3, 11, 3)]
PART_NAMES = ["crease 1", "left segment", "crease 2", "centre segment", "crease 3",
              "right segment", "crease 4"]
HALF_WIDTH = 4.1
DZ = 0.3
X_CENTRE, Z_CENTRE = 46.75, 0.9          # the authors centre x and z before writing the data file
PATTERNS = ["flat", "left", "center", "right"]


def magnetisation_angle(xc: float, pattern: str) -> float:
    """Remanent-flux angle (rad, from +x towards +z, reference state) of an element whose
    centre is at mesh x-coordinate ``xc``: the table of the authors' MATLAB file. The
    magnetising field points to -x; each segment's angle is pi minus its inclination in the
    shape it was magnetised in. The element columns centred exactly on 33.85 and 59.65 fall
    in the centre part in the authors' (single-precision) mesh; this is kept."""
    t = np.pi
    eps = 1e-4
    left = 12.6 < xc < 33.85 - eps
    centre = 33.85 - eps < xc < 59.65 + eps
    right = 59.65 + eps < xc < 80.9
    if pattern == "left":
        if left:
            t = 110 / 180 * np.pi
        elif centre:
            t = -120 / 180 * np.pi
    elif pattern == "center":
        if left:
            t = 120 / 180 * np.pi
        elif right:
            t = -120 / 180 * np.pi
    elif pattern == "right":
        if centre:
            t = 120 / 180 * np.pi
        elif right:
            t = -110 / 180 * np.pi
    elif pattern != "flat":
        raise ValueError(pattern)
    return t


def creased_ribbon_mesh(n_y: int = 1):
    """Nodes (mesh coordinates) and C3D8 hexahedra of the ribbon between the two pad planes.

    Returns ``X`` (N, 3), ``hexes`` (M, 8), ``fixed`` (boolean, nodes of the two pad
    planes), ``part`` (M,) the part index of each element.
    """
    xs = [np.array([PARTS[0][0]])]
    nk_int = []
    for (a, b, n, nk) in PARTS:
        xs.append(np.linspace(a, b, n + 1)[1:])
        nk_int += [nk] * n
    xp = np.concatenate(xs)                      # x-planes, 250 of them
    nk_int = np.array(nk_int)
    nk_plane = np.zeros(len(xp), int)
    nk_plane[:-1] = nk_int
    nk_plane[1:] = np.maximum(nk_plane[1:], nk_int)
    ys = np.linspace(-HALF_WIDTH, HALF_WIDTH, n_y + 1)
    index = -np.ones((len(xp), n_y + 1, 7), int)
    X = []
    for i, x in enumerate(xp):
        for j, y in enumerate(ys):
            for k in range(nk_plane[i] + 1):
                index[i, j, k] = len(X)
                X.append((x, y, k * DZ))
    X = np.array(X)
    hexes, part = [], []
    part_of = np.repeat(np.arange(len(PARTS)), [p[2] for p in PARTS])
    for i in range(len(xp) - 1):
        for j in range(n_y):
            for k in range(nk_int[i]):
                c = [index[i, j, k], index[i + 1, j, k], index[i + 1, j + 1, k], index[i, j + 1, k],
                     index[i, j, k + 1], index[i + 1, j, k + 1], index[i + 1, j + 1, k + 1], index[i, j + 1, k + 1]]
                hexes.append(c)
                part.append(part_of[i])
    hexes = np.array(hexes)
    fixed = np.isclose(X[:, 0], xp[0]) | np.isclose(X[:, 0], xp[-1])
    return X, hexes, fixed, np.array(part)


@dataclass
class Ribbon:
    """The ribbon with its boundary conditions, ready for the methods of ``reconfig.jax``.

    ``mode`` sets the unknowns ``u``:

    - ``"xz"``: x and z of every free node; y stays at ``y_frozen`` (default: the reference).
      This is the magnetic stage of the authors' input (y frozen).
    - ``"xyz"``: x, y and z of every free node.
    - ``"sym"`` (``n_y`` = 1 only): the two nodes at y = +-w/2 of each (x, z) line move together
      in x and z and symmetrically in y (unknowns x, y of the +y node, z). The Poisson
      contraction across the width is free, twist and sideways motion are not. Used for the
      buckling stage, where the authors' y is free but their ribbon stays planar.
    - ``"xzsym"`` (``n_y`` = 1 only): the two nodes of each (x, z) line share x and z; y frozen.
      The field stage. Motions that differ across the width are excluded: for them the elements,
      27 times wider than long, are not a valid discretisation (at the centre state they give
      eight spurious negative modes, all antisymmetric across the width, at the creases); the
      reduced model equals the authors' full-width model for width-uniform motions (check C).

    ``energy(u, h, c)`` is the total energy: lattice + magnetic (field vector ``h``,
    dimensionless, |h| = B~r B^a / (mu0 G); coefficients ``c`` of one magnetisation pattern,
    ``self.coeff[pattern]``) + adhesion wall + gravity. ``energy_prep(u, s, z_ind)`` is the
    buckling stage: box compression ratio s, indenter height z_ind, no field.
    """
    n_y: int = 1
    mode: str = "xzsym"
    y_frozen: np.ndarray | None = None
    gravity: bool = True
    wall: bool = True
    X: np.ndarray = field(init=False)

    def __post_init__(self):
        Xm, hexes, fixed, part = creased_ribbon_mesh(self.n_y)
        self.hexes_np, self.part = hexes, part
        self.lat = ml.build_lattice(Xm, hexes, G, LAM, RHO)
        self.X = Xm - np.array([X_CENTRE, 0.0, Z_CENTRE])          # reference, centred
        self.n_nodes = len(Xm)
        self.fixed = fixed
        self.free_nodes = np.where(~fixed)[0]
        base = self.X.copy()
        base[fixed, 0] *= COMPRESSION                               # pads moved in by the compression
        if self.y_frozen is not None:
            base[:, 1] = self.y_frozen
        self.base = base
        self.wall_weight = N_ACROSS_PUBLISHED / (self.n_y + 1)
        xc = Xm[hexes].mean(axis=1)[:, 0]
        self.coeff = {}
        for p in PATTERNS:
            th = np.array([magnetisation_angle(x, p) for x in xc])
            rhat = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], axis=1)
            self.coeff[p] = jnp.asarray(self.lat.magnetic_coefficients(rhat))
        mass_np = np.asarray(self.lat.mass)
        # map from unknowns to node coordinates: entries (node, component, unknown, sign)
        if self.mode in ("xz", "xyz"):
            comps = [0, 2] if self.mode == "xz" else [0, 1, 2]
            reps = self.free_nodes
            rep_of = -np.ones(self.n_nodes, int)
            rep_of[reps] = np.arange(len(reps))
            nodes = np.repeat(reps, len(comps))
            cmp = np.tile(comps, len(reps))
            uid = np.arange(len(nodes))
            sgn = np.ones(len(nodes))
            self.dof = len(comps)
            mass_rep = mass_np[reps]
        elif self.mode in ("sym", "xzsym"):
            if self.n_y != 1:
                raise ValueError(f"mode '{self.mode}' needs n_y = 1")
            hi = self.free_nodes[self.X[self.free_nodes, 1] > 0]
            key = {(round(a, 6), round(c, 6)): i for i, (a, c) in
                   zip(self.free_nodes, self.X[self.free_nodes][:, [0, 2]])
                   if self.X[i, 1] < 0}
            lo = np.array([key[(round(self.X[i, 0], 6), round(self.X[i, 2], 6))] for i in hi])
            reps = hi
            rep_of = -np.ones(self.n_nodes, int)
            rep_of[hi] = np.arange(len(hi))
            rep_of[lo] = np.arange(len(hi))
            k = np.arange(len(hi))
            if self.mode == "sym":
                nodes = np.concatenate([hi, hi, hi, lo, lo, lo])
                cmp = np.concatenate([np.zeros_like(k), np.ones_like(k), 2 * np.ones_like(k)] * 2)
                uid = np.concatenate([3 * k, 3 * k + 1, 3 * k + 2, 3 * k, 3 * k + 1, 3 * k + 2])
                sgn = np.concatenate([np.ones(3 * len(k)), np.ones(len(k)), -np.ones(len(k)), np.ones(len(k))])
                self.dof = 3
            else:                                   # x and z shared across the width, y frozen
                nodes = np.concatenate([hi, hi, lo, lo])
                cmp = np.concatenate([np.zeros_like(k), 2 * np.ones_like(k)] * 2)
                uid = np.concatenate([2 * k, 2 * k + 1, 2 * k, 2 * k + 1])
                sgn = np.ones(4 * len(k))
                self.dof = 2
            mass_rep = mass_np[hi] + mass_np[lo]
        else:
            raise ValueError(self.mode)
        self.reps, self.rep_of = reps, rep_of
        self.n_free = len(reps)
        self.n = self.dof * self.n_free
        self._map = (nodes, cmp, uid, sgn)
        jn, jc, ju, js = (jnp.asarray(a) for a in (nodes, cmp, uid, sgn))
        base_j = jnp.asarray(base)
        lat, mass, ww = self.lat, self.lat.mass, self.wall_weight
        wall_on, grav_on = self.wall, self.gravity

        def positions(u):
            return base_j.at[jn, jc].set(js * u[ju])

        def energy(u, h, c):
            x = positions(u)
            e = lat.elastic_energy(x) + ml.magnetic_energy(x, c, h)
            if wall_on:
                e = e + ml.wall_lj93_energy(x[:, 2], WALL["z"], WALL["eps"], WALL["sigma"], WALL["rc"], ww)
            if grav_on:
                e = e + ml.gravity_energy(x[:, 2], mass, GRAV)
            return e

        self.positions = jax.jit(positions)
        self.energy = energy
        self.energy_jit = jax.jit(energy)
        self.grad_jit = jax.jit(jax.grad(energy))

        # the buckling stage: compression ratio s of the box (1 -> 0.7) and the indenter height
        fixed_j = jnp.asarray(np.where(fixed)[0])
        Xfix_x = jnp.asarray(self.X[fixed, 0])
        ref_j = jnp.asarray(base).at[fixed_j, 0].set(Xfix_x)

        def energy_prep(u, s, z_ind):
            x = ref_j.at[fixed_j, 0].set(s * Xfix_x)
            x = x.at[jn, jc].set(js * u[ju])
            rr = jnp.sqrt(x[:, 0] ** 2 + (x[:, 2] - z_ind) ** 2)
            e_ind = INDENT["K"] / 3.0 * jnp.sum(jnp.where(rr < INDENT["R"], (INDENT["R"] - rr) ** 3, 0.0))
            e = lat.elastic_energy(x) + e_ind
            if wall_on:
                e = e + ml.wall_lj93_energy(x[:, 2], WALL["z"], WALL["eps"], WALL["sigma"], WALL["rc"], ww)
            if grav_on:
                e = e + ml.gravity_energy(x[:, 2], mass, GRAV)
            return e

        self.energy_prep = energy_prep
        # element node lists in terms of unknown groups (fixed nodes -> -1), for the Hessian plan
        self.hexes_free = rep_of[hexes]
        self._plan = None
        self.mass_u = np.repeat(mass_rep, self.dof)
        # which unknown is the x (for the box remap) and the z of each group
        self.x_mask = np.tile(np.arange(self.dof) == 0, self.n_free)

    # -- helpers -------------------------------------------------------------------
    def u_of(self, X):
        """Unknowns of full positions ``X`` (N, 3) (read from the first node of each group)."""
        nodes, cmp, uid, sgn = self._map
        u = np.zeros(self.n)
        first = np.unique(uid, return_index=True)[1]
        u[uid[first]] = sgn[first] * np.asarray(X)[nodes[first], cmp[first]]
        return jnp.asarray(u)

    def full(self, u):
        return np.asarray(self.positions(jnp.asarray(u)))

    def plan(self):
        if self._plan is None:
            self._plan = rj.plan_sparse_hessian([self.hexes_free], self.n_free, dof=self.dof)
        return self._plan

    def field(self, b, phi_deg):
        return jnp.asarray(ml.field_vector(float(b), np.deg2rad(float(phi_deg))))

    def compressed_flat(self):
        """The reference with every x scaled by the compression (the box remap)."""
        X = self.base.copy()
        X[:, 0] = self.X[:, 0] * COMPRESSION
        return X

    # -- shape descriptors -----------------------------------------------------------
    def midline(self, X):
        """Mid-surface line of the ribbon (y-average, mid-thickness): (x, z) per x-plane."""
        Xr = self.X
        planes = np.unique(np.round(Xr[:, 0], 6))
        out = []
        for xp in planes:
            sel = np.isclose(Xr[:, 0], xp)
            zr = Xr[sel, 2]
            # mid-thickness of the part: nodes at the middle z-level of the plane's layers
            ztop = zr.max()
            zmid = (ztop + zr.min()) / 2
            near = sel & np.isclose(Xr[:, 2], zr[np.argmin(np.abs(zr - zmid))])
            out.append(X[near].mean(axis=0)[[0, 2]])
        return np.array(out)

    def describe(self, X):
        """Peak position, heights and inclinations of the three segments; and the state name.

        Heights are of the segment's mid-line centre above the wall (mm); inclinations (deg)
        of the chord between the segment's end planes. A segment counts as lying on the
        substrate if its whole bottom surface is within 0.03 mm of the wall plane. The state
        (C, L, R) is named by the signs of the turning angles at the two inner creases.
        """
        Xr = self.X
        res = {}
        planes = np.unique(np.round(Xr[:, 0], 6))
        mid = self.midline(X)
        zbot_wall = WALL["z"]
        segs = {"left": (12.6, 31.3), "centre": (36.4, 57.1), "right": (62.2, 80.9)}
        for name, (a, b) in segs.items():
            a_c, b_c = a - X_CENTRE, b - X_CENTRE
            ia = int(np.argmin(np.abs(planes - a_c)))
            ib = int(np.argmin(np.abs(planes - b_c)))
            pa, pb = mid[ia], mid[ib]
            ang = np.degrees(np.arctan2(pb[1] - pa[1], pb[0] - pa[0]))
            inseg = (Xr[:, 0] > a_c - 1e-6) & (Xr[:, 0] < b_c + 1e-6)
            bottom = inseg & np.isclose(Xr[:, 2], -Z_CENTRE)
            on = bool(np.max(X[bottom, 2]) - zbot_wall < 0.3)
            res[name] = dict(height_mm=float(0.1 * (mid[(ia + ib) // 2, 1] - zbot_wall)),
                             incline_deg=float(ang), on_substrate=on)
        top = int(np.argmax(mid[:, 1]))
        res["peak_x_mm"] = float(0.1 * mid[top, 0])
        res["peak_height_mm"] = float(0.1 * (mid[top, 1] - zbot_wall))
        # the state by the way the two inner creases bend: turning angle of the mid-line from one
        # segment to the next (negative = convex up). C: both convex up; L: crease 3 bends the
        # other way (the right segment turns up towards the substrate); R: crease 2 does.
        t2 = res["centre"]["incline_deg"] - res["left"]["incline_deg"]
        t3 = res["right"]["incline_deg"] - res["centre"]["incline_deg"]
        res["turning_crease2_deg"], res["turning_crease3_deg"] = float(t2), float(t3)
        if t2 < 0 and t3 < 0:
            name = "C"
        elif t2 < 0 < t3:
            name = "L"
        elif t3 < 0 < t2:
            name = "R"
        else:
            name = "?"
        res["state"] = name
        return res
