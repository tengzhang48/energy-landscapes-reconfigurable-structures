"""One tilted beam of a bistable unit, as corotational Euler-Bernoulli beam elements (JAX).

The model of Raney et al. (2016), Supporting Information p. 2 and Fig. S3A: one of the two tilted beams of a unit,
clamped at both ends at its initial angle. End A (on the support) is first moved towards end B by the
precompression v0; end B (on the mass) is kept at its height and then moved across, perpendicular to d, under
displacement control. The force on B, doubled for the two beams of a unit, gives the force-displacement curve of a
unit and its integral the on-site potential V.

Each element is a corotational Euler-Bernoulli beam, the element type of the paper (its ref. 36: Le, Battini and
Hjiaj, Comput. Mech. 48, 153, 2011): the rigid rotation of its chord is removed and the remaining end rotations and
stretch carry a local energy. Stretching: incompressible neo-Hookean in one dimension with initial modulus E (SI p. 2), energy per
reference volume (mu/2)(lambda^2 + 2/lambda - 3), mu = E/3; or linear, E/2 (lambda - 1)^2 (the main text, p. 9724,
calls the beam "linear elastic"). Bending: (EI / l0)(2 a^2 + 2 a b + 2 b^2) for end rotations a, b relative to the
chord.

Units: mm, N, MPa (N/mm^2); energies in N mm = mJ.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize as _sp_minimize

jax.config.update("jax_enable_x64", True)

L_BEAM = 7.0            # mm, p. 9723
SLENDERNESS = 18.0      # L/t, p. 9723
E_INITIAL = 1.8         # MPa, SI p. 2
D_UNDEFORMED = 19.0     # mm, SI p. 2


@dataclass
class TiltedBeam:
    """A straight beam from A = (0, 0) to B = (L sin(theta0), -L cos(theta0)), both ends clamped.

    depth : out-of-plane depth b in mm (not stated in the paper; forces scale with it).
    theta0_deg : tilt of the undeformed beam from the direction of d (drawn at 15.0 deg in Fig. S3A).
    axial : "neo-hookean" (SI p. 2) or "linear".
    strain : "plane-stress" (the default: a one-dimensional law with initial slope E, as the SI describes it) or
        "plane-strain" (a wide incompressible strip, no strain across the depth: stretching energy
        (mu/2)(lambda^2 + lambda^-2 - 2), initial slope 4 mu = 4E/3, and bending modulus 4E/3 = E/(1 - nu^2) with
        nu = 1/2).
    """
    L: float = L_BEAM
    t: float = L_BEAM / SLENDERNESS
    depth: float = 5.4
    E: float = E_INITIAL
    theta0_deg: float = 15.0
    n_el: int = 40
    axial: str = "neo-hookean"
    strain: str = "plane-stress"
    _fns: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        th = np.deg2rad(self.theta0_deg)
        self.e0 = np.array([np.sin(th), -np.cos(th)])            # direction A -> B
        s = np.linspace(0.0, self.L, self.n_el + 1)
        self.X = np.outer(s, self.e0)                              # reference nodes, A at the origin
        self.l0 = self.L / self.n_el
        self.A = self.depth * self.t
        self.I = self.depth * self.t ** 3 / 12.0
        self.n_free = 3 * (self.n_el - 1)                          # interior nodes: ux, uy, phi
        self._build()

    # -- energy ---------------------------------------------------------------------------------------
    def _element_energy(self, xa, xb, pa, pb):
        d = xb - xa
        l = jnp.sqrt(d[0] ** 2 + d[1] ** 2)
        e0 = jnp.asarray(self.e0)
        alpha = jnp.arctan2(e0[0] * d[1] - e0[1] * d[0], e0[0] * d[0] + e0[1] * d[1])   # chord rotation
        a, b = pa - alpha, pb - alpha
        lam = l / self.l0
        wide = self.strain == "plane-strain"
        Eb = 4.0 * self.E / 3.0 if wide else self.E           # modulus for bending (and linear stretching)
        if self.axial == "linear":
            w = 0.5 * Eb * (lam - 1.0) ** 2
        else:
            mu = self.E / 3.0
            w = 0.5 * mu * ((lam ** 2 + lam ** -2 - 2.0) if wide else (lam ** 2 + 2.0 / lam - 3.0))
        return self.A * self.l0 * w + (Eb * self.I / self.l0) * (2 * a * a + 2 * a * b + 2 * b * b)

    def _nodes(self, z, uB, v0):
        """Positions (n_el+1, 2) and rotations (n_el+1,) from the interior unknowns z and the end conditions."""
        inner = z.reshape(self.n_el - 1, 3)
        X = jnp.asarray(self.X)
        pos = jnp.concatenate([jnp.array([[0.0, -v0]]),
                               X[1:-1] + inner[:, :2],
                               jnp.array([[X[-1, 0] + uB, X[-1, 1]]])], axis=0)
        phi = jnp.concatenate([jnp.zeros(1), inner[:, 2], jnp.zeros(1)])
        return pos, phi

    def _energy(self, z, uB, v0):
        pos, phi = self._nodes(z, uB, v0)
        e = jax.vmap(self._element_energy)(pos[:-1], pos[1:], phi[:-1], phi[1:])
        return jnp.sum(e)

    def _build(self):
        f = self._energy
        self._fns["E"] = jax.jit(f)
        self._fns["g"] = jax.jit(jax.grad(f, argnums=0))
        self._fns["H"] = jax.jit(jax.hessian(f, argnums=0))
        self._fns["dE_duB"] = jax.jit(jax.grad(f, argnums=1))
        # the precompression step: z and uB free together
        fz = lambda zu, v0: f(zu[:-1], zu[-1], v0)
        self._fns["Ezu"] = jax.jit(fz)
        self._fns["gzu"] = jax.jit(jax.grad(fz))
        self._fns["Hzu"] = jax.jit(jax.hessian(fz))

    def energy(self, z, uB, v0):
        return float(self._fns["E"](jnp.asarray(z), uB, v0))

    def gradient(self, z, uB, v0):
        return np.asarray(self._fns["g"](jnp.asarray(z), uB, v0))

    def hessian(self, z, uB, v0):
        return np.asarray(self._fns["H"](jnp.asarray(z), uB, v0))

    def reaction(self, z, uB, v0):
        """Force on end B along x, dE/du_B at fixed interior unknowns (the reaction at an equilibrium)."""
        return float(self._fns["dE_duB"](jnp.asarray(z), uB, v0))

    def shape(self, z, uB, v0):
        pos, _ = self._nodes(jnp.asarray(z), uB, v0)
        return np.asarray(pos)

    # -- equilibrium ---------------------------------------------------------------------------------
    def relax(self, z0, uB, v0, gtol=1e-11, counter=None):
        """Nearest energy minimum at fixed u_B: trust-region Newton on the exact Hessian (SciPy trust-exact).

        The trust region follows negative curvature downhill, so a start next to an unstable equilibrium
        (for example after a bifurcation) ends at a minimum. Returns (z, lowest Hessian eigenvalue); raises if
        no stationary point is reached. ``counter`` (a dict with keys "grad", "hess") counts evaluations.
        """
        E, g, H = self._fns["E"], self._fns["g"], self._fns["H"]
        zj = lambda z: jnp.asarray(z)
        res = _sp_minimize(lambda z: float(E(zj(z), uB, v0)), np.asarray(z0, float),
                           jac=lambda z: np.asarray(g(zj(z), uB, v0)),
                           hess=lambda z: np.asarray(H(zj(z), uB, v0)),
                           method="trust-exact", options={"gtol": gtol, "maxiter": 2000})
        z = res.x
        if counter is not None:
            counter["grad"] += res.njev
            counter["hess"] += res.nhev
        for _ in range(8):                      # Newton polish at a minimum (positive definite Hessian)
            gz = np.asarray(g(zj(z), uB, v0))
            if np.max(np.abs(gz)) < gtol:
                break
            Hz = np.asarray(H(zj(z), uB, v0))
            if np.linalg.eigvalsh(Hz)[0] <= 0:
                break
            z = z - np.linalg.solve(Hz, gz)
            if counter is not None:
                counter["grad"] += 1
                counter["hess"] += 1
        gz = np.asarray(g(zj(z), uB, v0))
        if np.max(np.abs(gz)) > 1e-8:
            raise RuntimeError(f"beam equilibrium not reached at u_B = {uB:.4f} mm: max |grad| = {np.max(np.abs(gz)):.2e}")
        lam = float(np.linalg.eigvalsh(np.asarray(H(zj(z), uB, v0)))[0])
        return z, lam

    def precompressed(self, v0, uB_guess=None):
        """First equilibrium state after the precompression v0: end B free to slide along x.

        Returns (z, uB). Start: the straight chord from the moved end A to end B at the x that keeps the length L.
        """
        X = self.X
        yB = X[-1, 1]
        if uB_guess is None:
            xB = np.sqrt(max(self.L ** 2 - (abs(yB) - v0) ** 2, 0.0))
            uB_guess = xB - X[-1, 0]
        A = np.array([0.0, -v0])
        B = np.array([X[-1, 0] + uB_guess, yB])
        s = np.linspace(0, 1, self.n_el + 1)[1:-1, None]
        P = A + s * (B - A)
        z0 = np.concatenate([P - X[1:-1], np.zeros((self.n_el - 1, 1))], axis=1).ravel()
        zu = np.concatenate([z0, [uB_guess]])
        E, g, H = self._fns["Ezu"], self._fns["gzu"], self._fns["Hzu"]
        wj = lambda w: jnp.asarray(w)
        res = _sp_minimize(lambda w: float(E(wj(w), v0)), zu, jac=lambda w: np.asarray(g(wj(w), v0)),
                           hess=lambda w: np.asarray(H(wj(w), v0)), method="trust-exact",
                           options={"gtol": 1e-11, "maxiter": 5000})
        w = res.x
        if np.max(np.abs(np.asarray(g(wj(w), v0)))) > 1e-8:
            raise RuntimeError("precompressed equilibrium not reached")
        return w[:-1], float(w[-1])
