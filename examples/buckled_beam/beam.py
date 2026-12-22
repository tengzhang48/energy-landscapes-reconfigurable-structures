"""The clamped buckled beam of Wan et al. (2024) and the steps shared by run.py,
landscape.py and methods.py.

A :class:`Case` is one loading of one mesh: compression, end rotations, the
rotation pivot, and optional extra prescribed coordinates. It gives the energy
of the free coordinates, minimisation from random starts, Newton refinement,
the exact Hessian index, the paper's centre coordinate y_c, the symmetry maps
of the beam, transition-state searches (string method with a climb, BITSS, each
finished by Newton), downhill paths, and continuation in the loading.

Units: mm, MPa, energies in mJ for a beam 1 mm deep (the energy per unit depth).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import reconfig.jax as rj
import jax
import jax.numpy as jnp

from reconfig.models.plane_strain import ClampedBeam

L, T, MU, LAM = 100.0, 2.0, 1.0, 3.0
GTOL_LBFGS = 1e-8       # mJ/mm; L-BFGS's line search stalls near 6e-9 at E ~ 0.01 mJ
GTOL = 1e-11            # mJ/mm; Newton's end point (rounding floor about 1e-13)
DESCENT_SCALE = 1e4     # energy factor for recorded downhill paths (see Case.descend)
YC_X = 50.0 / 99.0      # reference x of the authors' node 56, whose y is the paper's y_c


class _SparseHessian(rj.SparseHessian):
    """SparseHessian whose lowest_mode never returns a shift of None.

    Work-around: reconfig.jax.climb computes ``min(sigma, -1e-12)`` with the shift
    returned by lowest_mode, which is None when lowest_mode's own check of the
    lowest eigenvalue fails twice (seen here at 5 % compression). A small negative
    shift is returned instead; the next call lowers it until the inertia confirms it."""

    def lowest_mode(self, x, v0=None, sigma=None, **kw):
        lam, v, s = super().lowest_mode(x, v0=v0, sigma=sigma, **kw)
        return lam, v, (-1e-12 if s is None else s)


@dataclass
class State:
    """A stationary point: free coordinates, energy, centre position, index and lowest eigenvalues."""
    name: str
    x: np.ndarray = field(repr=False)
    energy: float
    y_c: float
    index: int
    eigs: list
    grad_max: float

    def summary(self) -> dict:
        return dict(name=self.name, energy=self.energy, y_c=self.y_c, index=self.index,
                    lowest_eigenvalues=[float(v) for v in self.eigs], grad_max=self.grad_max)


class Case:
    """One loading of the clamped beam.

    ``strain``: compressive strain eps_c = (L - l)/L (one end moved, as in the
    authors' code). ``phi_left``, ``phi_right``: clockwise end rotations in
    degrees about ``pivot`` ("centre", "top" or "bottom" of the end section).
    ``hold``: extra (node, component) pairs held at ``hold_values`` (their
    values in the uniformly compressed beam if None).
    """

    def __init__(self, strain=0.01, phi_left=0.0, phi_right=0.0, pivot="centre", nx=99, ny=4,
                 diagonal="up", hold=(), hold_values=None):
        self.strain, self.phi_left, self.phi_right, self.pivot = strain, phi_left, phi_right, pivot
        self.nx, self.ny, self.diagonal = nx, ny, diagonal
        self.beam = b = ClampedBeam(nx=nx, ny=ny, length=L, thickness=T, mu=MU, lam=LAM, diagonal=diagonal,
                                    hold=hold)
        X = b.end_coordinates(strain, np.radians(phi_left), np.radians(phi_right), pivot)
        inner = np.ones(b.mesh.n_nodes, bool)
        inner[b.left] = inner[b.right] = False
        X[inner, 0] = -L / 2 + (b.mesh.X0[inner, 0] + L / 2) * (1 - strain)   # uniformly compressed
        if hold and hold_values is not None:
            for (n, c), v in zip(hold, hold_values):
                X[n, c] = v
        self.X_straight = X
        self.x_straight = b.x_of(X)
        self.energy = b.energy                         # energy(x, xc)
        self.plan = b.hessian_plan()
        self.n_c = b.node_at(YC_X, 0.0)
        # compiled once per beam, shared by every loading of it (see with_loading)
        b._E_args = jax.jit(b.energy)
        b._g_args = jax.jit(jax.grad(b.energy))
        self._set_xc(b.prescribed(X))

    def _set_xc(self, xc):
        self.xc = np.asarray(xc, float)
        self.xcj = jnp.asarray(self.xc)
        xcj, energy = self.xcj, self.beam.energy
        self.E = jax.jit(lambda x: energy(x, xcj))     # energy(x), for methods without args
        self.E_scaled = jax.jit(lambda x: DESCENT_SCALE * energy(x, xcj))
        self._sparse = None

    def with_loading(self, strain=None, phi_left=None, phi_right=None) -> "Case":
        """The same beam (and compiled functions) under another compression or end rotation."""
        import copy
        v = copy.copy(self)
        v.strain = self.strain if strain is None else strain
        v.phi_left = self.phi_left if phi_left is None else phi_left
        v.phi_right = self.phi_right if phi_right is None else phi_right
        X = self.beam.end_coordinates(v.strain, np.radians(v.phi_left), np.radians(v.phi_right), self.pivot)
        xc_new = self.beam.prescribed(X)
        # keep held interior coordinates (if any) at their values
        ends = np.isin(self.beam.fixed_idx // 2, np.concatenate([self.beam.left, self.beam.right]))
        xc = self.xc.copy()
        xc[ends] = xc_new[ends]
        v._set_xc(xc)
        return v

    # -- labels --------------------------------------------------------------
    @property
    def label(self) -> str:
        s = f"eps={100 * self.strain:g}%"
        if self.phi_left:
            s += f", phi_left={self.phi_left:g} deg"
        if self.phi_right:
            s += f", phi_right={self.phi_right:g} deg"
        if (self.phi_left or self.phi_right) and self.pivot != "centre":
            s += f" (pivot {self.pivot})"
        return s + f", mesh {self.nx}x{self.ny} {self.diagonal}"

    # -- measures -----------------------------------------------------------
    def X(self, x) -> np.ndarray:
        return self.beam.X_of(np.asarray(x), self.xc)

    def y_c(self, x) -> float:
        """The paper's y_c: transverse position of the mid-plane node at x = +0.505 mm (node 56)."""
        return float(self.X(x)[self.n_c, 1])

    def energy_of(self, x) -> float:
        return float(self.beam._E_args(jnp.asarray(x), self.xcj))

    def grad_max(self, x) -> float:
        return float(jnp.max(jnp.abs(self.beam._g_args(jnp.asarray(x), self.xcj))))

    # -- solvers ------------------------------------------------------------
    def newton(self, x, gtol=GTOL, max_steps=30):
        """Newton steps with the exact sparse Hessian to the nearest stationary point (any kind)."""
        return rj.newton_refine(self.energy, np.asarray(x), self.plan, args=(self.xcj,), gtol=gtol,
                                max_steps=max_steps)

    def newton_damped(self, x, gtol=GTOL, max_steps=60):
        """Newton steps halved until |grad E| decreases (for starts that are not close).

        Converges to a nearby stationary point of any kind; returns (x, grad_max, steps)
        or raises RuntimeError."""
        from scipy.sparse.linalg import spsolve
        xcj = self.xcj
        grad = lambda y: self.beam._g_args(y, xcj)      # noqa: E731
        x = np.asarray(x, float)
        g = np.asarray(grad(jnp.asarray(x)))
        for k in range(max_steps + 1):
            if np.max(np.abs(g)) <= gtol:
                return x, float(np.max(np.abs(g))), k
            step = spsolve(self.hessian(x).tocsc(), g)
            gn, alpha = np.linalg.norm(g), 1.0
            while alpha > 1e-10:
                xn = x - alpha * step
                if np.isfinite(self.energy_of(xn)):
                    gnew = np.asarray(grad(jnp.asarray(xn)))
                    if np.linalg.norm(gnew) < gn:
                        break
                alpha *= 0.5
            else:
                raise RuntimeError(f"damped Newton: no step reduces |grad E| (|g| = {gn:.3g})")
            x, g = xn, gnew
        raise RuntimeError(f"damped Newton did not reach gtol = {gtol} in {max_steps} steps "
                           f"(|g|max {np.max(np.abs(g)):.3g})")

    def hessian(self, x):
        return rj.sparse_hessian(self.energy, jnp.asarray(x), self.plan, args=(self.xcj,))

    def index(self, x, k=4):
        """Exact index (Sylvester inertia) and the k lowest eigenvalues and eigenvectors."""
        w, V, idx = rj.sparse_lowest_eigenvalues(self.hessian(x), k=k)
        return idx, w, V

    def state(self, name, x, k=4) -> State:
        idx, w, _ = self.index(x, k)
        return State(name, np.asarray(x), self.energy_of(x), self.y_c(x), int(idx), [float(v) for v in w],
                     self.grad_max(x))

    def relax(self, x0, max_step=0.5, max_iter=400_000):
        """L-BFGS then Newton: a minimum near x0 (raises if either fails)."""
        r = rj.minimize(self.energy, jnp.asarray(x0), args=(self.xcj,), gtol=GTOL_LBFGS, max_step=max_step,
                        max_iter=max_iter)
        if not (r.converged or r.grad_max < 1e-7):
            raise RuntimeError(f"minimisation failed: {r.message}, |g| {r.grad_max:.2e}")
        x, g, _ = self.newton(r.x)
        return x, r.iterations

    def follow(self, x, loadings):
        """Relax ``x`` through a sequence of loadings (strain, phi_left, phi_right), each step
        starting from the last state: a quasi-static loading path. Returns [(view, x), ...]."""
        path = []
        for eps, pl, pr in loadings:
            v = self.with_loading(eps, pl, pr)
            x, _ = v.relax(x)
            path.append((v, x))
        return path

    def follow_stationary(self, x, loadings, k=2):
        """Continue a stationary point of any kind through a sequence of loadings with damped
        Newton steps (small steps keep it on its branch). Returns [(view, x, State), ...];
        stops early (and says so in the last entry's name) if Newton fails."""
        path = []
        for eps, pl, pr in loadings:
            v = self.with_loading(eps, pl, pr)
            try:
                x, g, n = v.newton_damped(x)
            except RuntimeError as ex:
                path.append((v, x, State(f"lost: {ex}", np.asarray(x), np.nan, np.nan, -1, [], np.nan)))
                break
            path.append((v, x, v.state("followed", x, k=k)))
        return path

    def random_starts(self, seeds, amplitude=1e-3 * T):
        """The straight compressed beam plus i.i.d. Gaussian noise on every free coordinate."""
        return [self.x_straight + amplitude * np.random.default_rng(s).standard_normal(self.x_straight.size)
                for s in seeds]

    def minima_from_random_starts(self, seeds=range(8), amplitude=1e-3 * T, max_step=0.5):
        """Relax random starts (all at once on the device), refine, classify, and group equal minima."""
        X0 = jnp.asarray(np.array(self.random_starts(seeds, amplitude)))
        res = rj.minimize_batch(self.energy, X0, args=(self.xcj,), gtol=GTOL_LBFGS, max_step=max_step,
                                max_iter=400_000)
        found = []
        for s, r in zip(seeds, res):
            x, g, _ = self.newton(r.x)
            st = self.state(f"seed {s}", x)
            found.append(dict(seed=int(s), lbfgs_iterations=r.iterations, lbfgs_message=r.message,
                              energy=st.energy, y_c=st.y_c, index=st.index, x=x))
        groups = []
        for f in found:
            for gr in groups:
                if np.linalg.norm(f["x"] - gr["x"]) < 1e-6 * L:
                    gr["seeds"].append(f["seed"])
                    break
            else:
                groups.append(dict(x=f["x"], energy=f["energy"], y_c=f["y_c"], index=f["index"],
                                   seeds=[f["seed"]]))
        return found, groups

    # -- symmetry maps (valid for the unrotated beam) --------------------------
    def _node_map(self, mirror_x: bool, mirror_y: bool) -> np.ndarray:
        nx, ny = self.nx, self.ny
        i, j = np.divmod(np.arange(self.beam.mesh.n_nodes), ny + 1)
        i2 = nx - i if mirror_x else i
        j2 = ny - j if mirror_y else j
        return i2 * (ny + 1) + j2

    def mapped(self, x, mirror_x=True, mirror_y=False) -> np.ndarray:
        """The configuration mirrored about mid-span (x -> -x about the compressed beam's centre)
        and/or through the thickness (y -> -y). Needs symmetric end conditions."""
        if self.phi_left or self.phi_right:
            raise ValueError("the symmetry maps need unrotated ends")
        X = self.X(x)
        m = self._node_map(mirror_x, mirror_y)
        Xn = X[m].copy()
        if mirror_x:
            Xn[:, 0] = -self.strain * L - Xn[:, 0]
        if mirror_y:
            Xn[:, 1] = -Xn[:, 1]
        return self.beam.x_of(Xn)

    # -- transition state --------------------------------------------------------
    def sparse(self):
        """The exact sparse Hessian on the device (cuDSS when available), built once."""
        if self._sparse is None:
            self._sparse = _SparseHessian(self.E, self.plan)
        return self._sparse

    def transition_state(self, xa, xb, n_images=11, n_steps=20, relax_iter=100, schedule=None, log=None):
        """String method between xa and xb, climb from the highest image along the softest mode,
        Newton refinement with the exact Hessian; retries closer if Newton lands on a higher-index
        point. Returns (State, info)."""
        t0 = time.time()
        sched = schedule or (lambda s: 0.5 if s < 5 else 0.05 if s < 10 else 0.005 if s < 15 else 0.0005)
        st = rj.string_method(self.E, xa, xb, n_images=n_images, n_steps=n_steps, relax_iter=relax_iter,
                              max_step=sched)
        x, tau = st.images[st.highest], st.tangent()
        attempts = []
        for gtol_climb in (1e-6, 1e-7, 1e-8, 1e-9):
            c, lam, tau = rj.climb(self.E, x, tau, gtol=gtol_climb, max_step=0.05, hessian=self.sparse())
            x = c.x
            if not c.converged:
                attempts.append(dict(climb_gtol=gtol_climb, climb_steps=c.iterations, failed=c.message))
                if log:
                    log(f"   climb to |g| < {gtol_climb:g} failed: {c.message}")
                return None, dict(string_energies=st.energies.tolist(), string_max_history=st.max_energy_history,
                                  attempts=attempts, seconds=time.time() - t0, failed=c.message)
            xt, g, n = self.newton(x)
            s = self.state("transition state", xt)
            attempts.append(dict(climb_gtol=gtol_climb, climb_steps=c.iterations, newton_steps=n,
                                 energy=s.energy, index=s.index))
            if log:
                log(f"   climb to |g| < {gtol_climb:g}: {c.iterations} steps, Newton {n}: E = {s.energy:.10f}, "
                    f"index {s.index}")
            if s.index == 1:
                break
        info = dict(string_energies=st.energies.tolist(), string_max_history=st.max_energy_history,
                    attempts=attempts, seconds=time.time() - t0)
        return s, info

    def bitss_saddle(self, xa, xb, f=0.5, stop=0.01, alpha=10.0):
        """Binary-image search between xa and xb, then damped Newton from the midpoint.
        Returns (State or None, info)."""
        t0 = time.time()
        r = rj.bitss(self.E, jnp.asarray(xa), jnp.asarray(xb), f=f, stop_fraction=stop, alpha=alpha, gtol=5e-8)
        info = dict(rounds=r.rounds, final_distance=r.distance, inner_failures=r.inner_failures)
        try:
            x, g, n = self.newton_damped(r.midpoint, max_steps=80)
        except RuntimeError as ex:
            info.update(failed=str(ex), seconds=time.time() - t0)
            return None, info
        info["seconds"] = time.time() - t0
        return self.state("transition state", x), info

    def descend(self, x_saddle, v, kick=1.0, max_step=0.05, gtol=GTOL_LBFGS, chunk=50, max_chunks=4000):
        """Slide downhill from a saddle, kicked by +-kick (mm, along the unit vector v):
        the two halves of the path through it. Each end is refined by L-BFGS and Newton.

        The kick must leave a gradient along v clearly above ``gtol``: the unstable
        curvatures here are 1e-6 to 1e-5 mJ/mm^2 and the mode is spread over all nodes,
        so after the stiff components relax, a 0.1 mm kick leaves a largest gradient
        component below 1e-8 on the refined mesh and the descent stops at once. A 1 mm
        kick lowers the energy by about 1e-6 mJ, far below the barriers.

        The path is followed on the energy times DESCENT_SCALE (1e4): the steepest-descent
        path does not depend on the energy's scale, steps stay capped at ``max_step``, and
        the tolerance is scaled to match. Without it the first L-BFGS step is the raw
        gradient, which near a saddle with a soft unstable mode (curvature 1e-6 mJ/mm^2)
        is a fraction of a nanometre, and the descent never leaves the saddle."""
        out = {}
        for sgn in (+1, -1):
            d = rj.descent(self.E_scaled, jnp.asarray(np.asarray(x_saddle) + sgn * kick * v), max_step=max_step,
                           gtol=gtol * DESCENT_SCALE, chunk=chunk, max_chunks=max_chunks)
            xe, _ = self.relax(d.points[-1])
            out[sgn] = dict(points=d.points, energies=np.asarray(d.energies) / DESCENT_SCALE, end=xe,
                            converged=bool(d.end_converged))
        return out
