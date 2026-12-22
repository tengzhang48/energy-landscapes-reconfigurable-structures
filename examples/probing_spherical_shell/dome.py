"""Tools for the probing-spherical-shell example: equilibria of the clamped dome under pressure and
under the probe, branch following, stationary points of the enthalpy, shape descriptors.

Units of :mod:`reconfig.models.axisym_shell_clamped`: lengths in R, energies in Y R^2 = E h R,
pressures in Y/R; the bending modulus EB = D/(Y R^2) = (h/R)^2 / (12 (1 - nu^2)), which for nu = 0.5
is (h/R)^2 / 9. The classical buckling pressure (Eq. 1 of the paper, Zoelly 1915) is
p_c = 4 sqrt(Y EB)/R^2 = E h^2/R^2 / sqrt(3(1 - nu^2)), exactly 4 sqrt(EB) in these units for
nu = 0.5.

Paper normalisations (Eqs. 3 to 5), with nu = 0.5:

    xi_bar = sqrt(1 - nu^2) xi / h      (xi the inward pole displacement),
    F_bar  = F R / (2 pi D)             (D = E h^3 / 12(1 - nu^2) = EB Y R^2),
    p_bar  = p / p_c,

which in model units (R = Y = 1, h = 3 sqrt(EB)) are xi_bar = 0.8660 xi/h, F_bar = F / (2 pi EB),
F/(E h^2) = F / h.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from reconfig.arclength import follow_sparse
from reconfig.models.axisym_shell_clamped import ClampedDomeShell, defect_depth
from reconfig.volume_control import PressureVolumePath, _PV

NU = 0.5


def p_classic(EB: float) -> float:
    """Classical buckling pressure, Eq. 1 (units Y/R; for nu = 0.5, 4 sqrt(EB))."""
    return 4.0 * np.sqrt(EB)


def xi_bar(s: ClampedDomeShell, xi: float) -> float:
    """Normalised indentation of the paper, Eq. 3."""
    return np.sqrt(1.0 - NU ** 2) * xi / (3.0 * np.sqrt(s.EB))


def F_bar(s: ClampedDomeShell, F: float) -> float:
    """Normalised probe force of the paper, Eq. 4."""
    return F / (2.0 * np.pi * s.EB)


def F_over_Eh2(s: ClampedDomeShell, F: float) -> float:
    """F/(E h^2), the force unit of the paper's Fig. 7."""
    return F / (3.0 * np.sqrt(s.EB))


class Counter:
    """Counts of enthalpy, enthalpy-gradient and Hessian evaluations for one search."""

    def __init__(self):
        self.n_energy = 0
        self.n_grad = 0
        self.n_hess = 0


class Counted:
    """The shell with counters on its evaluations (each call once, whatever the method)."""

    def __init__(self, s):
        self._s = s
        self.counts = dict(energy=0, grad_energy=0, volume=0, grad_volume=0, hessian=0)

    def __getattr__(self, name):
        return getattr(self._s, name)

    def energy(self, q):
        self.counts["energy"] += 1
        return self._s.energy(q)

    def grad_energy(self, q):
        self.counts["grad_energy"] += 1
        return self._s.grad_energy(q)

    def volume(self, q):
        self.counts["volume"] += 1
        return self._s.volume(q)

    def grad_volume(self, q):
        self.counts["grad_volume"] += 1
        return self._s.grad_volume(q)

    def hessian(self, q, p: float = 0.0):
        self.counts["hessian"] += 1
        return self._s.hessian(q, p)

    def reset(self):
        for k in self.counts:
            self.counts[k] = 0


# ---------------------------------------------------------------------------- equilibria
def newton_at_pressure(s: ClampedDomeShell, q0, p: float, gtol: float = 1e-10, max_iter: int = 50):
    """Newton on grad (E + pV) = 0 at fixed depressurisation p, from q0. Returns (q, iterations)
    or None. A residual at the round-off floor is accepted."""
    q = np.asarray(q0, float).copy()
    prev = np.inf
    for it in range(max_iter):
        r = np.asarray(s.grad_energy(q)) + p * np.asarray(s.grad_volume(q))
        if not np.all(np.isfinite(r)):
            return None, it
        res = float(np.max(np.abs(r)))
        if res <= gtol or (res <= 10.0 * gtol and res > 0.5 * prev):
            return q, it
        prev = res
        try:
            q = q - splu(s.hessian(q, -p)).solve(r)
        except RuntimeError:
            return None, it
    return None, max_iter


def newton_probed(s: ClampedDomeShell, q0, p: float, z_pole: float, gtol: float = 1e-10,
                  max_iter: int = 50):
    """Newton on grad (E + pV) = 0 with the pole height z_pole imposed. Returns (q, F,
    iterations) with F = -dG/dz_0 the downward probe force. A residual at the round-off floor is
    accepted as in :func:`newton_at_pressure`."""
    i0 = s.i_z0
    q = np.asarray(q0, float).copy()
    q[i0] = z_pole - s.z0[0]
    keep = np.ones(q.size, bool)
    keep[i0] = False
    prev = np.inf
    for it in range(max_iter):
        r = np.asarray(s.grad_energy(q)) + p * np.asarray(s.grad_volume(q))
        if not np.all(np.isfinite(r)):
            return None, np.nan, it
        res = float(np.max(np.abs(r[keep])))
        if res <= gtol or (res <= 10.0 * gtol and res > 0.5 * prev):
            g = float(r[i0])                                   # dG/dz_0 at the constrained optimum
            return q, -g, it
        H = s.hessian(q, -p).toarray()
        dq = np.zeros_like(q)
        dq[keep] = np.linalg.solve(H[np.ix_(keep, keep)], -r[keep])
        if np.max(np.abs(dq)) < 1e-15 * (1.0 + np.max(np.abs(q))):
            return None, np.nan, it                             # stalled above the tolerance
        step = 1.0
        for _ in range(20):                                     # damp when the residual grows
            qn = q + step * dq
            rn = np.asarray(s.grad_energy(qn)) + p * np.asarray(s.grad_volume(qn))
            rn_max = float(np.max(np.abs(rn[keep]))) if np.all(np.isfinite(rn)) else np.inf
            if rn_max < res or (res <= 10.0 * gtol and rn_max < 1.05 * res):
                break
            step *= 0.5
        else:
            return None, np.nan, it
        q, prev = qn, res
    return None, np.nan, max_iter


def equilibrate(s: ClampedDomeShell, p: float, q0=None, steps: int = 40):
    """Equilibrium of the unprobed shell at pressure p: continuation from p = 0 to p in adaptive
    steps (Newton on each, the step halved on failure), from the rest shape (or from q0 at p = 0)."""
    q = np.zeros(s.n_free) if q0 is None else np.asarray(q0, float).copy()
    gtol = gtol_of(s, p)
    p_now = 0.0
    dp = p / steps
    while p_now < p * (1 - 1e-12):
        pp = min(p_now + dp, p)
        qn, _ = newton_at_pressure(s, q, pp, gtol=gtol)
        if qn is None:
            dp *= 0.5
            if dp < 1e-6 * max(p, 1e-12):
                raise RuntimeError(f"equilibrate: no convergence at p = {pp:.5f}")
            continue
        q, p_now = qn, pp
    return q


def gtol_of(s: ClampedDomeShell, p: float, rtol: float = 1e-8) -> float:
    """Newton tolerance on max |grad (E + pV)|: rtol times the pressure force scale, above the
    round-off floor of the gradient, which grows like N^2 (measured: 1e-13 at N = 100, 1.5e-11 at
    N = 800) and is taken as 1e-17 N^2."""
    q0 = np.zeros(s.n_free)
    return max(rtol * max(p, 1e-3) * float(np.max(np.abs(np.asarray(s.grad_volume(q0))))),
               1e-17 * s.N ** 2)


# ---------------------------------------------------------------------------- probe curve
def probe_curve(s: ClampedDomeShell, q_pre, p: float, xi_end: float, n: int = 200,
                dxi0: float | None = None):
    """Force-displacement curve at pressure p from the pre-indentation state q_pre: the pole height
    is lowered in adaptive steps up to the indentation xi_end (in R), each state solved by Newton
    with the pole held. Returns a dict with xi, F arrays (units R and Y R) and the states.
    Steps are halved when Newton fails or the shape turns inside out."""
    r, z = s.shape(q_pre)
    z_start = float(z[0])
    if dxi0 is None:
        dxi0 = 0.25 * 3.0 * np.sqrt(s.EB)
    gtol = gtol_of(s, p)
    xs, Fs, qs = [0.0], [0.0], [np.asarray(q_pre, float).copy()]
    xi = 0.0
    dxi = dxi0
    q = qs[0]
    while xi < xi_end and len(xs) < 4 * n:
        xi_try = min(xi + dxi, xi_end)
        qn, F, _ = newton_probed(s, q, p, z_start - xi_try, gtol=gtol)
        ok = qn is not None
        if ok:
            q = qn
            xi = xi_try
            xs.append(xi)
            Fs.append(F)
            qs.append(q.copy())
            if dxi < dxi0:
                dxi *= 1.6
        else:
            dxi *= 0.4
            if dxi < 1e-6:
                break
    return dict(xi=np.array(xs), F=np.array(Fs), q=qs, p=p)


def F_max_and_zero(s: ClampedDomeShell, curve):
    """The maximum force of a probe curve and, on the descending branch, the indentation where the
    force returns to zero (bracketed on the curve and polished by bisection on the pole height)."""
    xi, F = curve["xi"], curve["F"]
    j = int(np.argmax(F))
    out = dict(xi_max=float(xi[j]), F_max=float(F[j]))
    tail = np.nonzero((np.arange(len(F)) > j) & (F <= 0.0))[0]
    if len(tail):
        k = int(tail[0])
        out["xi_zero"] = float(xi[k])
    return out


# ---------------------------------------------------------------------------- branch in p
class _PVpos:
    """Residual and Jacobian of grad (E + pV) = 0 in z = (q, p) (a depressurisation p > 0), by
    wrapping the shell so that reconfig.volume_control._PV sees the negated pressure."""

    def __init__(self, s):
        self._pv = _PV(_NegP(s))
        self.n_grad = 0
        self.n_hess = 0

    def residual(self, z):
        self.n_grad = self._pv.n_grad
        return self._pv.residual(z)

    def jacobian(self, z):
        self.n_hess = self._pv.n_hess
        return self._pv.jacobian(z)


class _NegP:
    """The shell with the volume terms negated, so that _PV's grad E - p grad V becomes
    grad E + p grad V and its Hessian that of E + pV."""

    def __init__(self, s):
        self.s = s
        self.n_free = s.n_free
        self.N = s.N

    def energy(self, q):
        return self.s.energy(q)

    def grad_energy(self, q):
        return self.s.grad_energy(q)

    def volume(self, q):
        return -self.s.volume(q)

    def grad_volume(self, q):
        return -self.s.grad_volume(q)

    def hessian(self, q, p):
        return self.s.hessian(q, -p)


def follow_pressure_branch(s: ClampedDomeShell, q0, p0, direction_q, *, p_ref: float,
                           ds: float = 0.02, ds_max: float = 0.1, max_steps: int = 4000,
                           stop=None, direction_p: float = 1.0, tol: float | None = None):
    """Equilibria of G = E + pV through (q0, p0) by pseudo-arc-length continuation, started along
    (direction_q, direction_p); arc length counts the RMS nodal displacement and p / p_ref."""
    n = s.n_free
    if tol is None:
        tol = 1e-9 * max(1.0, (s.N / 200.0) ** 2)
    pv = _PVpos(s)
    scale = np.concatenate([np.full(n, np.sqrt(n)), [p_ref]])
    z0 = np.concatenate([np.asarray(q0, float), [p0]])
    d = np.concatenate([np.asarray(direction_q, float), [direction_p]])
    stop_fn = None
    if stop is not None:
        def stop_fn(z, t):
            return stop(z[:-1], z[-1])
    curve = follow_sparse(pv.residual, pv.jacobian, z0, d, scale=scale, ds=ds, ds_max=ds_max,
                          max_steps=max_steps, tol=tol, stop=stop_fn)
    Q = curve.z[:, :-1]
    P = curve.z[:, -1]
    V = np.array([float(s.volume(q)) for q in Q])
    E = np.array([float(s.energy(q)) for q in Q])
    dVds = np.array([float(np.dot(np.asarray(s.grad_volume(q)), t[:-1])) for q, t in zip(Q, curve.t)])
    dpds = curve.t[:, -1].copy()
    return PressureVolumePath(Q, P, V, E, dVds, dpds, curve, scale, n_grad=pv.n_grad,
                              n_hess=pv.n_hess)


# ---------------------------------------------------------------------------- stationary points of G
def stability(s: ClampedDomeShell, q, p: float):
    """(index, lowest eigenvalues) of the Hessian of G = E + pV at q (dense, n is small)."""
    H = s.hessian(q, -p).toarray()
    w = np.linalg.eigvalsh(0.5 * (H + H.T))
    return int(np.sum(w < 0)), w


def stationary(s: ClampedDomeShell, q0, p: float, mode: str = "min", gtol: float = 1e-10,
               max_iter: int = 300, trust: float = 0.05, cnt: Counter | None = None):
    """Stationary point of the enthalpy G = E + pV (p a depressurisation, p > 0) from q0. mode = "min": saddle-free Newton (each eigenvalue
    of the Hessian replaced by its sign times its magnitude, a descent method that leaves saddles).
    mode = "saddle": eigenvector following, uphill along the softest eigenvector and a Newton step
    downhill along all others. Steps capped at ``trust`` (RMS nodal displacement). Returns a dict
    with q, G, residual, converged, index, eigenvalues and the evaluation counts."""
    cnt = cnt if cnt is not None else Counter()
    q = np.asarray(q0, float).copy()
    G = lambda qq: float(s.energy(qq)) + p * float(s.volume(qq))
    E = G(q)
    cnt.n_energy += 1
    for it in range(max_iter + 1):
        g = np.asarray(s.grad_energy(q)) + p * np.asarray(s.grad_volume(q))
        cnt.n_grad += 1
        res = float(np.max(np.abs(g)))
        H = s.hessian(q, -p).toarray()
        cnt.n_hess += 1
        w, U = np.linalg.eigh(H)
        if res <= gtol:
            return dict(q=q, G=E, p=p, iterations=it, residual=res, converged=True,
                        index=int(np.sum(w < 0)), eigs=w[:6], n_energy=cnt.n_energy, n_grad=cnt.n_grad, n_hess=cnt.n_hess)
        if it == max_iter:
            break
        if mode == "saddle":
            # uphill along the softest direction, downhill along all others (as the capsule's
            # eigenvector following: the Newton step with the softest eigenvalue's sign flipped)
            mod = np.maximum(np.abs(w), 1e-8)
            dz = -(U.T @ g) / mod
            dz[0] = -dz[0]
            d = U @ dz
        else:
            # saddle-free Newton: every direction scaled by 1/|eigenvalue| (a descent method)
            mod = np.maximum(np.abs(w), 1e-8)
            d = -U @ ((U.T @ g) / mod)
        rms = float(np.sqrt(np.mean(d ** 2)))
        if rms > trust:
            d *= trust / rms
        step = 1.0
        for _ in range(30):
            qn = q + step * d
            En = G(qn)
            cnt.n_energy += 1
            if np.isfinite(En) and (En <= E + 1e-14 * abs(E) or mode == "saddle"):
                break
            step *= 0.5
        q, E = qn, En
    return dict(q=q, G=E, p=p, iterations=max_iter, residual=res, converged=False,
                index=int(np.sum(w < 0)), eigs=w[:6], n_energy=cnt.n_energy, n_grad=cnt.n_grad, n_hess=cnt.n_hess)


def random_start(s: ClampedDomeShell, q_ref, amplitude: float, seed: int):
    """A state plus independent normal displacements of every free coordinate, scaled to the given
    RMS (seeded)."""
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(s.n_free)
    d *= amplitude / np.sqrt(np.mean(d ** 2))
    return np.asarray(q_ref, float) + d


def random_smooth_start(s: ClampedDomeShell, q_ref, amplitude: float, seed: int, lmax: int = 24):
    """A state plus a smooth random perturbation: normal displacement sum_l c_l P_l(cos beta) with
    independent normal c_l, l = 1..lmax, scaled to the largest displacement ``amplitude``."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(lmax + 1)
    c[0] = 0.0
    beta = s.beta
    un = np.polynomial.legendre.legval(np.cos(beta), c)
    un *= amplitude / np.max(np.abs(un))
    r, z = s.shape(q_ref)
    rr = r + un * np.sin(beta)
    zz = z - un * np.cos(beta)
    rr[0] = 0.0
    return s.q_of(rr, zz)


def transfer(s_from: ClampedDomeShell, q, s_to: ClampedDomeShell):
    """Interpolate a state onto another grid (cubic interpolation of r and z in s0)."""
    from scipy.interpolate import CubicSpline
    r, z = s_from.shape(q)
    rr = CubicSpline(s_from.s0, r)(s_to.s0)
    zz = CubicSpline(s_from.s0, z)(s_to.s0)
    rr[0] = 0.0
    return s_to.q_of(rr, zz)


# ---------------------------------------------------------------------------- contact probe
class ContactProbe:
    """The dome pressed by a rigid frictionless sphere whose centre descends along the axis, as in
    the paper's experiments and FEM (Sec. 3.3: rigid indenter of tip radius a, hard frictionless
    contact, indentation imposed on the indenter). The active nodes (the pole and its k - 1
    neighbours) are constrained to lie on the sphere, r_i = sqrt(a^2 - (z_i - zc)^2), with z_i free
    (frictionless sliding); a is the radius plus h/2, since the shell is discretised by its
    mid-surface. The sphere first touches the pole of the reference state at zc0 = z_pole + a, and
    the imposed indentation is xi = zc0 - zc."""

    def __init__(self, s: ClampedDomeShell, a: float, q_ref=None):
        import jax
        import jax.numpy as jnp
        self.s, self.a = s, float(a)
        _, z_ref = s.shape(np.zeros(s.n_free) if q_ref is None else q_ref)
        self.zc0 = float(z_ref[0]) + self.a
        jax.config.update("jax_enable_x64", True)

        # (G assembled once; pressure entered through the wrapper below)
        def Gp(q, zc, k, p):
            r, z = s.full_x(q)
            zi = z[1:k]
            r = r.at[1:k].set(jnp.sqrt(jnp.maximum(a ** 2 - (zi - zc) ** 2, 1e-30)))
            return s._energy_x(r, z) + p * s._volume_x(r, z)
        self._G = jax.jit(Gp, static_argnums=2)
        self._dG = jax.jit(jax.grad(Gp, argnums=0), static_argnums=2)
        self._dG_zc = jax.jit(jax.grad(Gp, argnums=1), static_argnums=2)
        self._H = jax.jit(jax.hessian(Gp, argnums=0), static_argnums=2)

    def energy(self, q, zc, k, p):
        return float(self._G(jnp_a(q), zc, k, p))

    def force(self, q, zc, k, p):
        """The downward probe force -dG/dzc at a constrained optimum, including the pole, whose
        height is tied to the sphere (z_0 = zc - a)."""
        g = np.asarray(self._dG(jnp_a(q), zc, k, p))
        return -(float(self._dG_zc(jnp_a(q), zc, k, p)) + float(g[self.s.i_z0]))

    def solve(self, q0, zc, k, p, gtol=None, max_iter=40, damping=12):
        """Newton on the free coordinates with the pole at the bottom of the sphere (z_0 = zc - a
        held) and nodes 1..k-1 on the sphere (their r is not an unknown). Returns (q, iterations);
        q is None when no convergence. The returned q carries the ACTIVE r values, so that the
        plain shell functions evaluate the constrained shape."""
        s = self.s
        if gtol is None:
            gtol = gtol_of(s, p)
        q = np.asarray(q0, float).copy()
        self._project(q, zc, k)
        keep = np.ones(q.size, bool)
        keep[s.i_z0] = False                       # the pole is pinned to the sphere's lowest point
        keep[:k - 1] = False                       # r of the nodes 1..k-1 is set by the contact
        prev = np.inf
        for it in range(max_iter):
            g = np.asarray(self._dG(jnp_a(q), zc, k, p))
            res = float(np.max(np.abs(g[keep])))
            if res <= gtol or (res <= 10.0 * gtol and res > 0.5 * prev):
                return q, it
            H = np.asarray(self._H(jnp_a(q), zc, k, p))
            dq = np.zeros_like(q)
            dq[keep] = np.linalg.solve(H[np.ix_(keep, keep)], -g[keep])
            step = 1.0
            for _ in range(damping):
                qn = q + step * dq
                gn = np.asarray(self._dG(jnp_a(qn), zc, k, p))
                if np.all(np.isfinite(gn)) and (np.max(np.abs(gn[keep])) < res or (res <= 10.0 * gtol and np.max(np.abs(gn[keep])) < 1.05 * res)):
                    break
                step *= 0.5
            else:
                return None, it
            q, prev = qn, res
        return None, max_iter

    def _project(self, q, zc, k):
        """Set z_0 and the r of nodes 1..k-1 to their constrained values, in place (the stored r
        values are inert during the Newton but make q a valid state of the constrained shape)."""
        s = self.s
        q[s.i_z0] = zc - self.a - s.z0[0]
        if k > 1:
            z = s.z0[1:k] + q[s.N - 2 + 1: s.N - 2 + k]
            q[:k - 1] = np.sqrt(np.maximum(self.a ** 2 - (z - zc) ** 2, 0.0)) - s.r0[1:k]

    def penetration(self, q, zc, k):
        """How far the closest node beyond the patch pokes into the sphere (0: none)."""
        r, z = self.s.shape(q)
        d = np.sqrt(r[k:] ** 2 + (z[k:] - zc) ** 2)
        return float(max(np.max(self.a - d), 0.0)) if len(d) else 0.0


def jnp_a(q):
    import jax.numpy as jnp
    return jnp.asarray(q, dtype=jnp.float64)

def contact_curve(s: ClampedDomeShell, a: float, p: float, xi_end: float, q_pre=None, n: int = 120):
    """Probe curve with the rigid sphere (the paper's protocol): adaptive stepping in the indenter
    position, the active set grown when the next node would penetrate the sphere. Returns a dict
    with xi (indenter displacement), F, k (active nodes) and the states. Node i counts as
    penetrating when its distance to the sphere centre is below a - tol. A change to tension
    ends the physical contact branch and brackets release between two tested displacements."""
    cp = ContactProbe(s, a, q_ref=q_pre)
    h = 3.0 * np.sqrt(s.EB)
    dxi = 0.25 * h
    xi = 0.0
    q = np.zeros(s.n_free) if q_pre is None else np.asarray(q_pre, float).copy()
    k = 1
    xs, Fs, ks, qs = [0.0], [0.0], [1], [q.copy()]
    tol = 1e-3 * h
    release_bracket = None
    while xi < xi_end and len(xs) < 8 * n:
        xi_try = min(xi + dxi, xi_end)
        zc = cp.zc0 - xi_try
        qn, it = cp.solve(q, zc, k, p)
        pen = cp.penetration(qn, zc, k) if qn is not None else 1.0
        if qn is not None and pen > tol and k < 12:
            k += 1                                             # grow the patch and retry
            continue
        if qn is not None and pen <= tol:
            force = cp.force(qn, zc, k, p)
            if force < 0:
                # A frictionless probe cannot supply tension. Retain the last compressive
                # state and report the bracket instead of assigning a post-release shape.
                release_bracket = (xi, xi_try)
                break
            q = qn
            xi = xi_try
            xs.append(xi)
            Fs.append(force)
            ks.append(k)
            qs.append(qn.copy())
            if dxi < 0.25 * h:
                dxi *= 1.6
        else:
            dxi *= 0.4
            if dxi < 1e-3 * h:
                break
    return dict(xi=np.array(xs), F=np.array(Fs), k=np.array(ks), q=qs, p=p,
                release_bracket=release_bracket)
