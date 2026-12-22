"""Tools for the capsule example: states on the spherical branch, constrained minimisation and saddle search at
fixed volume, branch following by arc length, shape descriptors.

All lengths in units of R0, energies in units of E H0 R0^2, pressures in units of E H0 / R0.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from reconfig.arclength import follow_sparse
from reconfig.models.axisym_shell import AxisymShell, meridian_crossings, sphere_branch
from reconfig.volume_control import PressureVolumePath, _PV, stability_indices

NU = 0.5


def p_cb(EB: float) -> float:
    """Classical buckling pressure, Eq. 35 (units E H0 / R0)."""
    return -4.0 * np.sqrt(EB)


def v_cb(EB: float) -> float:
    """Classical critical volume, Eq. 36, divided by V0 = 4 pi R0^3 / 3."""
    return sphere_branch(p_cb(EB), NU)["R"] ** 3


class Counter:
    """Counts of energy-gradient and Hessian evaluations for one search."""

    def __init__(self):
        self.n_grad = 0
        self.n_hess = 0


class Counted:
    """The shell with counters on its public evaluations: energy, energy gradient, volume, volume gradient and
    Hessian are counted separately (each call once, whatever the method). Every other attribute is the shell's."""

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


# ------------------------------------------------------------------------------------------- spherical branch
def scaled_rest(s: AxisymShell, lam: float) -> np.ndarray:
    """The rest polygon scaled by lam about the south pole."""
    return s.q_of(lam * s.r0, lam * s.z0)


def _rescale(s, q, factor):
    r, z = s.shape(q)
    return s.q_of(factor * r, factor * z)


def sphere_at_pressure(s: AxisymShell, p: float, gtol: float | None = None, max_iter: int = 30, q_start=None,
                       p_start: float | None = None):
    """Equilibrium of the discrete spherical branch at pressure p: Newton on grad E - p grad V, from q_start (a
    branch state at p_start, rescaled by the closed-form ratio of radii) or from the scaled rest polygon. Near a
    pressure where the Hessian is singular the scaled polygon is not close enough (its residual has a component
    along the soft mode); then the branch is followed from p = 0 in small steps. gtol defaults to
    1e-10 (N/200)^2; a residual below 1e-8 that no longer decreases is accepted as the round-off floor."""
    if gtol is None:
        gtol = 1e-10 * max(1.0, (s.N / 200.0) ** 2)

    def newton(q, pp):
        prev = np.inf
        for it in range(max_iter):
            r = np.asarray(s.grad_energy(q)) - pp * np.asarray(s.grad_volume(q))
            if not np.all(np.isfinite(r)):
                return None
            res = np.max(np.abs(r))
            # converged, or at the round-off floor (no further decrease, residual already 1e-8 or less)
            if res <= gtol or (res <= 1e-8 and res > 0.5 * prev):
                return q if asphericity(s, q) < 2e-2 else None
            prev = res
            q = q - splu(s.hessian(q, pp)).solve(r)
        return None

    lam = sphere_branch(p, s.nu)["lam"]
    if q_start is not None:
        lam0 = sphere_branch(p_start, s.nu)["lam"] if p_start is not None else lam
        q = newton(_rescale(s, q_start, lam / lam0), p)
        if q is not None:
            return q
    q = newton(scaled_rest(s, lam), p)
    if q is not None:
        return q
    q, p_prev = np.zeros(s.n_free), 0.0
    for pp in np.linspace(0.0, p, 201)[1:]:
        q = newton(_rescale(s, q, sphere_branch(pp, s.nu)["lam"] / sphere_branch(p_prev, s.nu)["lam"]), pp)
        if q is None:
            break
        p_prev = pp
    if q is not None:
        return q
    raise RuntimeError(f"sphere_at_pressure: no convergence at p = {p}")


def sphere_at_volume(s: AxisymShell, V: float, gtol: float | None = None):
    """The discrete spherical state at volume V (absolute), with its pressure (Newton on p)."""
    lam = (V / s.V0) ** (1.0 / 3.0)
    from reconfig.models.axisym_shell import sphere_pressure
    p = sphere_pressure(lam, s.nu)
    for _ in range(40):
        q = sphere_at_pressure(s, p, gtol)
        dV = float(s.volume(q)) - V
        if abs(dV) < 1e-13 * V:
            return q, p
        # dV/dp from the linear response along the branch: b . H^-1 b
        H = s.hessian(q, p)
        b = np.asarray(s.grad_volume(q))
        dVdp = float(b @ splu(H).solve(b))
        p -= dV / dVdp
    raise RuntimeError("sphere_at_volume: no convergence")


# ------------------------------------------------------------------------------------------- shape descriptors
def centroid_z(s, q) -> float:
    r, z = s.shape(q)
    dz = np.diff(z)
    # int z dV over the stack of frustums, by the midpoint value of z times the frustum volume
    vol = np.pi / 3.0 * dz * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2)
    zm = 0.5 * (z[:-1] + z[1:])
    return float(np.sum(zm * vol) / np.sum(vol))


def asphericity(s, q) -> float:
    """(max - min) / mean of the distance of the nodes from the volume centroid on the axis."""
    r, z = s.shape(q)
    rho = np.hypot(r, z - centroid_z(s, q))
    return float((rho.max() - rho.min()) / rho.mean())


def mirror_asymmetry(s, q) -> float:
    """Root mean square distance between the meridian and its mirror image about the horizontal plane through the
    volume centroid (node i against node N - i): zero for top-down symmetric shapes (branches 1 and 3)."""
    r, z = s.shape(q)
    zc = centroid_z(s, q)
    return float(np.sqrt(np.mean((r - r[::-1]) ** 2 + (z + z[::-1] - 2 * zc) ** 2)))


def pole_heights(s, q):
    """Inward displacement of the south and north poles relative to the sphere of the same volume, centred at the
    volume centroid (positive: the pole is pushed in)."""
    r, z = s.shape(q)
    R = (float(s.volume(q)) / s.V0) ** (1.0 / 3.0)
    zc = centroid_z(s, q)
    return float(z[0] - (zc - R)), float((zc + R) - z[-1])


def inverted_regions(s, q):
    """Runs of nodes (poles included) where the meridian curves the wrong way (kappa_s < 0): list of
    (first node, last node)."""
    st = s.strains(q)
    psi, ell = st["psi"], st["ell"]
    k = np.concatenate([[2 * psi[0] / ell[0]], np.diff(psi) / (0.5 * (ell[1:] + ell[:-1])),
                        [2 * (np.pi - psi[-1]) / ell[-1]]])
    neg = k < 0
    runs, i = [], 0
    while i < len(neg):
        if neg[i]:
            j = i
            while j + 1 < len(neg) and neg[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def describe(s, q) -> str:
    """Plain label from the regions of reversed curvature: sphere, one dimple (at a pole), two dimples (both poles),
    or crumpled (a reversed region away from the poles)."""
    if asphericity(s, q) < 1e-3:
        return "sphere"
    runs = inverted_regions(s, q)
    N = s.N
    south = any(a == 0 for a, b in runs)
    north = any(b == N for a, b in runs)
    inner = [r_ for r_ in runs if r_[0] > 0 and r_[1] < N]
    if inner:
        return f"crumpled ({len(runs)} reversed regions)"
    if south and north:
        return "two dimples"
    if south or north:
        return "one dimple"
    return "no reversed region"


def legendre_content(s, q, dq, lmax: int = 16) -> np.ndarray:
    """Weights of the Legendre degrees l = 0..lmax in the normal part of the displacement dq of the state q
    (least squares over the nodes, weighted by the rest area)."""
    r, z = s.shape(q)
    zc = centroid_z(s, q)
    th = np.arctan2(r, -(z - zc))                          # polar angle from the south pole
    erho = np.column_stack([np.sin(th), -np.cos(th)])
    rr, zz = s.full_x(np.asarray(dq))
    d = np.column_stack([np.asarray(rr) - s.r0, np.asarray(zz) - s.z0])
    un = np.sum(d * erho, axis=1)
    x = np.cos(th)
    A = np.column_stack([np.polynomial.legendre.legval(x, np.eye(lmax + 1)[l]) for l in range(lmax + 1)])
    w = np.sqrt(np.maximum(s.A_node, 1e-300))
    c, *_ = np.linalg.lstsq(A * w[:, None], un * w, rcond=None)
    norms = 2.0 / (2 * np.arange(lmax + 1) + 1)            # int P_l^2 dx
    e = c ** 2 * norms
    return e / e.sum()


def self_intersects(s, q) -> bool:
    r, z = s.shape(q)
    return bool(meridian_crossings(r, z))


# ------------------------------------------------------------------------------------------- fixed volume
def _restore_volume(s, q, V, cnt: Counter | None = None, tol: float = 1e-13):
    for _ in range(20):
        dV = V - float(s.volume(q))
        if abs(dV) <= tol * V:
            return q
        b = np.asarray(s.grad_volume(q))
        if cnt is not None:
            cnt.n_grad += 1
        q = q + dV * b / (b @ b)
    return q


def _tangent_basis(b):
    """Orthonormal basis of the hyperplane orthogonal to b (n x (n-1))."""
    Q, _ = np.linalg.qr(np.column_stack([b, np.eye(b.size)[:, : b.size - 1]]))
    return Q[:, 1:]


def stationary_at_volume(s, q0, V, *, mode: str = "min", gtol: float = 1e-9, max_iter: int = 400,
                         trust: float = 0.05, uphill_sign: float = 1.0, cnt: Counter | None = None,
                         floor: float = 1e-8, verbose: bool = False, stop_energy: float | None = None):
    """Stationary point of E on V(q) = V from q0, with dense second-order steps in the tangent space.

    mode = "min": saddle-free Newton (each eigen-direction of the projected Hessian of E - p V scaled by
    1/|eigenvalue|), a descent method that leaves saddles. mode = "saddle": eigenvector following, uphill along
    the softest direction and downhill along all others (the direction of the first uphill step is
    ``uphill_sign`` times the softest eigenvector); converges to points of index 1 on the constraint. Steps are
    capped at ``trust`` (root mean square nodal displacement). Every iterate is returned to V(q) = V by moving
    along grad V. A saddle search is abandoned when E exceeds ``stop_energy``. Returns dict(q, p, E, iterations, residual, converged, index_v, eigs)."""
    cnt = cnt if cnt is not None else Counter()
    q = _restore_volume(s, np.asarray(q0, float).copy(), V, cnt)
    n = q.size
    E = float(s.energy(q))
    hist = []
    for it in range(max_iter + 1):
        g = np.asarray(s.grad_energy(q))
        b = np.asarray(s.grad_volume(q))
        cnt.n_grad += 1
        p = float(g @ b / (b @ b))
        rg = g - p * b
        res = float(np.max(np.abs(rg)))
        H = s.hessian(q, p).toarray()
        cnt.n_hess += 1
        Z = _tangent_basis(b)
        w, U = np.linalg.eigh(Z.T @ H @ Z)
        gz = U.T @ (Z.T @ rg)
        if res <= gtol:
            idx = int(np.sum(w < 0))
            return dict(q=q, p=p, E=E, iterations=it, residual=res, converged=True, index_v=idx, eigs=w[:6],
                        n_grad=cnt.n_grad, n_hess=cnt.n_hess, hist=hist)
        if it == max_iter:
            break
        aw = np.maximum(np.abs(w), floor)
        dz = -gz / aw
        if mode == "saddle":
            # uphill along the softest direction (Newton's step there when its eigenvalue is negative); the first
            # step goes along uphill_sign times the softest eigenvector (sign fixed by its largest component)
            if it == 0:
                u0 = Z @ U[:, 0]
                sgn = np.sign(u0[np.argmax(np.abs(u0))])
                dz[0] = uphill_sign * sgn * 1e3 * trust
            else:
                dz[0] = gz[0] / aw[0]
        d = Z @ (U @ dz)
        rms = np.sqrt(np.mean(d ** 2))
        if rms > trust:
            d *= trust / rms
        step = 1.0
        for _ in range(30):
            qn = _restore_volume(s, q + step * d, V, cnt)
            En = float(s.energy(qn))
            if mode == "saddle" and np.isfinite(En):
                break
            if np.isfinite(En) and En <= E + 1e-14 * abs(E):
                break
            step *= 0.5
        hist.append((it, E, res, int(np.sum(w < 0))))
        if mode == "saddle" and stop_energy is not None and E > stop_energy:
            break
        if verbose and it % 10 == 0:
            print(f"  it {it:4d} E {E:.10f} res {res:.2e} neg {int(np.sum(w < 0))} step {step:.3g}")
        q, E = qn, En
    return dict(q=q, p=p, E=E, iterations=max_iter, residual=res, converged=False, index_v=int(np.sum(w < 0)),
                eigs=w[:6], n_grad=cnt.n_grad, n_hess=cnt.n_hess, hist=hist)


def random_start(s, q_sphere, amplitude: float, seed: int, lmax: int | None = None):
    """The sphere plus a random perturbation: independent normal displacements of every free coordinate, scaled
    to the given root mean square (seeded)."""
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(s.n_free)
    d *= amplitude / np.sqrt(np.mean(d ** 2))
    return q_sphere + d


def random_smooth_start(s, q_sphere, amplitude: float, seed: int, lmin: int = 2, lmax: int = 20):
    """The sphere plus a random smooth normal displacement sum_l c_l P_l(cos theta), l = lmin..lmax, with
    independent normal coefficients c_l (seeded), scaled to the largest displacement ``amplitude``."""
    rng = np.random.default_rng(seed)
    c = np.zeros(lmax + 1)
    c[lmin:] = rng.standard_normal(lmax + 1 - lmin)
    r, z = s.shape(q_sphere)
    zc = centroid_z(s, q_sphere)
    th = np.arctan2(r, -(z - zc))
    un = np.polynomial.legendre.legval(np.cos(th), c)
    un *= amplitude / np.max(np.abs(un))
    rr = r + un * np.sin(th)
    zz = z - un * np.cos(th)
    rr[0] = rr[-1] = 0.0
    return s.q_of(rr, zz)


def indices(s, q, p):
    """(index under pressure control, index under volume control, b . H^-1 b) from the sparse Hessian
    (reconfig.volume_control.stability_indices: Sylvester inertia and the Haynsworth count). Where the sparse
    factorisation pivots off the diagonal the inertia is taken from dense eigenvalues instead: the number of
    negative eigenvalues of H, and of H projected on b . dq = 0."""
    H = s.hessian(q, p)
    b = np.asarray(s.grad_volume(q))
    try:
        return stability_indices(H, b)
    except RuntimeError:
        from reconfig.volume_control import constrained_index_dense
        Hd = H.toarray()
        n_p = int(np.sum(np.linalg.eigvalsh(Hd) < 0))
        n_v, _ = constrained_index_dense(Hd, b)
        return n_p, n_v, float(b @ np.linalg.solve(Hd, b))


# ------------------------------------------------------------------------------------------- branch following
def follow_branch(s, q0, p0, direction_q, *, p_ref: float, ds: float = 0.01, ds_max: float = 0.05,
                  max_steps: int = 2000, stop=None, direction_p: float = 0.0, max_turn: float = 20.0,
                  tol: float | None = None):
    """Equilibria of E - p V through (q0, p0) by pseudo-arc-length continuation (``reconfig.arclength``), started
    along (direction_q, direction_p). Arc length counts the root mean square nodal displacement (in R0) and the
    pressure in units of p_ref. ``stop(q, p, V, dVds)`` ends the branch. ``tol`` on max |grad E - p grad V|
    defaults to 1e-9 (N/200)^2 (the round-off of a Newton correction grows with the bending stiffness of the
    shortest segments). Returns a PressureVolumePath."""
    n = s.n_free
    if tol is None:
        NN = getattr(s, "N", None) or getattr(getattr(s, "s", None), "N", 200)
        tol = 1e-9 * max(1.0, (NN / 200.0) ** 2)
    pv = _PV(s)
    scale = np.concatenate([np.full(n, np.sqrt(n)), [p_ref]])
    z0 = np.concatenate([np.asarray(q0, float), [p0]])
    d = np.concatenate([np.asarray(direction_q, float), [direction_p]])
    stop_fn = None
    if stop is not None:
        def stop_fn(z, t):
            q = z[:-1]
            return stop(q, z[-1], float(s.volume(q)), float(np.dot(np.asarray(s.grad_volume(q)), t[:-1])))
    curve = follow_sparse(pv.residual, pv.jacobian, z0, d, scale=scale, ds=ds, ds_max=ds_max, max_steps=max_steps,
                          tol=tol, max_turn=max_turn, stop=stop_fn)
    Q = curve.z[:, :-1]
    P = curve.z[:, -1]
    V = np.array([float(s.volume(q)) for q in Q])
    E = np.array([float(s.energy(q)) for q in Q])
    dVds = np.array([float(np.dot(np.asarray(s.grad_volume(q)), t[:-1])) for q, t in zip(Q, curve.t)])
    path = PressureVolumePath(Q, P, V, E, dVds, curve.t[:, -1].copy(), curve, scale, n_grad=pv.n_grad,
                              n_hess=pv.n_hess)
    path.tol = tol
    return path


def newton_at_pressure(s, q0, p, gtol: float = 1e-10, max_iter: int = 40):
    """Newton on grad E - p grad V = 0 (pressure held) from q0."""
    q = np.asarray(q0, float).copy()
    for it in range(max_iter):
        r = np.asarray(s.grad_energy(q)) - p * np.asarray(s.grad_volume(q))
        if np.max(np.abs(r)) <= gtol:
            return q, it
        q = q - splu(s.hessian(q, p)).solve(r)
    raise RuntimeError(f"newton_at_pressure: residual {np.max(np.abs(r)):.2e}")


def transfer(s_from: AxisymShell, q, s_to: AxisymShell):
    """Interpolate a state onto another grid (cubic interpolation of r and z in s0)."""
    from scipy.interpolate import CubicSpline
    r, z = s_from.shape(q)
    rr = CubicSpline(s_from.s0, r)(s_to.s0)
    zz = CubicSpline(s_from.s0, z)(s_to.s0)
    rr[0] = rr[-1] = 0.0
    return s_to.q_of(rr, zz)


# ------------------------------------------------------------------------------------------- top-down symmetry
def mirror_basis(s: AxisymShell) -> np.ndarray:
    """Orthonormal basis (n x m) of the displacements q that are mirror-symmetric about the equator: node i and
    node N - i move as mirror images (r equal, z reflected about the mid-height z_N / 2)."""
    N = s.N
    n = s.n_free
    cols = []

    def zero():
        return np.zeros(n)

    ir = lambda i: i - 1                       # index of r_i in q, i = 1..N-1  # noqa: E731
    iz = lambda i: N - 1 + i - 1               # index of z_i in q, i = 1..N    # noqa: E731
    for i in range(1, N):
        if i < N - i:
            c = zero()
            c[ir(i)] = c[ir(N - i)] = 1.0
            cols.append(c)
            c = zero()
            c[iz(i)], c[iz(N - i)] = 1.0, -1.0
            cols.append(c)
        elif i == N - i:
            c = zero()
            c[ir(i)] = 1.0
            cols.append(c)
    c = zero()
    c[iz(N)] = 1.0
    for j in range(1, N):
        if j > N - j:
            c[iz(j)] = 1.0
        elif j == N - j:
            c[iz(j)] = 0.5
    cols.append(c)
    B, _ = np.linalg.qr(np.column_stack(cols))
    return B


class Restricted:
    """The shell restricted to q = q_origin + B y (B orthonormal columns), with the interface of
    reconfig.volume_control. A stationary point in y of a subspace invariant under a symmetry of the energy is a
    stationary point of the full model (symmetric criticality); its stability must be judged in the full model."""

    def __init__(self, s: AxisymShell, B: np.ndarray, q_origin=None):
        self.s, self.B = s, B
        self.q_origin = np.zeros(s.n_free) if q_origin is None else np.asarray(q_origin, float)
        self.n_free = B.shape[1]

    def q(self, y):
        return self.q_origin + self.B @ np.asarray(y, float)

    def y(self, q):
        return self.B.T @ (np.asarray(q, float) - self.q_origin)

    def energy(self, y):
        return self.s.energy(self.q(y))

    def grad_energy(self, y):
        return self.B.T @ np.asarray(self.s.grad_energy(self.q(y)))

    def volume(self, y):
        return self.s.volume(self.q(y))

    def grad_volume(self, y):
        return self.B.T @ np.asarray(self.s.grad_volume(self.q(y)))

    def hessian(self, y, p: float = 0.0):
        H = self.s.hessian(self.q(y), p)
        return sp.csc_matrix(self.B.T @ (H @ self.B))
