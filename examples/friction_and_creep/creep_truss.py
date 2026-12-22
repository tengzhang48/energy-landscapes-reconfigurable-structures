"""Mises truss with a viscoelastic vertical element (Gomez, Moulton and Vella 2019), dimensionless.

The paper (arXiv version, Section 2) writes the standard linear solid (SLS) as a relation between stress and strain,
Eq. (3), and the motion of the mass as Eq. (5):

    (1/(1-beta)) X' + X = Sigma' + Sigma,        De^-2 X'' = X (X - 2)(1 - X) - lambda Sigma + F.

Here the SLS is written with its internal variable: V is the strain of the dashpot (scaled like X), so the spring in
series with the dashpot is stretched by X - V. Then Sigma = X + beta/(1-beta) (X - V) and the dashpot law is
dV/dT = X - V. With V held fixed the truss is elastic, with the energy

    U(X; V) = X^2 (X-2)^2 / 4  +  (lambda/2) X^2  +  (c/2) (X - V)^2,       c = lambda beta / (1 - beta),

and De^-2 X'' = -dU/dX + F. dU/dX = Feq(X; Lambda) - c V with Lambda = lambda/(1-beta) and the paper's
Feq(X; lam) = -X (X - 2)(1 - X) + lam X (p. 9). The curvature U'' = Feq'(X; Lambda) does not depend on V.

Everything here is small and explicit (one coordinate, one internal variable) so that it can move to a browser page.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from reconfig import Landscape, classify  # noqa: E402

LAMBDA_FOLD, X_FOLD = 0.25, 1.5          # the paper's saddle-node of the relaxed truss (p. 9)


def feq(X, lam):
    """The paper's equilibrium force Feq(X; lam) = -X (X-2)(1-X) + lam X (p. 9)."""
    return X * (X - 1.0) * (X - 2.0) + lam * X


def dfeq(X, lam):
    """dFeq/dX."""
    return 3.0 * X * X - 6.0 * X + 2.0 + lam


@dataclass(frozen=True)
class Truss:
    lam: float            # relative stiffness of the vertical element, lambda = A E1 / (k h0 alpha0^2)
    beta: float           # relaxation parameter E2 / (E1 + E2)
    De: float = 100.0     # Deborah number (relaxation time over elastic time)

    @property
    def Lam(self) -> float:
        """Unrelaxed stiffness lambda/(1-beta): the vertical element just after a fast step."""
        return self.lam / (1.0 - self.beta)

    @property
    def c(self) -> float:
        """Stiffness of the spring in series with the dashpot, lambda beta/(1-beta)."""
        return self.lam * self.beta / (1.0 - self.beta)

    # ---- the elastic energy at frozen V ----------------------------------------------------------------------
    def energy(self, X, V):
        return 0.25 * X * X * (X - 2.0) ** 2 + 0.5 * self.lam * X * X + 0.5 * self.c * (X - V) ** 2

    def force(self, X, V):
        """dU/dX: the force an indenter must apply to hold X (downwards positive)."""
        return feq(X, self.Lam) - self.c * V

    def stiffness(self, X):
        """d2U/dX2 (independent of V)."""
        return dfeq(X, self.Lam)

    def landscape(self, V: float) -> Landscape:
        """The frozen-V energy as a reconfig.Landscape of one unknown (for classify)."""
        return Landscape(energy=lambda x: float(self.energy(x[0], V)),
                         gradient=lambda x: np.array([self.force(x[0], V)]),
                         hessian=lambda x: np.array([[self.stiffness(x[0])]]))

    def stationary(self, V: float):
        """Stationary points of U(.; V): real roots of X^3 - 3X^2 + (2 + Lambda) X - c V, each classified.

        Returns a list of dicts sorted by X with keys X, U, kind, index (number of negative Hessian eigenvalues).
        """
        r = np.roots([1.0, -3.0, 2.0 + self.Lam, -self.c * V])
        xs = sorted(float(z.real) for z in r if abs(z.imag) < 1e-9 * max(1.0, abs(z)))
        L = self.landscape(V)
        out = []
        for x in xs:
            # one Newton step polishes the root of the cubic
            x = x - self.force(x, V) / self.stiffness(x) if abs(self.stiffness(x)) > 1e-12 else x
            p = classify(L, np.array([x]), tol=1e-12)
            out.append(dict(X=x, U=float(self.energy(x, V)), kind=p.kind, index=p.index,
                            grad=p.grad_norm, curvature=float(p.eigenvalues[0])))
        return out

    def wells(self, V: float):
        """(natural minimum, saddle, inverted minimum) of U(.; V); entries are None where absent."""
        st = self.stationary(V)
        mins = [s for s in st if s["index"] == 0 and s["kind"] == "minimum"]
        sads = [s for s in st if s["index"] == 1]
        nat = next((s for s in mins if s["X"] < 1.0), None)
        inv = next((s for s in mins if s["X"] > 1.0), None)
        sad = sads[0] if sads else None
        return nat, sad, inv

    # ---- folds of the frozen landscape ------------------------------------------------------------------------
    def x_turning(self):
        """X_minus, X_plus where U'' = 0 (the paper's X_pm, p. 18), or None if Lambda >= 1."""
        if self.Lam >= 1.0:
            return None
        d = math.sqrt((1.0 - self.Lam) / 3.0)
        return 1.0 - d, 1.0 + d

    def V_fold(self):
        """Smallest V at which U(.; V) has an inverted minimum: c V = Feq(X_plus; Lambda)."""
        t = self.x_turning()
        return None if t is None else float(feq(t[1], self.Lam) / self.c)

    # ---- hold and release ------------------------------------------------------------------------------------
    @staticmethod
    def V_after_hold(Xind: float, Tind: float) -> float:
        """Dashpot strain after holding X = Xind from rest for Tind (V(-Tind) = 0, dV/dT = X - V)."""
        return Xind * (1.0 - math.exp(-Tind))

    def F_ind(self, Xind: float, Tind: float) -> float:
        """Indenter force just before release, from the energy: dU/dX at (Xind, V0)."""
        return float(self.force(Xind, self.V_after_hold(Xind, Tind)))

    def F_ind_paper(self, Xind: float, Tind: float) -> float:
        """The paper's Eq. (7): Feq(Xind; lambda_eff(0)) with lambda_eff(0) = lambda (1 + beta e^-Tind/(1-beta))."""
        lam_eff = self.lam * (1.0 + self.beta / (1.0 - self.beta) * math.exp(-Tind))
        return float(feq(Xind, lam_eff))


# ---- criteria for "the truss stays inverted after release" ------------------------------------------------------

def tcrit_naive(lam, beta):
    """The paper's Eq. (6): effectively bistable at release, lambda_eff(0) < lambda_fold."""
    if lam <= (1 - beta) * LAMBDA_FOLD:
        return 0.0
    if lam >= LAMBDA_FOLD:
        return math.inf
    return math.log(beta * lam / ((1.0 - beta) * (LAMBDA_FOLD - lam)))


def tcrit_eq21(lam, beta, Xind):
    """The paper's Eq. (21) (1 <= Xind < Xfold): Find < 0."""
    f = feq(Xind, lam)
    if f >= 0:
        return math.inf
    arg = -beta * lam * Xind / ((1.0 - beta) * f)
    return max(0.0, math.log(arg))


def x_star(lam, beta, Xind):
    """The paper's X* (p. 21 and Appendix C): the saddle reached by the orbit that starts at (Xind, 0)."""
    Lam = lam / (1.0 - beta)
    disc = 1.0 - Lam - (Xind - 1.0) ** 2 / 3.0
    if disc < 0:
        return math.nan
    return -(Xind - 4.0) / 3.0 + math.sqrt(6.0) / 3.0 * math.sqrt(disc)


def tcrit_eq22(lam, beta, Xind):
    """The paper's Eq. (22) / (C.4) (Xfold <= Xind <= 2)."""
    xs = x_star(lam, beta, Xind)
    if not np.isfinite(xs):
        return math.nan
    den = beta * lam * Xind - (1.0 - beta) * feq(xs, lam / (1.0 - beta))
    if den <= 0:
        return math.inf
    return max(0.0, math.log(beta * lam * Xind / den))


def tcrit_from_V(Vc, Xind):
    """Hold time that brings V to Vc: Xind (1 - e^-T) = Vc."""
    if Vc is None or (not np.isfinite(Vc) and Vc != math.inf):
        return math.nan
    if Vc == math.inf:
        return math.inf          # no hold is long enough
    if Vc <= 0:
        return 0.0
    if Vc >= Xind:
        return math.inf
    return -math.log(1.0 - Vc / Xind)


def _bisect_V(pred, lo, hi, iters=80):
    """Smallest V in [lo, hi] with pred(V) True, assuming pred is monotone (False then True)."""
    if pred(lo):
        return lo
    if not pred(hi):
        return math.inf
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def landscape_criteria(tr: Truss, Xind: float):
    """Critical hold times from the frozen landscape at release (V0 = Xind (1 - e^-Tind)).

    exists : the inverted minimum of U(.; V0) exists (the paper's condition C.5)
    basin  : it exists and the release point Xind lies on its side of the saddle (a release with strong damping
             would stay)
    energy : it exists, Xind is on its side, and U(Xind; V0) is below the saddle energy (an undamped release stays:
             energy conservation on the frozen landscape; the paper's Eqs. 21-22)
    """
    def exists(V):
        return tr.wells(V)[2] is not None

    def basin(V):
        nat, sad, inv = tr.wells(V)
        return inv is not None and (sad is None or Xind > sad["X"])

    def energy(V):
        nat, sad, inv = tr.wells(V)
        if inv is None:
            return False
        if sad is None:
            return True
        # between the saddle and the inverted minimum U falls monotonically, so the energy is below the saddle's
        # without comparing two nearly equal numbers (near the saddle they differ by O(distance^2), below round-off)
        return Xind > sad["X"] and (Xind <= inv["X"] or tr.energy(Xind, V) < sad["U"])

    out = {}
    for name, pred in (("exists", exists), ("basin", basin), ("energy", energy)):
        Vc = _bisect_V(pred, 0.0, Xind * (1.0 - 1e-12))
        out[name] = tcrit_from_V(Vc, Xind)
    return out


# ---- dynamics ---------------------------------------------------------------------------------------------------

def release_energy_form(tr: Truss, Xind, Tind, T_end, rtol=1e-10, atol=1e-10, dense=False, max_step=np.inf):
    """Integrate the release in the energy form: X' = W, De^-2 W' = -dU/dX, V' = X - V (DOP853).

    Starts from X = Xind, W = 0, V = V0 at T = 0; stops at the first crossing of X = 0 (the paper's T_snap).
    """
    V0 = tr.V_after_hold(Xind, Tind)
    De2 = tr.De ** 2

    def rhs(t, y):
        X, W, V = y
        return [W, -De2 * tr.force(X, V), X - V]

    def cross(t, y):
        return y[0]
    cross.terminal, cross.direction = True, -1
    sol = solve_ivp(rhs, (0.0, T_end), [Xind, 0.0, V0], method="DOP853", rtol=rtol, atol=atol,
                    events=cross, dense_output=dense, max_step=max_step)
    t_snap = float(sol.t_events[0][0]) if sol.t_events[0].size else math.inf
    return sol, t_snap


def release_paper_form(tr: Truss, Xind, Tind, T_end, rtol=1e-10, atol=1e-10, dense=False):
    """Integrate the paper's Eq. (8) as printed, with the initial conditions (9) (DOP853).

    De^-2 (X''' + X'') + Feq'(X; Lambda) X' + Feq(X; lambda) = 0;  X = Xind, X' = 0, De^-2 X'' = -Find.
    An independent transcription used to check the energy form.
    """
    De2 = tr.De ** 2
    Find = tr.F_ind_paper(Xind, Tind)

    def rhs(t, y):
        X, X1, X2 = y
        return [X1, X2, -X2 - De2 * (dfeq(X, tr.Lam) * X1 + feq(X, tr.lam))]

    def cross(t, y):
        return y[0]
    cross.terminal, cross.direction = True, -1
    sol = solve_ivp(rhs, (0.0, T_end), [Xind, 0.0, -De2 * Find], method="DOP853", rtol=rtol, atol=atol,
                    events=cross, dense_output=dense)
    t_snap = float(sol.t_events[0][0]) if sol.t_events[0].size else math.inf
    return sol, t_snap


def first_crossing_rk4(lam, beta, De, Xind, Tind, T_end, h=0.02, first_excursion=False):
    """Vectorised fixed-step RK4 of the energy form for many (lam, Tind) at once.

    lam, Tind: arrays of the same shape. Step dt = h / De (h = 0.02 resolves the fastest elastic period, about
    2 pi / (De sqrt(12)), with some 90 steps). Returns the first time X crosses 0 (linear interpolation between
    steps), inf where it does not cross before T_end. With first_excursion=True a trajectory is stopped (inf) at its
    first minimum of X (velocity from negative to positive): a crossing then counts only if it happens during the
    first fast excursion after release, i.e. an immediate snap over the saddle of the frozen landscape.
    """
    lam = np.asarray(lam, float)
    Tind = np.asarray(Tind, float) * np.ones_like(lam)
    Lam = lam / (1 - beta)
    c = lam * beta / (1 - beta)
    X = np.full(lam.shape, float(Xind))
    W = np.zeros_like(X)
    V = Xind * (1.0 - np.exp(-Tind))
    De2 = De * De
    dt = h / De
    n = int(math.ceil(T_end / dt))
    tsnap = np.full(lam.shape, np.inf)
    active = np.ones(lam.shape, bool)

    def f(X, W, V, Lam, c):
        return W, -De2 * (X * (X - 1) * (X - 2) + Lam * X - c * V), X - V

    for i in range(n):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        x, w, v, L_, c_ = X[idx], W[idx], V[idx], Lam[idx], c[idx]
        k1 = f(x, w, v, L_, c_)
        k2 = f(x + 0.5 * dt * k1[0], w + 0.5 * dt * k1[1], v + 0.5 * dt * k1[2], L_, c_)
        k3 = f(x + 0.5 * dt * k2[0], w + 0.5 * dt * k2[1], v + 0.5 * dt * k2[2], L_, c_)
        k4 = f(x + dt * k3[0], w + dt * k3[1], v + dt * k3[2], L_, c_)
        xn = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        wn = w + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        W[idx] = wn
        V[idx] = v + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        hit = xn < 0.0
        if np.any(hit):
            j = idx[hit]
            tsnap[j] = i * dt + dt * x[hit] / (x[hit] - xn[hit])
            active[j] = False
        if first_excursion:
            turned = (w < 0.0) & (wn >= 0.0) & ~hit
            active[idx[turned]] = False
        X[idx] = xn
    return tsnap


def boundary_full_ode(lams, beta, De, Xind, T_imm=5.0, T_hi=10.0, iters=16, h=0.02):
    """For each lambda, the smallest hold time after which the release is not an immediate snap (full ODE).

    Immediate means X crosses 0 during the first fast excursion after release (before the first minimum of X; see
    first_crossing_rk4), with T_imm only as a cap on the integration time. Bisection in Tind on [0, T_hi], all
    lambdas at once. Returns an array; nan where every Tind <= T_hi gives an immediate snap, 0 where none does.
    """
    lams = np.asarray(lams, float)
    lo = np.zeros_like(lams)
    hi = np.full_like(lams, T_hi)
    imm_hi = np.isfinite(first_crossing_rk4(lams, beta, De, Xind, hi, T_imm, h, True))
    imm_lo = np.isfinite(first_crossing_rk4(lams, beta, De, Xind, lo, T_imm, h, True))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        imm = np.isfinite(first_crossing_rk4(lams, beta, De, Xind, mid, T_imm, h, True))
        lo = np.where(imm, mid, lo)
        hi = np.where(imm, hi, mid)
    out = 0.5 * (lo + hi)
    out[imm_hi] = np.nan
    out[~imm_lo] = 0.0
    return out


# ---- the slow phase: the frozen landscape drifting ---------------------------------------------------------------

def creep_time_to_fold(tr: Truss, X0: float):
    """Time for the inverted minimum to reach the fold of the frozen landscape, from X(0+) = X0.

    In the slow phase the truss sits at the inverted minimum of U(.; V) while V creeps (dV/dT = X - V). Along the
    minimum c dV = Feq'(X; Lambda) dX and c (X - V) = -Feq(X; lambda), so dX/dT = -Feq(X; lambda)/Feq'(X; Lambda)
    (the paper's Eq. 20). The time from X0 down to X_plus, where the minimum meets the saddle and disappears, is
    the integral of Feq'(X; Lambda)/Feq(X; lambda) dX: finite, with no singularity (the integrand is zero at X_plus).
    Returns inf if the relaxed truss is bistable (the minimum never disappears).
    """
    t = tr.x_turning()
    if t is None or tr.lam <= LAMBDA_FOLD:
        return math.inf
    Xp = t[1]
    if X0 <= Xp:
        return 0.0
    pts = [X_FOLD] if Xp < X_FOLD < X0 else None
    val, err = quad(lambda x: dfeq(x, tr.Lam) / feq(x, tr.lam), Xp, X0, points=pts, limit=400,
                    epsabs=1e-12, epsrel=1e-11)
    return float(val)


def tsnap_eq27(eps, beta, Tind):
    """The paper's Eq. (27) (Xind = Xfold), leading order."""
    chi0 = 6 * (1 - beta) / beta * math.sqrt(eps) + 1.5 / math.sqrt(eps) * math.exp(-Tind)
    return (math.pi * beta / (12 * (1 - beta)) / math.sqrt(eps)
            - beta / (6 * (1 - beta)) / math.sqrt(eps) * math.atan(chi0))


def tsnap_E1(eps, beta):
    """The paper's Eq. (E.1), leading order (Xind - Xfold >> eps^(1/2))."""
    return math.pi * beta / (6 * (1 - beta)) / math.sqrt(eps)
