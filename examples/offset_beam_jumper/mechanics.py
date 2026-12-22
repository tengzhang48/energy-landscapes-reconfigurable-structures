"""Unloaded landscape, phase boundary, and unilateral probe equilibria."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq, root
from scipy.special import ellipe, ellipk
from scipy.sparse import csr_matrix

from reconfig.arclength import follow_sparse, locate_on_curve
from elastica import ENERGY, FORCE, S, STRESS, Elastica

MM = 1000 * S
MJ = 1000 * ENERGY


def elliptic_chord(alpha):
    m = np.sin(alpha / 2)**2
    return 2 * ellipe(m) / ellipk(m) - 1


def exact_well(target):
    """A full pendulum period has equal endpoint tangents and chord parallel to force."""
    chord = np.linalg.norm(target)
    alpha = brentq(lambda alpha: elliptic_chord(alpha) - chord, 0, 2.3)
    P = (4 * ellipk(np.sin(alpha / 2)**2))**2
    return dict(alpha=alpha, energy_mJ=MJ * P * (chord - np.cos(alpha)),
                stress_MPa=1e-6 * STRESS * np.sqrt(2 * P * (1 - np.cos(alpha))))


def exact_boundary(h):
    """At merger the full-period solution starts and ends at a turning angle."""
    alpha = brentq(lambda alpha: elliptic_chord(alpha)*np.cos(alpha) - (1-h), 0, np.pi/2)
    return elliptic_chord(alpha) * np.sin(alpha)


def topology(model, h):
    """Find first-mode pitchfork from the odd-harmonic branch's stiffness crossing."""
    expected = exact_boundary(h)
    seed = np.zeros(model.n)
    seed[0] = -2 * np.arctan2(expected, 1-h)
    # At and around the bifurcation the midpoint-symmetric stationary branch is
    # regular in the odd sine subspace. Its even-sine stiffness crosses zero.
    odd = np.r_[np.arange(0, model.n, 2), model.n, model.n + 1]
    even = np.arange(1, model.n, 2)
    restricted = model.free_root(seed, [1-h, -expected])[odd]

    def calc(v):
        def full(x):
            z = np.zeros(model.n+2)
            z[odd] = x
            return z
        target = [1-h, -v]
        sol = root(lambda x: model.free(full(x), target)[odd], restricted,
                   jac=lambda x: model.free_jac(full(x))[np.ix_(odd, odd)], tol=1e-11)
        z = full(sol.x)
        if np.max(np.abs(model.free(z, target))) > 1e-8:
            raise RuntimeError(f"Phase boundary restricted equilibrium failed at {h=}, {v=}")
        H = model.free_jac(z)[np.ix_(even, even)]
        return np.linalg.eigvalsh(H)[0], z

    radius = min(.015, .3*(np.sqrt(1-(1-h)**2)-expected))
    v = brentq(lambda v: calc(v)[0], expected-radius, expected+radius, xtol=1e-12)
    eigen, z = calc(v)
    return dict(h=h, exact=expected, numerical=v, eigenvalue=eigen,
                endpoint_curvature=float(model.curvature(z[:model.n], 0)),
                stiffness_below=calc(v-radius/2)[0], stiffness_above=calc(v+radius/2)[0])


def solve_states(model, v):
    n = model.n
    target = np.array([0.6, -v])
    rng = np.random.default_rng(17)
    states = {}
    for name, mode in [('down', -2), ('up', 2), ('left_pass', -1), ('right_pass', 1)]:
        calls = model.root_residual_evaluations
        best = None
        seed_success = 0
        for attempt in range(5):
            seed = np.zeros(n)
            seed[0] = -2.3 * v
            if abs(mode) == 1:
                seed[0] += .65 * np.sign(mode)
                seed[2] -= 1.1 * np.sign(mode)
            else:
                seed[1] = np.sign(mode)*np.sqrt(max(1.7 - 5*v*v, .2))
            if attempt > 0:
                seed[:5] += rng.normal(scale=.075, size=5)
            try:
                result = model.free_root(seed, target)
            except RuntimeError:
                continue
            id_ok = result[1] * mode > .1 if abs(mode) == 2 else (
                abs(result[1]) < 1e-7 and result[2] * mode < -.1)
            if id_ok:
                best = result
                seed_success += 1
        if best is None:
            raise RuntimeError(f"No {name} state found at v/S={v}")
        a = best[:n]
        eig = model.free_modes(best)[0]
        states[name] = dict(z=best, energy_mJ=MJ*model.energy(a), index=int(np.count_nonzero(eig < 0)),
                            first_eigenvalue=float(eig[0]), successful_seeds=seed_success,
                            root_calls=model.root_residual_evaluations-calls,
                            stress_MPa=recovered_stress(model,best),
                differentiated_stress_MPa=1e-6*STRESS*max(abs(model.curvature(a, np.linspace(0, 1, 1201)))))
    return states


def roots_on_curve(curve, residual, jacobian, scale, signal):
    values = np.array([signal(z, t) for z, t in zip(curve.z, curve.t)])
    starts = np.flatnonzero(values[:-1]*values[1:] < 0)
    found = []
    for i in starts:
        t0 = curve.t[i] / scale
        h = t0 @ ((curve.z[i+1] - curve.z[i]) / scale)
        z, t, neval = locate_on_curve(residual, jacobian, curve.z[i], curve.t[i], h,
                                     signal, scale=scale, rtol=1e-9)
        found.append((int(i), z, t, neval))
    return found


def probe_work(points, tangents, scale):
    """Integrate F dD along each local pseudo-arclength interval.

    Each segment uses the two exact equilibrium tangents. The projected length
    is the continuation coordinate used by the corrector. Three Gauss points
    integrate the product of cubic force and quadratic stroke derivative.
    """
    scaled = tangents / scale
    h = np.einsum('ij,ij->i', scaled[:-1], np.diff(points/scale,axis=0))
    orientation = np.einsum('ij,ij->i', scaled[:-1], scaled[1:])
    units = [-FORCE, MM]
    coord = points[:,[-3,-1]] * units
    dcoord = tangents[:,[-3,-1]] * units
    spline = CubicHermiteSpline([0,1], np.stack([coord[:-1],coord[1:]]),
                               np.stack([h[:,None]*dcoord[:-1],
                                         (h/orientation)[:,None]*dcoord[1:]]))
    q, w = np.polynomial.legendre.leggauss(3)
    q = (q+1)/2
    return float((w/2) @ np.sum(spline(q)[...,0]*spline(q,nu=1)[...,1],axis=1))


def probe_curve(model, v, xp, down, *, step=.02, max_step=.035, start=None, start_dir=None):
    """Follow active contact through folds to the first zero compressive force."""
    n = model.n
    target = [0.6, -v]
    y0, s0 = model.crossings(down[:n], xp)[0]
    z0 = np.r_[down, 0., 0., s0, y0]
    d0 = np.zeros(n+6)
    d0[-1] = 1.
    if start is not None:
        z0, d0 = start, start_dir
    scale = np.r_[np.ones(n), 250., 250., 250., 250., .4, .4]
    def residual(z):
        return model.contact(z, target, xp)

    def jacobian(z):
        return csr_matrix(model.contact_jac(z))

    def stop(z, t):
        return z[-3] > 1e-7 or not 0 < z[-2] < 1

    c = follow_sparse(residual, jacobian, z0, d0, scale=scale, ds=step, ds_max=max_step,
                      max_steps=1500, stop=stop)
    if not c.converged:
        raise RuntimeError(c.message)
    return c, y0, residual, jacobian, scale


def recovered_stress(model, z, contact=False):
    """Integrate moment balance and enforce zero net angle change."""
    n = model.n
    a, lam = z[:n], z[n:n+2]
    s = np.linspace(0, 1, 301)
    if contact:
        s = np.sort(np.r_[s, z[-2]])
    xy = model.points(a,s)
    k = np.c_[-xy[:,1],xy[:,0]] @ lam
    if contact:
        tip = model.point(a,z[-2])
        cuts = np.where((s<z[-2])[:,None],xy,tip)
        k += np.c_[-cuts[:,1],cuts[:,0]] @ z[n+2:n+4]
    k -= trapezoid(k,s)
    return float(1e-6 * STRESS * max(abs(k)))


def pack_event(model, z, y0):
    a = z[:model.n]
    eig_F = model.contact_modes(z, False)[0]
    eig_D = model.contact_modes(z, True)[0]
    return dict(z=z, D_mm=float((z[-1]-y0)*MM), F_N=float(-z[-3]*FORCE),
                energy_mJ=model.energy(a)*MJ,
                force_index=int(np.count_nonzero(eig_F < -1e-7)),
                displacement_index=int(np.count_nonzero(eig_D < -1e-7)),
                force_eigenvalue=float(eig_F[0]), displacement_eigenvalue=float(eig_D[0]),
                stress_MPa=recovered_stress(model,z,contact=True),
                differentiated_stress_MPa=1e-6*STRESS*max(abs(model.curvature(a, np.linspace(0, 1, 1201)))))


def analyze_probe(model, v, xp, states, *, step=.02, max_step=.035):
    c, y0, R, J, scale = probe_curve(model, v, xp, states['down']['z'],
                                    step=step, max_step=max_step)
    peaks = roots_on_curve(c, R, J, scale, lambda z, t: -t[-3])
    turns = roots_on_curve(c, R, J, scale, lambda z, t: t[-1])
    sep = roots_on_curve(c, R, J, scale, lambda z, t: z[-3])
    D = (c.z[:, -1] - y0) * MM
    F = -c.z[:, -3] * FORCE
    eigen_D = np.array([model.contact_modes(z, True)[0][0] for z in c.z])
    eigen_F = np.array([model.contact_modes(z, False)[0][0] for z in c.z])
    analysis = dict(xp=xp, D_mm=D, F_N=F, force_eigenvalue=eigen_F,
                    displacement_eigenvalue=eigen_D, z=c.z, y0=y0,
                    solver_calls=[c.n_residual, c.n_jacobian], stop=c.message)
    if not peaks or not sep:
        raise RuntimeError(f"Continuation misses expected peak or separation at {v=}, {xp=}")
    peaks = [p for p in peaks if p[1][-3] < -1e-7]
    for name, events in [('peak', peaks), ('fold', turns), ('separation', sep)]:
        if events:
            i, z, t, calls = events[0]
            analysis[name] = pack_event(model, z, y0)
            analysis[name]['row_before'] = i
            analysis[name]['root_calls'] = calls
            analysis[name]['work_mJ'] = probe_work(np.vstack([c.z[:i+1],z]),
                                                   np.vstack([c.t[:i+1],t]),scale)
            analysis[name]['trapezoid_work_mJ'] = float(trapezoid(np.r_[F[:i+1],-z[-3]*FORCE],
                                                                np.r_[D[:i+1],(z[-1]-y0)*MM]))
    if xp == .3 and v == 0:
        return analyze_center(model, analysis, v, c, R, J, scale)
    if not turns:
        raise RuntimeError(f"No displacement fold at {v=}, {xp=}")
    stop = analysis['fold']['row_before']
    samples = c.z[:stop+1]
    gaps = []
    for z in [*samples, analysis['fold']['z']]:
        crossings = model.crossings(z[:model.n], xp)
        gaps.extend(y-z[-1] for y, _ in crossings)
    analysis['min_gap_mm'] = float(min(gaps)*MM)
    analysis['min_contact_cosine'] = float(min(np.cos(model.basis(z[-2]) @ z[:model.n]) for z in samples))
    analysis['distances'] = {
        k: dict(fold=float(np.linalg.norm(analysis['fold']['z'][:model.n]-state['z'][:model.n])),
                separation=float(np.linalg.norm(analysis['separation']['z'][:model.n]-state['z'][:model.n])))
        for k, state in states.items()
    }
    for name in ('peak', 'fold', 'separation'):
        analysis[name]['stored_increase_mJ'] = analysis[name]['energy_mJ']-states['down']['energy_mJ']
    return analysis


def analyze_center(model, analysis, v, curve, residual, jacobian, scale):
    """Locate first center-loading pitchfork and branch-switch on its soft mode."""
    n = model.n
    eig = analysis['displacement_eigenvalue']
    switches = np.flatnonzero((eig[:-1] > 0) & (eig[1:] < 0))
    if len(switches) == 0:
        raise RuntimeError("No center-probe symmetry breaking found")
    i = switches[0]
    y0 = analysis['y0']
    # Fix exact reflection symmetry during the scalar localization of eigenvalue zero.
    keep = np.r_[np.arange(1, n, 2), n, n+3]
    eq = np.r_[np.arange(1, n, 2), n, n+3]

    def center_state(yp):
        def full(w):
            z = np.zeros(n+6)
            z[keep] = w
            z[n+1] = -z[n+3] / 2
            z[-2:] = [.5, yp]
            return z

        sol = root(lambda w: residual(full(w))[eq], curve.z[i, keep], tol=1e-11)
        z = full(sol.x)
        if max(abs(residual(z))) > 1e-8:
            raise RuntimeError("Center symmetry branch localization failed")
        return z

    def ev(yp):
        return model.contact_modes(center_state(yp), True)[0][0]

    yp = brentq(ev, curve.z[i,-1], curve.z[i+1,-1], xtol=1e-12)
    z0 = center_state(yp)
    analysis['bifurcation'] = pack_event(model, z0, y0)
    zero = model.contact_modes(z0, True)[1][:,0]
    direction = np.zeros(n+6)
    direction[:n] = zero[:n]
    direction[-2] = zero[-1]

    def switch(z, amplitude):
        return np.r_[residual(z), direction @ (z-z0) - amplitude]

    def switch_jac(z):
        return np.vstack([jacobian(z).toarray(), direction])

    amplitude = .04
    sol = root(switch, z0 + amplitude*direction, args=(amplitude,), jac=lambda z, _: switch_jac(z), tol=1e-10)
    if max(abs(switch(sol.x, amplitude))) > 1e-8:
        raise RuntimeError("Could not switch from center symmetric branch")
    branch, _, R, J, scale = probe_curve(
        model, v, .3, curve.z[0,:n+2], start=sol.x, start_dir=direction,
    )
    analysis['broken_branch'] = dict(z=branch.z, D_mm=(branch.z[:,-1]-y0)*MM, F_N=-branch.z[:,-3]*FORCE,
                                     stop=branch.message, calls=[branch.n_residual, branch.n_jacobian])
    p = roots_on_curve(branch, R, J, scale, lambda z, t: -t[-3])
    f = roots_on_curve(branch, R, J, scale, lambda z, t: t[-1])
    if p:
        i, z, _, _ = p[0]
        event = pack_event(model, z, y0)
        event['type'] = 'minimum' if branch.t[i, -3] > 0 else 'maximum'
        analysis['broken_branch']['force_turn'] = event
    if f:
        analysis['broken_branch']['fold'] = pack_event(model, f[0][1], y0)
    return analysis


def future_gap(model, state, xp, y):
    gaps = [point-y for point, _ in model.crossings(state, xp)]
    return float(min(gaps, default=np.inf)*MM)


def probe_descent(model, fold, v, xp, overtravel_mm=.02):
    """Projected relaxation at fixed clamp positions and fixed raised point tip."""
    target = np.array([.6, -v])
    yp = fold['z'][-1] + overtravel_mm / MM
    start = fold['z'][:model.n]

    def gap(a):
        s = fold['z'][-2]
        for _ in range(15):
            x, y = model.point(a, s)
            if abs(x-xp) < 1e-11:
                break
            dy = np.cos(model.basis(s) @ a)
            s = np.clip(s - (x-xp)/dy, 0, 1)
        else:
            y, s = model.crossings(a, xp)[0]
        B = model.basis(s)
        t = B @ a
        J = model.integral(a, s).jac
        return y-yp, J[1] - np.tan(t)*J[0]

    def constrain(a):
        for _ in range(15):
            end = model.integral(a)
            g, jac = gap(a)
            J = end.jac
            r = end.point - target
            if g < 0:
                J, r = np.vstack([J, jac]), np.r_[r, g]
            if np.max(np.abs(r)) < 1e-11:
                return a
            Z = J / model.K
            a = a - Z.T @ np.linalg.solve(Z @ J.T, r)
        raise RuntimeError("Unilateral projection failed")

    a = constrain(start)
    path = [a]
    for _ in range(3000):
        J = model.integral(a).jac
        g, jac = gap(a)
        gradient = model.K * a

        def direction(J):
            Z = J / model.K
            multiplier = np.linalg.solve(Z @ J.T, -Z @ gradient)
            return -(gradient + J.T @ multiplier) / model.K

        step = direction(J)
        if g < 1e-9 and jac @ step < 0:
            step = direction(np.vstack([J, jac]))
        if np.linalg.norm(step) < 1e-7:
            break
        alpha = .4
        while alpha > 1e-8:
            trial = constrain(a + alpha*step)
            if model.energy(trial) <= model.energy(a) + 1e-12:
                break
            alpha /= 2
        else:
            raise RuntimeError("No unilateral downhill step")
        a = trial
        path.append(a)
    else:
        raise RuntimeError("Unilateral descent did not converge")
    return np.asarray(path)
