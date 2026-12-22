"""Two-rod system of Figure 1 of the review: Equation 1 with the parameters of Supplementary Note 1.
Angle convention found by matching the three minima of Figure 1b (see probe_conventions.py):
left tip = L (cos t1, sin t1); right tip = (D - L cos t2, -L sin t2). Radians inside, degrees in output."""
import numpy as np

P0 = dict(k1=1.0, k2=1.0, k=50.0, D=1.0, L=0.4, t1s=0.0, t2s=np.pi / 2, ds=1.1)

def _geom(t1, t2, p):
    dx = p['D'] - p['L'] * np.cos(t2) - p['L'] * np.cos(t1)
    dy = -p['L'] * np.sin(t2) - p['L'] * np.sin(t1)
    return dx, dy, np.hypot(dx, dy)

def energy(t, p=P0):
    t1, t2 = t[0], t[1]
    dx, dy, d = _geom(t1, t2, p)
    return 0.5 * p['k1'] * (t1 - p['t1s']) ** 2 + 0.5 * p['k2'] * (t2 - p['t2s']) ** 2 + 0.5 * p['k'] * (d - p['ds']) ** 2

def grad(t, p=P0):
    t1, t2 = t[0], t[1]
    dx, dy, d = _geom(t1, t2, p)
    d1 = p['L'] * (dx * np.sin(t1) - dy * np.cos(t1)) / d
    d2 = p['L'] * (dx * np.sin(t2) - dy * np.cos(t2)) / d
    f = p['k'] * (d - p['ds'])
    return np.array([p['k1'] * (t1 - p['t1s']) + f * d1, p['k2'] * (t2 - p['t2s']) + f * d2])

def hess(t, p=P0, h=1e-6):
    t = np.asarray(t, float); H = np.zeros((2, 2))
    for i in range(2):
        e = np.zeros(2); e[i] = h
        H[:, i] = (grad(t + e, p) - grad(t - e, p)) / (2 * h)
    return 0.5 * (H + H.T)

def newton(t, p=P0, it=200):
    t = np.asarray(t, float)
    for _ in range(it):
        g = grad(t, p)
        if np.linalg.norm(g) < 1e-11: return t, True
        try: s = np.linalg.solve(hess(t, p), -g)
        except np.linalg.LinAlgError: return t, False
        n = np.linalg.norm(s)
        if n > 0.2: s *= 0.2 / n
        t = t + s
    return t, np.linalg.norm(grad(t, p)) < 1e-9

def stationary(p=P0, lo=-np.pi, hi=np.pi, n=31):
    pts = []
    for a in np.linspace(lo, hi, n):
        for b in np.linspace(lo, hi, n):
            t, ok = newton([a, b], p)
            if ok and lo <= t[0] <= hi and lo <= t[1] <= hi and not any(np.linalg.norm(t - q) < 1e-5 for q in pts):
                pts.append(t)
    out = []
    for t in pts:
        w = np.linalg.eigvalsh(hess(t, p))
        out.append(dict(t=t, E=float(energy(t, p)), index=int((w < 0).sum()), eig=w))
    return sorted(out, key=lambda s: (s['index'], s['E']))

def descend(t0, p=P0, step=2e-3, nmax=20000):
    """steepest-descent path (Euclidean metric in the two angles) from t0 to a minimum"""
    t = np.asarray(t0, float).copy(); path = [t.copy()]
    for _ in range(nmax):
        g = grad(t, p); n = np.linalg.norm(g)
        if n < 1e-9: break
        if n < 0.05 and np.all(np.linalg.eigvalsh(hess(t, p)) > 0):   # close to the minimum: finish with Newton
            t, _ = newton(t, p); path.append(t.copy()); break
        t = t - step * g / n; path.append(t.copy())
    return np.array(path)

def mep(ts, p=P0, eps=3e-3):
    w, v = np.linalg.eigh(hess(ts, p)); u = v[:, 0]
    return descend(ts + eps * u, p), descend(ts - eps * u, p)

def driven(t0, drive, direction, p=P0, dth=np.radians(0.05), span=np.radians(300)):
    """quasi-static driving of one arm (index `drive`); the other arm stays on its branch of constrained equilibria.
    Stops when the torque on the driven arm returns to zero, or when the free arm loses stability.
    Returns path, torque on the driven arm, work, reason."""
    t = np.asarray(t0, float).copy(); free = 1 - drive
    path = [t.copy()]; tau = [grad(t, p)[drive]]; reason = 'span'
    for i in range(int(span / dth)):
        t[drive] += direction * dth
        ok = False
        for _ in range(50):                                           # Newton on the free angle
            g = grad(t, p)[free]; c = hess(t, p)[free, free]
            if abs(g) < 1e-11: ok = True; break
            if c <= 0: break
            t[free] -= np.clip(g / c, -0.05, 0.05)
        if not ok or hess(t, p)[free, free] <= 1e-6:
            reason = 'free arm loses stability'; break
        path.append(t.copy()); tau.append(grad(t, p)[drive])
        if i > 5 and tau[-1] * tau[5] < 0:
            reason = 'torque returned to zero'; break
    path = np.array(path); tau = np.array(tau)
    work = np.concatenate([[0.0], np.cumsum(0.5 * (tau[1:] + tau[:-1]) * direction * dth)])
    return path, tau, work, reason
