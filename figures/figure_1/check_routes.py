"""Each arm rotation of Figure 1d, done step by step: one arm is turned, the other relaxes, then both are released."""
import numpy as np, tworod as R
d = np.degrees; S = [s for s in R.stationary() if s["index"] == 0]; M = {"M%d" % (i + 1): s["t"] for i, s in enumerate(S[:3])}
end = lambda t: next((k for k, m in M.items() if np.linalg.norm(R.descend(t, step=4e-3)[-1] - m) < 1e-2), "elsewhere")
def turn(t, arm, to, step=.1):
    """quasi-static: the free arm follows its own steepest descent at every step"""
    t = np.array(t, float); f = 1 - arm; path = [t.copy()]; h = np.sign(np.radians(to) - t[arm]) * np.radians(step)
    while (np.radians(to) - t[arm]) * h > 0:
        t[arm] += h
        for _ in range(4000):
            g = R.grad(t)[f]
            if abs(g) < 1e-7: break
            c = R.hess(t)[f, f]; t[f] -= np.clip(g / c, -.02, .02) if c > .05 else np.clip(.01 * g, -.02, .02)
        path.append(t.copy())
    return t, path
L, Rr = 0, 1
def scan(m, arm, to):
    out = []; t = M[m]
    a0 = d(t[arm]); 
    for a in np.linspace(a0, to, 25)[1:]:
        t, _ = turn(t, arm, a); e = end(t)
        if not out or out[-1][1] != e: out.append((round(float(a)), e))
    return out
print("M1, left arm clockwise :", scan("M1", L, -120)); print("M2, right arm clockwise:", scan("M2", Rr, -120)); print("M2, right arm anticlockwise:", scan("M2", Rr, 175))
print("M1, right arm clockwise only:", scan("M1", Rr, -178))
for hold in (-90, -110, -119, -130, -150):
    t, _ = turn(M["M1"], Rr, hold); o = []
    for a in np.arange(d(t[0]) - 5, -120, -5):
        t, _ = turn_hold = (np.array([np.radians(a), np.radians(hold)]), None); e = end(t)
        if not o or o[-1][1] != e: o.append((round(float(a)), e))
    print("M1, right arm clockwise to", hold, "then left arm clockwise with the right arm held:", o)
