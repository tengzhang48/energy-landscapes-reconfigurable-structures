"""The rod's unstable branches against the grey dashed line of the paper's Fig. S4: the returning (transition) branch
below the fold, and the eight-fold shape above 110 deg."""
import time
from common import dump, log
import rod_pitchfork as P
from rod import *

rod = P.rod
out = dict(paper_read=dict(dashed={60: 36.7, 70: 32.4, 80: 30.55, 90: 31.4}, dashed_at_160=95, dashed_at_0=108))
R = P.states[114.0]
E8 = {}
for deg in (118.0, 124.0, 130.0, 137.0, 145.0, 152.0, 160.0):
    R = P.sym_state(R, deg)
    E8[deg] = rod.energy(R, np.deg2rad(deg))
log("eight-fold shape above the end: " + ", ".join(f"{d:g}: {e:.2f}" for d, e in E8.items()))
R = P.sym_state(P.states[109.0], P.crossings[-1][0])
_, v = P.pair(R, P.crossings[-1][0])
R, lam, phi, _ = P.switched(R, P.crossings[-1][0], v, 0.1 * P.rms)
t = rod.tangent(lam, R, phi, (np.zeros(3 * rod.n), np.zeros(3), 1.0))
h, path, t0, turned = 0.05, [(np.rad2deg(phi), rod.energy(R, phi))], time.time(), False
while time.time() - t0 < 80:
    sol = rod.correct(lam, R, phi, t, h)
    if sol is None:
        h *= 0.5
        continue
    lam, R, phi, its = sol
    t = rod.tangent(lam, R, phi, t)
    turned = turned or t[2] < 0
    path.append((np.rad2deg(phi), rod.energy(R, phi)))
    if its <= 2:
        h = min(1.6 * h, 0.25)
    if turned and np.rad2deg(phi) < 59:
        break
i = int(np.argmax([p for p, _ in path]))
back = np.array(path[i:])[::-1]
out["returning_E"] = {d: float(np.interp(d, back[:, 0], back[:, 1])) for d in (60, 70, 80, 90, 100, 110) if d >= back[0, 0]}
out["eight_fold_E_above"] = E8
log("returning branch: " + ", ".join(f"{d}: {e:.2f}" for d, e in out["returning_E"].items()) + f" (reached {back[0, 0]:.1f} deg)")
k = int(np.argmax([p for p, _ in path]))
up = np.array(path[: k + 1])
for d in (110.0, 111.0, 112.0):
    # below the first point of the two-lobed path its energy is that of the eight-fold shape (to within 1e-4)
    E_open = rod.energy(P.sym_state(P.states[109.0], d), np.deg2rad(d)) if d < up[0, 0] else np.interp(d, up[:, 0], up[:, 1])
    log(f"barrier at {d:g} deg: {np.interp(d, back[:, 0], back[:, 1]) - E_open:.3f} (E open {E_open:.2f})")
dump(f"rod_dashed_m{rod.m}.json", out)
