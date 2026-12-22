"""The rod's two-lobed branch leaving the eight-fold shape at 110 deg, followed upwards: does it fold?"""
import time
from common import RESULTS, dump, log
import rod_pitchfork_a413 as P
from rod import *

rod = P.rod
Rz, z = None, None
R = P.states[109.0]
R = P.sym_state(R, 110.037)
_, v = P.pair(R, 110.037)
Rb, lam, phi, _ = P.switched(R, 110.037, v, 0.1 * P.rms)
Ra, lama, phia, _ = P.switched(R, 110.037, v, 0.08 * P.rms)
old = ((np.zeros(3 * rod.n), np.zeros(3), 1.0))
t = rod.tangent(lam, Rb, phi, old)
rows, h, t0, Rs, fold = [], 0.05, time.time(), R, None
R = Rb


def rec(R, lam, phi, t):
    global Rs
    eig, index, _ = rod.modes(R, lam, phi, nev=2)
    Rs = P.sym_state(Rs, np.rad2deg(phi))
    s = rod.symmetries(R, phi)
    return dict(phi=float(np.rad2deg(phi)), E=rod.energy(R, phi), E_minus_Esym=rod.energy(R, phi) - rod.energy(Rs, phi),
                index=index, t_phi=float(t[2]), amp45=s["rot 45"], low={k: v[0] for k, v in eig.items()},
                group=[k for k, v in s.items() if v < 1e-6])


rows.append(rec(R, lam, phi, t))
while len(rows) < 60 and time.time() - t0 < 150:
    sol = rod.correct(lam, R, phi, t, h)
    if sol is None:
        h *= 0.5
        if h < 1e-5:
            break
        continue
    tn = rod.tangent(sol[0], sol[1], sol[2], t)
    if fold is None and tn[2] < 0 < t[2]:          # secant on t_phi along the step from the previous point
        a, fa, b, fb = 0.0, t[2], h, tn[2]
        for _ in range(12):
            s_ = b - fb * (b - a) / (fb - fa)
            q = rod.correct(lam, R, phi, t, s_)
            tq = rod.tangent(q[0], q[1], q[2], t)
            if tq[2] > 0:
                a, fa = s_, tq[2]
            else:
                b, fb = s_, tq[2]
            if abs(tq[2]) < 1e-7:
                break
        fold = rec(q[1], q[0], q[2], tq)
        log(f"FOLD at phi {fold['phi']:.4f} deg: E {fold['E']:.4f}, low { {k: float(f'{v:.3e}') for k, v in fold['low'].items()} }")
    lam, R, phi, its = sol
    t = tn
    rows.append(rec(R, lam, phi, t))
    r = rows[-1]
    if len(rows) % 6 == 0 or r["index"] != rows[-2]["index"] or r["t_phi"] * rows[-2]["t_phi"] < 0:
        log(f"{len(rows):3d} phi {r['phi']:8.3f} E {r['E']:8.3f} E-E_sym {r['E_minus_Esym']:+.2e} index {r['index']} "
            f"t_phi {r['t_phi']:+.3f} amp45 {r['amp45']:.3f} low { {k: round(v, 4) for k, v in r['low'].items()} } h {h:.3g}")
    if its <= 2:
        h = min(1.6 * h, 0.12)
    if r["phi"] > 132 or (fold is not None and r["phi"] < fold["phi"] - 1.0):
        break
log(f"end: phi {rows[-1]['phi']:.3f}, index {rows[-1]['index']}, group {rows[-1]['group']}")
dump(f"rod_above110_m{rod.m}_a413.json", dict(fold=fold, rows=rows))
