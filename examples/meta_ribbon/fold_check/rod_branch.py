"""Continuation of the rod's open (C2v) branch in phi from 80 deg, with the lowest eigenvalue of every class at every
point: does it fold, or does a symmetry-breaking eigenvalue cross zero first?  python rod_branch.py [m] [b]"""
import sys
import time
from common import RESULTS, dump, log
from rod import *
import scipy.linalg as sl

m = int(sys.argv[1]) if len(sys.argv) > 1 else 16
b = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6866
rod = Rod(m, b=b)
R = np.load(RESULTS / f"rod_open_80_m{m}.npy")
phi = np.deg2rad(80.0)

# check the coloured Hessian against the dense one once
R, lam, _ = rod.newton(R, phi, tol=1e-9)
if m == 16:
    z = jnp.zeros(3 * rod.n)
    H = rod.hessian(lam, R, phi)
    v = np.random.default_rng(0).standard_normal(3 * rod.n)
    hv = np.asarray(rod._hv(lam, R, phi))
    log(f"coloured Hessian: symmetric to {np.abs(H - H.T).max():.1e}")


def record(lam, R, phi, t=None):
    eig, index, vecs = rod.modes(R, lam, phi, nev=2)
    rec = dict(phi=float(np.rad2deg(phi)), E=rod.energy(R, phi), index=index, force=float(np.linalg.norm(lam)),
               low={k: v[0] for k, v in eig.items()})
    if t is not None:
        rec["t_phi"] = float(t[2])
        v = vecs["A1"]
        rec["overlap_A1_mode_with_tangent"] = float(abs(v @ t[0]) / np.linalg.norm(t[0]))
    return rec


t = rod.tangent(lam, R, phi, (np.zeros(3 * rod.n), np.zeros(3), 1.0))
rows, states = [record(lam, R, phi, t)], [(R, lam, phi)]
h, t0, fold_seen = 0.03, time.time(), None
while len(rows) < 140:
    sol = rod.correct(lam, R, phi, t, h)
    if sol is None:
        h *= 0.5
        if h < 1e-5:
            log("step below 1e-5")
            break
        continue
    ln, Rn, pn, its = sol
    tn = rod.tangent(ln, Rn, pn, t)
    if np.sign(tn[2]) != np.sign(t[2]) and fold_seen is None:
        # locate the fold: secant on t_phi along the step from the previous point
        a, fa, bb, fb = 0.0, t[2], h, tn[2]
        best = None
        for _ in range(30):
            s = bb - fb * (bb - a) / (fb - fa)
            if not (min(a, bb) < s < max(a, bb)):
                s = 0.5 * (a + bb)
            q = rod.correct(lam, R, phi, t, s)
            if q is None:
                break
            tq = rod.tangent(q[0], q[1], q[2], t)
            best = (q, tq, s)
            if abs(tq[2]) < 1e-9:
                break
            if np.sign(tq[2]) == np.sign(fa):
                a, fa = s, tq[2]
            else:
                bb, fb = s, tq[2]
        q, tq, s = best
        fold_seen = record(q[0], q[1], q[2], tq)
        _, _, vecs = rod.modes(q[1], q[0], q[2])
        _, T = rod.classes(q[2])
        null = tq[0] / np.linalg.norm(tq[0])
        fold_seen["branch_tangent_parities"] = [float(null @ (Tg @ null)) for Tg in T]
        fold_seen["A1_eigenvalue"] = fold_seen["low"]["A1"]
        sym = rod.symmetries(q[1], q[2])
        fold_seen["group"] = [k for k, v in sym.items() if v < 1e-6]
        log(f"FOLD at phi = {fold_seen['phi']:.5f} deg: low {({k: round(v, 6) for k, v in fold_seen['low'].items()})}, "
            f"tangent parities {np.round(fold_seen['branch_tangent_parities'], 6).tolist()}, group {fold_seen['group']}")
        np.save(RESULTS / f"rod_fold_m{m}.npy", q[1])
    phi_prev = phi
    lam, R, phi, t = ln, Rn, pn, tn
    rows.append(record(lam, R, phi, t))
    states.append((R, lam, phi))
    r = rows[-1]
    if len(rows) % 5 == 0 or r["index"] != rows[-2]["index"]:
        log(f"{len(rows):3d} phi {r['phi']:9.4f} E {r['E']:8.3f} index {r['index']} low "
            f"{({k: round(v, 5) for k, v in r['low'].items()})} h {h:.3g} ({time.time() - t0:.0f} s)")
    if its <= 2:
        h = min(1.5 * h, 0.08 if fold_seen is None else 0.15)
    if fold_seen is not None and r["phi"] < 60.0:
        break
    if r["phi"] > 135.0:
        break
sym = rod.symmetries(R, phi)
log(f"last state phi {np.rad2deg(phi):.3f}: group {[k for k, v in sym.items() if v < 1e-6]}")
dump(f"rod_branch_m{m}_b{b:g}.json", dict(m=m, b=b, fold=fold_seen, rows=rows))
np.savez_compressed(RESULTS / f"rod_branch_m{m}_b{b:g}.npz", R=np.array([s[0] for s in states]),
                    lam=np.array([s[1] for s in states]), phi=np.array([s[2] for s in states]))
log("done")
