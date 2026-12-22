"""The rod near its end: where the eight-fold shape changes stability (zero of the two-lobed eigenvalue), which way the
two-lobed branches leave it (amplitude fixed, phi free), and both two-lobed orientations.  python rod_pitchfork.py m"""
import sys
from common import RESULTS, dump, log
from rod import *
import scipy.linalg as sl

m = int(sys.argv[1]) if len(sys.argv) > 1 else 16
rod = Rod(m, a=412.7)


def invariant_basis(phi):
    return rod.invariant(phi)


def symmetrise(R, phi, times=8):
    for _ in range(times):
        S = 0.0
        for s in (1, -1):
            for k in range(N):
                S = S + rod.procrustes(R, phi, s, k)[0] @ rod.image(R, phi, s, k)
        U, _, Vt = np.linalg.svd(S / 16.0)
        R = U @ Vt
    return R


def sym_state(R, deg):
    phi = np.deg2rad(deg)
    R = symmetrise(R, phi)
    B = invariant_basis(phi)
    for it in range(30):
        g, C = rod._res(np.zeros(3), R, phi)
        g = np.asarray(g)
        if np.abs(g).max() < 1e-9:
            break
        H = rod.hessian(np.zeros(3), R, phi)
        d = -B @ np.linalg.solve(B.T @ H @ B, B.T @ g)
        R = rod.update(R, d)
    assert np.abs(g).max() < 1e-7 and np.abs(np.asarray(C)).max() < 1e-9, (np.abs(g).max(), C)
    return R


def pair(R, deg):
    eig, _, vecs = rod.modes(R, np.zeros(3), np.deg2rad(deg), nev=2)
    return eig["A1"][0], vecs["A1"]


# start: the merge point of the two-lobed branch at 101 deg (stored by rod_branch.py at m = 16)
if m == 16:
    R0 = np.load(RESULTS / "rod_fold_m16.npy")
else:
    R16 = np.load(RESULTS / "rod_fold_m16.npy")
    R16 = np.array(R16)
    # refine: interpolate the rotations node by node
    start = np.roll(R16[:, -1], 1, axis=0) @ crease(np.deg2rad(101.0))
    full = np.concatenate([start[:, None], R16], axis=1)
    R0 = np.empty((N, m, 3, 3))
    for a in range(N):
        for j in range(1, m + 1):
            s = j * 16 / m
            i = min(int(np.floor(s)), 15)
            U_, _, Vt = np.linalg.svd(full[a, i] * (1 - (s - i)) + full[a, i + 1] * (s - i))
            R0[a, j - 1] = U_ @ Vt
states = {101.0: sym_state(R0, 101.0)}
R = states[101.0]
for deg in (103.0, 106.0, 109.0, 111.0, 114.0):
    R = sym_state(R, deg)
    states[deg] = R
R = states[101.0]
for deg in (99.0, 96.0):
    R = sym_state(R, deg)
    states[deg] = R
curve = {deg: pair(R, deg)[0] for deg, R in sorted(states.items())}
energies = {deg: rod.energy(R, np.deg2rad(deg)) for deg, R in sorted(states.items())}
log(f"m = {m}: two-lobed eigenvalue of the eight-fold shape: " + ", ".join(f"{d:g}: {v:+.3e}" for d, v in curve.items()))
log("  E: " + ", ".join(f"{d:g}: {v:.4f}" for d, v in energies.items()))


def zero(lo, hi):
    flo = curve[lo]
    R = states[lo]
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        R = sym_state(R, mid)
        f = pair(R, mid)[0]
        if np.sign(f) == np.sign(flo):
            lo, flo = mid, f
        else:
            hi = mid
    return 0.5 * (lo + hi), R


crossings = []
keys = sorted(curve)
for a_, b_ in zip(keys, keys[1:]):
    if np.sign(curve[a_]) != np.sign(curve[b_]) and abs(curve[a_]) > 1e-8 and abs(curve[b_]) > 1e-8:
        z, Rz = zero(a_, b_)
        crossings.append((z, Rz))
    elif abs(curve[b_]) <= 1e-8:
        crossings.append((b_, states[b_]))
log("  crossings of zero: " + ", ".join(f"{z:.3f} deg (E {rod.energy(Rz, np.deg2rad(z)):.3f})" for z, Rz in crossings))


def switched(Rz, deg, v, amp):
    """The point of the branch leaving the eight-fold shape along v at amplitude amp: unknowns and phi."""
    phi = np.deg2rad(deg)
    lam = np.zeros(3)
    R = rod.update(Rz, amp * v)
    moved = amp * v.copy()
    n = 3 * rod.n
    for it in range(25):
        g, C, H, J, G = rod.kkt(lam, R, phi)
        con = v @ moved - amp
        res = max(np.abs(g).max(), np.abs(C).max() * 1e3, abs(con))
        if res < 1e-9:
            return R, lam, phi, it
        gp, Cp = (np.asarray(x) for x in rod._dphi(lam, R, phi))
        M = np.zeros((n + 7, n + 7))
        M[:n + 6, :n + 6] = rod.assemble(H, J, G)
        M[:n, -1], M[n:n + 3, -1], M[-1, :n] = gp, Cp, v
        sol = sl.solve(M, -np.r_[g, C, np.zeros(3), con])
        d = sol[:n]
        big = np.max(np.abs(d))
        a = min(1.0, 0.1 / max(big, 1e-30))
        R, lam, phi = rod.update(R, a * d), lam + a * sol[n:n + 3], phi + a * sol[-1]
        moved += a * d
    raise RuntimeError(f"residual {res:.1e}")


out = dict(m=m, pair_vs_phi=curve, E_sym=energies, crossings=[z for z, _ in crossings], branches=[])
rms = np.sqrt(rod.n)
T45 = None
for z, Rz in crossings:
    _, v1 = pair(Rz, z)
    T45 = rod.action(np.deg2rad(z), 1, 1)
    v2 = T45 @ v1
    for name, v in (("crease-line mirrors", v1), ("mid-segment mirrors", (v1 + v2) / np.linalg.norm(v1 + v2))):
        for amp in (0.01, 0.03, 0.1):
            try:
                Rb, lam, phi, its = switched(Rz, z, v, amp * rms)
            except RuntimeError as e:
                log(f"  from {z:.2f}, {name}, amplitude {amp}: {e}")
                continue
            eig, index, _ = rod.modes(Rb, lam, phi, nev=2)
            Rs = sym_state(Rz, np.rad2deg(phi))
            rec = dict(crossing=z, orientation=name, amplitude=amp, phi=float(np.rad2deg(phi)),
                       E=rod.energy(Rb, phi), E_minus_Esym=rod.energy(Rb, phi) - rod.energy(Rs, phi), index=index,
                       force=float(np.linalg.norm(lam)))
            out["branches"].append(rec)
            log(f"  from {z:7.3f}, {name:19s} amplitude {amp:5.2f}: phi {rec['phi']:8.3f} (E - E_sym {rec['E_minus_Esym']:+.2e}), "
                f"index {index}, {its} steps")
dump(f"rod_pitchfork_m{m}_a413.json", out)
log("done")
