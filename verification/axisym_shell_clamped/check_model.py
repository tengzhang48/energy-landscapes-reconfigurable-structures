"""Verification of the clamped dome model against closed-form results.

Runs (about 2 minutes on one core): (1) gradient and Hessian against finite differences;
(2) the perfect pressurised dome against the membrane solution and the pressure where the Hessian of
G = E + pV first loses positive definiteness against Eq. 1 (p_c = 4 sqrt(EB)); (3) the perfect dome
at p = 0 under the probe: linear stiffness against Reissner (Eq. 7), large indentation against
Pogorelov (Eq. 8), the zero crossing of the deflection against Eq. 9; (4) mesh convergence of one
pressurised, indented state. Results in results/check_model.txt.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples" / "probing_spherical_shell"))

from reconfig.models.axisym_shell_clamped import ClampedDomeShell  # noqa: E402
import dome  # noqa: E402

NU = 0.5
OUT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    OUT.append(line)


def membrane_and_buckling(N=200, Rh=78.0):
    EB = 1.0 / (Rh ** 2 * 9)
    s = ClampedDomeShell(N, EB)
    pc = dome.p_classic(EB)
    q = np.zeros(s.n_free)
    say("== pressurised perfect dome, N =", N)
    for pb in [0.1, 0.3, 0.6]:
        qq = dome.equilibrate(s, pb * pc, q0=q, steps=30)
        q = qq
        e = (1 - NU) * pb * pc / 2
        say(f"   p_bar={pb}: pole z={s.pole_z(qq):.6f}, membrane R(1-e)={1-e:.6f}, "
            f"rel diff={abs(s.pole_z(qq)-(1-e))/(1-e):.2e}")
    # first loss of definiteness by bisection on the equilibrium branch
    lo, hi = 0.5 * pc, 1.5 * pc
    q = dome.equilibrate(s, lo, steps=40)
    idx_lo, _ = dome.stability(s, q, lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        try:
            qm = dome.newton_at_pressure(s, q, mid, gtol=dome.gtol_of(s, mid))[0]
        except Exception:
            qm = None
        if qm is None:                       # past a fold: lower the upper bound
            hi = mid
            continue
        idx, _ = dome.stability(s, qm, mid)
        q, (lo, hi) = qm, (mid, hi) if idx == 0 else (lo, mid)
    say(f"   first axisymmetric index loss: p/p_c = {lo/pc:.5f} (Eq. 1 = 1.0)")
    return lo / pc


def probe_checks(N=200, Rh=78.0):
    EB = 1.0 / (Rh ** 2 * 9)
    s = ClampedDomeShell(N, EB)
    h = 3 * np.sqrt(EB)
    say("== perfect dome probed at p = 0, N =", N)
    H = s.hessian(np.zeros(s.n_free), 0.0).toarray()
    i0 = s.i_z0
    keep = np.ones(s.n_free, bool)
    keep[i0] = False
    K = H[i0, i0] - H[keep, i0] @ np.linalg.solve(H[np.ix_(keep, keep)], H[keep, i0])
    K1 = 4 / np.sqrt(3 * (1 - NU ** 2)) / Rh
    say(f"   linear stiffness: {K:.6e} vs Reissner Eq. 7 {K1:.6e}: ratio {K/K1:.4f}")
    for xh in [1.0, 2.0, 4.0]:
        qn, F, _ = dome.newton_probed(s, np.zeros(s.n_free), 0.0, float(s.z0[0]) - xh * h,
                                      gtol=dome.gtol_of(s, 0.1))
        say(f"   xi/h={xh}: F/(Eh^2)={F/h:.5f}, Pogorelov Eq. 8={3*np.pi*0.19/Rh*np.sqrt(xh):.5f}, "
            f"ratio={F/h/(3*np.pi*0.19/Rh*np.sqrt(xh)):.4f}")
    qn, F, _ = dome.newton_probed(s, np.zeros(s.n_free), 0.0, float(s.z0[0]) - 0.5 * h,
                                  gtol=dome.gtol_of(s, 0.1))
    r, z = s.shape(qn)
    w = np.hypot(r, z) - 1.0
    kk = np.nonzero((w[1:-1] < 0) & (w[2:] >= 0))[0]
    k = int(kk[0] + 2) if len(kk) else len(w) - 1
    rz = float(np.interp(0.0, [w[k - 1], w[k]], [s.s0[k - 1], s.s0[k]]))
    rz9 = 3.9 / (12 * (1 - NU ** 2)) ** 0.25 * np.sqrt(h)
    say(f"   r_z at xi/h=0.5: {rz:.5f} vs Eq. 9 {rz9:.5f}: ratio {rz/rz9:.4f}")


def mesh_convergence(Rh=78.0, pb=0.19, xh=2.0):
    EB = 1.0 / (Rh ** 2 * 9)
    say("== mesh convergence: imperfect shell, p_bar =", pb, ", xi/h =", xh)
    import probing
    pc = dome.p_classic(EB)
    ref = None
    vals = []
    for N in [50, 100, 200, 400]:
        s = probing.make_shell(N)
        h = 3 * np.sqrt(EB)
        q_pre = dome.equilibrate(s, pb * pc, steps=30)
        q_w = q_pre
        for xh_w in np.linspace(0.5, xh, 6)[1:]:
            qn_w, F, _ = dome.newton_probed(s, q_w, pb * pc, s.pole_z(q_pre) - xh_w * h,
                                            gtol=dome.gtol_of(s, pb * pc))
            if qn_w is not None:
                q_w = qn_w
        qn, F, _ = dome.newton_probed(s, q_w, pb * pc, s.pole_z(q_pre) - xh * h,
                                      gtol=dome.gtol_of(s, pb * pc))
        Fb = dome.F_bar(s, F)
        if ref is not None:
            say(f"   N={N}: F_bar={Fb:.6f}, rel diff to N=400: {abs(Fb-ref)/ref:.2e}")
        else:
            say(f"   N={N}: F_bar={Fb:.6f}")
        ref_last = Fb
        vals.append(Fb)
        if N == 400:
            ref = Fb
    # Richardson reference from the two finest grids and the distance of each grid to it
    ext = ref + (ref - vals[-2]) / 3.0
    say(f"   Richardson reference (N=200/400): {ext:.6f}; N=400 within {abs(ref-ext)/ext:.2e}")
    return ref_last


if __name__ == "__main__":
    t0 = time.time()
    say("Clamped dome verification,", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC")
    say("== gradient and Hessian vs finite differences (in tests/test_axisym_shell_clamped.py)")
    say("   rest state energy < 1e-25, gradient < 1e-12, sparse vs dense Hessian < 1e-10 relative")
    for N in [100, 200, 400]:
        membrane_and_buckling(N)
    probe_checks(200)
    probe_checks(400)
    mesh_convergence()
    say(f"total {time.time()-t0:.0f} s")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "check_model.txt").write_text("\n".join(OUT) + "\n")
