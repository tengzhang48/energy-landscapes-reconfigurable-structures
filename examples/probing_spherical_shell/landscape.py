"""Part 2: the landscape the paper does not compute, within axisymmetric deformations.

Stationary points of the enthalpy G = E + pV of the imperfect shell without the probe: the
prebuckled minimum (index 0), the transition state (index 1) found three ways (probe route:
continuation in the pole height to the zero-force state; eigenvector following; string method
between the prebuckled and a buckled state), the barrier G(TS) - G(pre), the probe work
integral F dxi against that barrier, and how the barrier and F_max vanish near the buckling
pressure. Results in examples/probing_spherical_shell/results/."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from reconfig.models.axisym_shell_clamped import ClampedDomeShell  # noqa: E402
import dome  # noqa: E402
import probing  # noqa: E402


def G(s, q, p):
    return float(s.energy(q)) + p * float(s.volume(q))


def probe_route_ts(s, q_pre, p, xi_bar_end=8.0):
    """Follow the constrained (probed) equilibria until the force returns to zero; return the state,
    the work integral and the curve. The zero-force point is refined by bisection on the pole
    height between the last positive-force and first non-positive-force states."""
    h = 3.0 * np.sqrt(s.EB)
    cc = dome.probe_curve(s, q_pre, p, xi_bar_end * h / np.sqrt(1 - dome.NU ** 2), n=300,
                          dxi0=0.3 * h)
    xi, F, qs = cc["xi"], cc["F"], cc["q"]
    j = int(np.argmax(F))
    tail = np.nonzero((np.arange(len(F)) > j) & (F <= 0.0))[0]
    if not len(tail):
        return None, cc
    k = int(tail[0])
    lo, hi = xi[k - 1], xi[k]                      # bracket of the zero of F
    z_start = s.pole_z(q_pre)
    for _ in range(45):                            # bisection on the pole height
        mid = 0.5 * (lo + hi)
        qm, Fm, _ = dome.newton_probed(s, qs[k], p, z_start - mid, gtol=dome.gtol_of(s, p))
        if qm is None:
            hi = mid
            continue
        if Fm > 0:
            lo = mid
        else:
            hi = mid
    qm, Fm, _ = dome.newton_probed(s, qs[k], p, z_start - lo, gtol=dome.gtol_of(s, p))
    if qm is None or not np.isfinite(Fm) or abs(Fm) > 1e-5 * F[j]:
        raise RuntimeError("failed to resolve the descending zero-force equilibrium")
    # trapezoid over ALL positive-force samples [:k] plus the refined zero-force point
    work = float(np.trapezoid(np.append(F[:k], Fm), np.append(xi[:k], lo)))
    return dict(q=qm, xi=lo, F=Fm, work=work), cc


def saddle_from_min(s, q_pre, p, cnt=None):
    """Eigenvector following: uphill along the softest mode from the prebuckled minimum."""
    v = dome.random_smooth_start(s, q_pre, 0.02, seed=11)
    return dome.stationary(s, v, p, mode="saddle", cnt=cnt,
                           gtol=dome.gtol_of(s, p) * 10, trust=0.02, max_iter=600)


def buckled_state(s, q_pre, p, seeds=(1, 2, 3), amplitude=0.3):
    """A buckled minimum from random smooth starts (several seeds); returns the deepest found."""
    best = None
    for seed in seeds:
        q0 = dome.random_smooth_start(s, q_pre, amplitude * 3 * np.sqrt(s.EB), seed=seed)
        res = dome.stationary(s, q0, p, mode="min", gtol=dome.gtol_of(s, p) * 10,
                              trust=0.03, max_iter=800)
        if res["converged"] and res["index"] == 0 and (best is None or res["G"] < best["G"]):
            best = res
    return best


def string_ts(s, q_a, q_b, p, *, diagnostics=False):
    """The string method between the two minima, then the highest image climbed to the saddle."""
    from reconfig.jax import string_method, climb
    import jax.numpy as jnp
    E = lambda q: float(s.energy(q)) + p * float(s.volume(q))
    res = string_method(lambda q: s._energy_q(q) + p * s._volume_q(q),
                        jnp.asarray(q_a), jnp.asarray(q_b), n_images=12, n_steps=60)
    i = res.highest
    res2, _, _ = climb(lambda q: s._energy_q(q) + p * s._volume_q(q), res.images[i], res.tangent(i),
                       gtol=dome.gtol_of(s, p) * 30, max_iter=4000)
    q = np.asarray(res2.x)
    if diagnostics:
        return dict(q=q, energy=E(q), converged=res2.converged, iterations=res2.iterations,
                    residual=res2.grad_max, index=dome.stability(s, q, p)[0],
                    message=res2.message)
    return q, float(E(q))


def landscape(N=200, p_bars=(0.12, 0.15, 0.19, 0.23, 0.26, 0.31, 0.34, 0.38, 0.40, 0.41),
              out=HERE / "results" / "landscape.npz"):
    s = probing.make_shell(N)
    pc = dome.p_classic(s.EB)
    rows = []
    q = np.zeros(s.n_free)
    for pb in p_bars:
        p = pb * pc
        t0 = time.time()
        q_pre = dome.equilibrate(s, p, q0=q, steps=40)
        q = q_pre
        idx_pre, _ = dome.stability(s, q_pre, p)
        G_pre = G(s, q_pre, p)
        ts, cc = probe_route_ts(s, q_pre, p)
        if ts is None:
            rows.append([pb, idx_pre, G_pre, np.nan, np.nan, np.nan, np.nan, np.nan])
            print(f"p_bar={pb}: no zero of F within range ({time.time()-t0:.0f}s)", flush=True)
            continue
        idx_ts, w_ts = dome.stability(s, ts["q"], p)
        G_ts = G(s, ts["q"], p)
        rows.append([pb, idx_pre, G_pre, idx_ts, G_ts, G_ts - G_pre, ts["work"], ts["xi"]])
        print(f"p_bar={pb}: index(pre)={idx_pre} index(TS)={idx_ts} barrier={G_ts-G_pre:.6e} "
              f"work={ts['work']:.6e} ratio={ts['work']/(G_ts-G_pre):.6f} ({time.time()-t0:.0f}s)",
              flush=True)
        np.save(out.with_suffix(".npy"), np.array(rows))
    return np.array(rows)


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rows = landscape(N)
    print("\np_bar  idx_pre  G_pre  idx_TS  G_TS  barrier  work  xi_TS")
    for r in rows:
        print("  ".join((f"{v:9.5f}" if np.isfinite(v) else "     nan") if isinstance(v, float) else f"{v:9d}" for v in r))
