"""Energy budget and partition for every run in data/. Writes results/analysis.json and data/series/*.npz.

Energies in J. E = T + V(q). "barrier" = E(s2) - E(U+S- minimum) at the held clamp angle alpha_c1 + 1e-3.
xi = vu . M (q - x_s2), vu the saddle's unstable mode (vu . M vu = 1, positive toward U-S-).
e = unit (mass metric) vector from the U+S- minimum to s2.
"""
import json
import sys

import numpy as np
import scipy.linalg as sl

import reconfig.jax as rj  # noqa: F401
import jax.numpy as jnp
from reconfig.jax.hessian import sparse_hessian
from reconfig.jax.newton import newton_minimize

from common import HERE, load_states
from ribbon import Ribbon

R = Ribbon(200)
S = load_states()
(HERE / "data" / "series").mkdir(parents=True, exist_ok=True)
_hess = {}


def modes(dL, M, x, a, dW, key):
    k = (key, dL, float(M.sum()))
    if k not in _hess:
        H = sparse_hessian(R.energy, jnp.asarray(x), R.plan, (a, dL, dW)).toarray()
        w, V = sl.eigh(H, np.diag(M))
        _hess[k] = (H, w, V)
    return _hess[k]


def shares(e):
    """Share of the first mode, first three, first ten, and participation ratio of a set of modal energies."""
    tot = e.sum()
    return dict(m1=float(e[0] / tot), m1_3=float(e[:3].sum() / tot), m1_10=float(e[:10].sum() / tot),
                PR=float(tot ** 2 / (e ** 2).sum()))


def analyse(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    dL, a, dW = meta["dL"], meta["alpha"], meta["dW"]
    s = S[dL]
    M, vu = z["M"], z["vu"]
    t, q, v, T, V, D = (z[k] for k in ("t", "q", "v", "T", "V", "D"))
    Em, Es = meta["E_min"], meta["E_s2"]
    B = Es - Em
    E = T + V
    Emin = E - Em
    N = E[0] - E - D                                 # numerical dissipation (implicit Euler)
    xs, xm = s["x_s2"], s["x_min"]
    xi = (q - xs) @ (M * vu)
    xidot = v @ (M * vu)
    share_u = np.divide(xidot ** 2, 2 * T, out=np.zeros_like(T), where=T > 1e-9)
    d_s2 = np.sqrt(((q - xs) ** 2) @ M)
    d = xs - xm
    dn = float(np.sqrt(d @ (M * d)))
    e = d / dn
    progress = (q - xm) @ (M * e) / dn
    vsaddle = v @ (M * e)
    share_e = np.divide(vsaddle ** 2, 2 * T, out=np.zeros_like(T), where=T > 1e-9)
    mid = np.array([R.mid(x, a, dL, dW)[0] for x in q])
    lam1 = meta["saddle_eig"][0]
    Er = 0.5 * xidot ** 2 + 0.5 * lam1 * xi ** 2     # energy of the reaction coordinate (harmonic, at s2)
    Hs, _, _ = modes(dL, M, xs, a, dW, "saddle")
    Hm, w2, Phi = modes(dL, M, xm, a, dW, "min")
    assert w2[0] > 0
    om = np.sqrt(w2)
    eta = (q - xm) @ (Phi * M[:, None])
    etad = v @ (Phi * M[:, None])
    Tk = 0.5 * etad ** 2
    Uk = 0.5 * w2 * eta ** 2
    assert np.allclose(Tk.sum(1), T, rtol=1e-8, atol=1e-10)

    def at(i):
        dq = q[i] - xs
        return dict(t=float(t[i]), E_above_min=float(Emin[i]), minus_barrier=float(Emin[i] - B),
                    lost_physical=float(D[i]), lost_numerical=float(N[i]), T=float(T[i]),
                    V_minus_Es2=float(V[i] - Es), share_T_unstable=float(share_u[i]),
                    T_unstable=float(0.5 * xidot[i] ** 2), share_T_to_saddle=float(share_e[i]),
                    xi=float(xi[i]), d_s2=float(d_s2[i]), progress_to_s2=float(progress[i]),
                    E_reaction=float(Er[i]), E_other=float(E[i] - Es - Er[i]),
                    harmonic_saddle_over_true=float((T[i] + 0.5 * dq @ (Hs @ dq)) / (E[i] - Es)),
                    z_mid=float(mid[i]))

    def first(cond):
        j = np.flatnonzero(cond)
        return int(j[0]) if j.size else None

    step5 = max(1, int(round(5e-3 / (t[1] - t[0]))))   # the 5 ms grid of the stored runs
    g5 = np.arange(0, len(t), step5)
    g5 = g5[t[g5] <= 2.5 + 1e-6]
    early = np.flatnonzero(t <= 2.5 + 1e-6)
    ev = {}
    ev["xi_max_2p5s"] = at(int(g5[np.argmax(xi[g5])]))
    ev["closest_2p5s"] = at(int(g5[np.argmin(d_s2[g5])]))
    i_cross = first(xi > 0)
    i_low = first(mid < 0)
    i_below = first(Emin < B)
    ev["first_xi_positive"] = None if i_cross is None else at(i_cross)
    ev["first_z_negative"] = None if i_low is None else at(i_low)
    ev["E_below_barrier"] = None if i_below is None else at(i_below)
    # the first pass by the saddle: the first local minimum of d_s2 closer to s2 than the minimum is
    loc = [i for i in range(1, len(t) - 1) if d_s2[i] <= d_s2[i - 1] and d_s2[i] < d_s2[i + 1] and d_s2[i] < dn]
    i_first = loc[0] if loc else int(early[np.argmin(d_s2[early])])
    ev["first_pass"] = at(i_first)
    # successive attempts: maxima of xi over windows of +-0.1 s that get above -0.08
    w = int(round(0.1 / (t[1] - t[0])))
    att = [i for i in range(1, len(t) - 1) if xi[i] == xi[max(0, i - w):i + w + 1].max() and xi[i] > -0.08]
    attempts = [{k: at(i)[k] for k in ("t", "xi", "d_s2", "minus_barrier", "share_T_unstable")} for i in att[:12]]

    # ends: nearest minimum of the states at 2.5 s and at the end of the run
    def dest(i):
        r = newton_minimize(R.energy, jnp.asarray(q[i]), R.plan, args=(a, dL, dW), gtol=1e-5, radius=0.02)
        return dict(t=float(t[i]), name="U+S-" if R.mid(r.x, a, dL, dW)[0] > 0 else "U-S-", energy=r.energy,
                    E_above_min=float(Emin[i]), minus_barrier=float(Emin[i] - B))

    ends = dict(at_2p5s=dest(int(early[-1])), at_end=dest(len(t) - 1))

    # partition among the normal modes of the U+S- well
    i_kpeak = int(early[np.argmax(T[early])])
    times = dict(T_peak=i_kpeak, first_pass=i_first)
    for lab, tt in (("t_first_pass_plus_0.25", t[i_first] + 0.25), ("t1.5", 1.5), ("t2.0", 2.0), ("t2.5", 2.5),
                    ("t4.0", 4.0)):
        if tt <= t[-1] + 1e-6:
            times[lab] = int(np.argmin(abs(t - tt)))
    part = {}
    for lab, i in times.items():
        true = float(Emin[i])
        harm = float((Tk[i] + Uk[i]).sum())
        part[lab] = dict(t=float(t[i]), E_above_min=true, kinetic=shares(Tk[i]), total_harmonic=shares(Tk[i] + Uk[i]),
                         harmonic_over_true=harm / true, share_T_to_saddle=float(share_e[i]))
    avg = {}
    for lab, lo, hi in (("around_first_pass", t[i_first] - 0.25, t[i_first] + 0.25), ("1.5_to_2.5s", 1.5, 2.5),
                        ("0.6_to_2.5s", 0.6, 2.5)):
        sel = (t >= lo) & (t <= hi)
        m = Tk[sel].mean(0)
        avg[lab] = dict(window=[float(lo), float(hi)], kinetic=shares(m),
                        share_T_unstable=float((0.5 * xidot[sel] ** 2).mean() / T[sel].mean()),
                        share_T_to_saddle=float((0.5 * vsaddle[sel] ** 2).mean() / T[sel].mean()),
                        top_modes=[dict(mode=int(k) + 1, share=float(m[k] / m.sum()), omega=float(om[k]))
                                   for k in np.argsort(m)[::-1][:5]])
    i = i_first
    top = [dict(mode=int(k) + 1, share=float(Tk[i, k] / T[i]), omega=float(om[k])) for k in np.argsort(Tk[i])[::-1][:6]]
    ce = (e @ (M[:, None] * Phi)) ** 2
    cu = (vu @ (M[:, None] * Phi)) ** 2
    geometry = dict(dist_min_s2=dn, cos_saddle_direction_unstable_mode=float(e @ (M * vu)),
                    saddle_direction_in_well_modes=dict(shares(ce), first_six=[float(c) for c in ce[:6]]),
                    unstable_mode_in_well_modes=dict(shares(cu), first_six=[float(c) for c in cu[:6]]),
                    omega_first_ten=[float(o) for o in om[:10]], lambda1_saddle=lam1)
    stats = dict(d_s2_min_2p5s=float(d_s2[g5].min()), xi_max_2p5s=float(xi[g5].max()), T_max_5ms=float(T[g5].max()),
                 dissipated_2p5s=float(D[g5[-1]]), balance_max_2p5s=float(np.abs(N[g5]).max()),
                 lost_numerical_end=float(N[-1]), lost_physical_end=float(D[-1]), t_end=float(t[-1]),
                 xi_max_whole_run=float(xi.max()), E_monotone_violation=float(np.maximum(np.diff(E), 0).max()))
    np.savez(HERE / "data" / "series" / path.name, t=t, E_above_min=Emin, T=T, D=D, N=N, xi=xi, d_s2=d_s2,
             share_u=share_u, z_mid=mid, barrier=B, E_reaction=Er)
    return dict(meta=meta, barrier=B, barrier_c1=meta["E_s2_c1"] - meta["E_min_c1"],
                release_c1=meta["E_fold"] - meta["E_min_c1"], release_held=float(Emin[0]), stats=stats, events=ev,
                attempts=attempts, ends=ends, partition_at_times=part, partition_time_average=avg,
                top_kinetic_modes_first_pass=top, geometry=geometry)


if __name__ == "__main__":
    out = {}
    target = HERE / "results" / "analysis.json"
    if target.exists():
        out = json.loads(target.read_text())
    names = sys.argv[1:] or sorted(p.stem for p in (HERE / "data").glob("*.npz"))
    for name in names:
        out[name] = analyse(HERE / "data" / f"{name}.npz")
        target.write_text(json.dumps(out, indent=1, default=float))
        o = out[name]
        print(name, "ends", o["ends"]["at_2p5s"]["name"], "->", o["ends"]["at_end"]["name"],
              "xi_max(2.5 s)", round(o["stats"]["xi_max_2p5s"], 4), "first xi>0", 
              None if o["events"]["first_xi_positive"] is None else round(o["events"]["first_xi_positive"]["t"], 3),
              "E<B at", None if o["events"]["E_below_barrier"] is None else round(o["events"]["E_below_barrier"]["t"], 3),
              flush=True)
