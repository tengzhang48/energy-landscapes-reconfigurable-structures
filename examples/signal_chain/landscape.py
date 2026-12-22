"""The static landscape behind the signal chain: pinned fronts, nucleation, E_tot and the diode.

    python examples/signal_chain/landscape.py                    # both potentials, checks, figures (about 4 min)
    python examples/signal_chain/landscape.py --source fig3a     # only the paper's V read from Fig. 3A
    python examples/signal_chain/landscape.py --plot             # also landscape.png and demo.png
    python examples/signal_chain/landscape.py --plot-only        # the figures from the stored results
    python examples/signal_chain/landscape.py --check-only       # the checks on the stored results

Static energy (chain.py): E(x) = sum_i V(x_i) + sum_i (k_i/2)(x_{i+1} - x_i)^2, free ends. The front coordinate p
is the number of switched units (statics.py). Questions:

1. Is a front pinned in a uniform chain? The pinned front and the saddle ahead of it are followed from weak
   coupling (where each unit is nearly independent and every front position is a minimum) as k grows, until they
   merge at k_c. Above k_c the front has no static barrier: the energy falls by DeltaV per unit as it advances.
2. What does E_tot (Eq. 4) measure? Set beside the front-advance barrier, the barrier for starting a front at a free
   end (the maximum of the constrained profile, an exact index-1 saddle) and the static energy of a front.
3. The diode (25 soft + 25 stiff units, d = 17.5 mm): stationary states with the front at the interface for both
   directions of travel, the barrier to push the front into the stiff part, and the kinetic energy of the arriving
   pulse (from the dynamics).
4. Why the signal keeps going: energy released per unit (DeltaV) against energy dissipated per unit in the steady
   pulse (from the dynamics).

Writes results/landscape_<source>.json. Energies in mJ, lengths in mm, k in N/mm (80 N/m = 0.080 N/mm).
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import potential as P  # noqa: E402
import statics as S  # noqa: E402
from chain import (K_SOFT, K_STIFF, Chain, crossing_times, front_speed, kinetic_per_mass,  # noqa: E402
                   pulse_width)
from chain import GAMMA as GAMMA_PAPER  # noqa: E402
from reconfig.checks import compare  # noqa: E402

D_MAIN = 17.5                 # mm: the gamma fit and the diode (p. 9724, p. 9725)
K_WEAK = 0.005                # N/mm (5 N/m): below k_c, a pinned front exists (outside the paper's range)
N_PIN = 30                    # units in the uniform chains of the pinning study


def pinned_threshold(pot, n=N_PIN):
    """k_c: the coupling at which the pinned front and the saddle ahead of it merge."""
    s = pot.summary()
    ch0 = Chain(pot, np.full(n - 1, 0.0005))
    xm = ch0.step_state(n // 2)
    xs = xm.copy()
    xs[n // 2] = s["x_b"]
    rows, k_lo, k_hi = S.follow_pinned(lambda k: Chain(pot, np.full(n - 1, k)), 0.0005, xm, xs)
    return rows, k_lo, k_hi


def pinned_pair(pot, k=K_WEAK, n=N_PIN):
    """Pinned fronts at n/2 and n/2 + 1 switched units and the saddle between them, at coupling k."""
    ch = Chain(pot, np.full(n - 1, k))
    s = pot.summary()
    a, ok_a = S.newton(ch, ch.step_state(n // 2))
    b, ok_b = S.newton(ch, ch.step_state(n // 2 + 1))
    g = ch.step_state(n // 2)
    g[n // 2] = s["x_b"]
    c, ok_c = S.newton(ch, g)
    return ch, dict(a=a, b=b, saddle=c, ok=ok_a and ok_b and ok_c,
                    kinds=[S.kind(ch, a), S.kind(ch, b), S.kind(ch, c)],
                    drop=ch.E(b) - ch.E(a), barrier=ch.E(c) - ch.E(a))


def front_profile(pot, k, n, p_lo, p_hi, step=0.05):
    """Constrained profile of a front moving through the middle of a uniform chain."""
    ch = Chain(pot, np.full(n - 1, k))
    x0 = ch.step_state(int(round(p_lo)))
    pr = S.profile(ch, x0, np.arange(p_lo, p_hi + 1e-9, step))
    return ch, pr


def end_nucleation(pot, k, n):
    """Transition state for starting a front at the free left end: the continuum critical profile, refined by Newton.

    Returns the chain, the saddle, its kind, and its energy above the all-unswitched state.
    """
    ch = Chain(pot, np.full(n - 1, k))
    guess, uc = S.end_nucleus_guess(pot, k, n)
    x, ok = S.newton(ch, guess)
    E_flat = ch.E(np.full(n, ch.x_s0))
    return ch, dict(x=x, converged=ok, kind=S.kind(ch, x), barrier=ch.E(x) - E_flat,
                    guess_barrier=ch.E(guess) - E_flat, u_c=uc, p=float(ch.switched_fraction(x).sum()),
                    all_unswitched=S.kind(ch, np.full(n, ch.x_s0))[:2])


def front_energy(pot, k, n):
    """Static energy of a front (its excess over the two uniform states) in the middle of a uniform chain."""
    ch = Chain(pot, np.full(n - 1, k))
    p = n / 2.0
    x, lam, ok = S.constrained_min(ch, ch.step_state(n // 2), p)
    E_flat = ch.E(np.full(n, ch.x_s0))
    return ch.E(x) - (E_flat - ch.dV * p), float(lam)


def diode_chain(pot, interface="soft"):
    k = np.array([K_SOFT] * 24 + [K_SOFT if interface == "soft" else K_STIFF] + [K_STIFF] * 24)
    return Chain(pot, k)


def diode(pot, interface="soft", p_lo=12.0, p_hi=40.0, step=0.05, seeds=5):
    ch = diode_chain(pot, interface)
    ps = np.arange(p_lo, p_hi + 1e-9, step)
    fwd = S.profile(ch, ch.step_state(int(p_lo), left=True), ps)          # switched on the soft side
    bwd = S.profile(ch, ch.step_state(int(p_lo), left=False), ps)         # switched on the stiff side
    st_f = S.stationary_on_profile(ch, fwd)
    st_b = S.stationary_on_profile(ch, bwd)
    # the start of a front at the stiff end: the backward branch followed down from p = p_lo to 4
    start = S.profile(ch, bwd["X"][0], np.arange(p_lo, 4.0 - 1e-9, -step))
    start = {key: v[::-1] for key, v in start.items()}
    st_b = S.stationary_on_profile(ch, start) + st_b
    st_b = [s_ for i, s_ in enumerate(st_b) if all(abs(s_["p"] - o["p"]) > 0.01 for o in st_b[:i])]
    # stiff -> soft: relax step states with the front near the interface, with random perturbations
    rng = np.random.default_rng(1)
    ends = []
    for n_sw in (24, 25, 26, 27):
        for _ in range(seeds):
            x0 = ch.step_state(n_sw, left=False) + 0.05 * rng.standard_normal(ch.n)
            from reconfig import find_minimum
            x = find_minimum(ch.landscape(), x0)
            ends.append(float(ch.switched_fraction(x).sum()))
    return ch, fwd, bwd, st_f, st_b, ends


def steady_run(pot, k, n, units, t_end):
    """A front started at the held left end of a uniform chain: speed, width, kinetic energy, dissipation per unit."""
    ch = Chain(pot, np.full(n - 1, k))
    t, X, Vv = ch.simulate(ch.step_state(1), np.zeros(n), t_end, dt=0.002, save_every=25, hold=(0, ch.x_s1))
    tc = crossing_times(ch, t, X)
    v, rms = front_speed(ch, t, X, units)
    tw = (tc[units[0]], tc[units[-1]])
    sel = (t >= tw[0]) & (t <= tw[1])
    Ek = kinetic_per_mass(Vv)
    K = ch.m * float(np.mean(Ek[sel]))                       # total kinetic energy, mJ (m in g, v in m/s)
    mid = units[len(units) // 2]
    dt_s = t[1] - t[0]
    diss = float(np.sum(ch.gamma * Vv[:, mid] ** 2) * dt_s)  # mJ: gamma (g/ms) * v^2 (mm^2/ms^2) * ms
    return dict(speed_units_per_s=1000 * v, width=pulse_width(ch, t, X, tw)[0], K=K,
                E_over_v=float(np.mean(Ek[sel])) / v, dV_over_2gamma=ch.dV / (2 * ch.gamma),
                dissipated_mid_unit=diss, dV=ch.dV, mid_unit=int(mid) + 1, t=t, X=X)


def run(source="fig3a", d=D_MAIN):
    t0 = time.time()
    pot = P.get(source, d)
    r = dict(source=source, d=d, potential=pot.summary())
    # 1. pinned fronts
    rows, k_lo, k_hi = pinned_threshold(pot)
    r["pin_rows"] = rows
    r["k_c"] = (k_lo, k_hi)
    ds = (17.0, 17.5, 18.0, 18.5) if source == "fig3a" else (16.7, 17.5, 18.6, 19.0)
    r["k_c_by_d"] = {}
    for dd in ds:
        if dd == d:
            r["k_c_by_d"][dd] = (k_lo, k_hi)
            continue
        _, lo, hi = pinned_threshold(P.get(source, dd))
        r["k_c_by_d"][dd] = (lo, hi)
    if source == "fig3a":                        # how k_c depends on the reading of V (V and x each by 3 %)
        from potential import Potential
        c = np.asarray(pot.coef)
        scaled = Potential(tuple(1.03 * c), pot.lo, pot.hi, "V x 1.03")
        stretched = Potential(tuple(np.poly1d(c)(np.poly1d([1.0 / 1.03, 0.0])).coeffs), 1.03 * pot.lo, 1.03 * pot.hi,
                              "x x 1.03")
        r["k_c_reading"] = {name: pinned_threshold(pp)[2] for name, pp in (("V x 1.03", scaled),
                                                                            ("x x 1.03", stretched))}
    ch_w, pair = pinned_pair(pot)
    r["pinned_pair"] = dict(kinds=pair["kinds"], drop=pair["drop"], barrier=pair["barrier"], ok=pair["ok"])
    # front-advance profiles at the paper's k (at k = 5 N/m the fixed-p minimum spreads the advance over many units
    # and does not pass the saddle: the figure uses the minimum energy path instead, pinned_path)
    prof = {}
    for label, k, n, lo, hi in (("k80", K_SOFT, 40, 18.0, 22.0), ("k2100", K_STIFF, 120, 58.0, 62.0)):
        ch, pr = front_profile(pot, k, n, lo, hi)
        prof[label] = dict(p=pr["p"], E=pr["E"], lam=pr["lam"], zeros=int(np.sum(np.sign(pr["lam"][:-1]) !=
                                                                                 np.sign(pr["lam"][1:]))),
                           lam_max=float(np.max(pr["lam"])), lam_min=float(np.min(pr["lam"])),
                           ripple=float(np.ptp(pr["E"] + ch.dV * pr["p"])), ok=bool(np.all(pr["ok"])))
    r["front_profiles"] = prof
    # 2. E_tot, nucleation, front energy
    r["E_tot"] = {N: S.e_tot(pot, N) for N in (2, 3, 4, 5, 16, 17, 18, 20, 25)}
    r["nucleation"] = {}
    for label, k, n in (("k80", K_SOFT, 40), ("k2100", K_STIFF, 120)):
        ch, nu = end_nucleation(pot, k, n)
        r["nucleation"][label] = dict(barrier=nu["barrier"], guess_barrier=nu["guess_barrier"], p_saddle=nu["p"],
                                      kind=nu["kind"][:2], lowest=nu["kind"][2], converged=nu["converged"],
                                      all_unswitched=nu["all_unswitched"], u_c=nu["u_c"])
    r["front_energy"] = {"k80": front_energy(pot, K_SOFT, 40)[0], "k2100": front_energy(pot, K_STIFF, 120)[0]}
    # 3. the diode
    r["diode"] = {}
    for interface in ("soft", "stiff"):
        ch, fwd, bwd, st_f, st_b, ends = diode(pot, interface)
        E_min = [s_["energy"] for s_ in st_f if s_["index"] == 0]
        E_sad = [s_["energy"] for s_ in st_f if s_["index"] == 1]
        E_flat = ch.E(np.full(ch.n, ch.x_s0))
        r["diode"][interface] = dict(
            forward=[dict(p=s_["p"], kind=s_["kind"], index=s_["index"], lowest=s_["lowest"]) for s_ in st_f],
            backward=[dict(p=s_["p"], kind=s_["kind"], index=s_["index"], above_unswitched=s_["energy"] - E_flat)
                      for s_ in st_b],
            barrier=(E_sad[0] - E_min[0]) if (E_min and E_sad) else None,
            relaxed_backward_end_counts=ends,
            profile_fwd=dict(p=fwd["p"], E=fwd["E"], lam=fwd["lam"]),
            profile_bwd=dict(p=bwd["p"], E=bwd["E"], lam=bwd["lam"]))
    # barriers in both directions: from each minimum next to the three transition states
    ch_w, pw = pinned_pair(pot)
    ch_n, nu = end_nucleation(pot, K_SOFT, 40)
    E_sad_n = ch_n.E(nu["x"])
    dd = r["diode"]["soft"]
    ch_d = diode_chain(pot, "soft")
    st = S.stationary_on_profile(ch_d, S.profile(ch_d, ch_d.step_state(20), np.arange(20.0, 38.0 + 1e-9, 0.05)))
    E_min_d = [s_["energy"] for s_ in st if s_["index"] == 0][0]
    E_sad_d = [s_["energy"] for s_ in st if s_["index"] == 1][0]
    r["both_directions"] = {
        "pinned front advance, k = 5 N/m (front at 15 and 16 units)": (
            ch_w.E(pw["saddle"]) - ch_w.E(pw["a"]), ch_w.E(pw["saddle"]) - ch_w.E(pw["b"])),
        "start at a free end, k = 80 N/m (all unswitched, all switched)": (
            E_sad_n - ch_n.E(np.full(40, ch_n.x_s0)), E_sad_n - ch_n.E(np.full(40, ch_n.x_s1))),
        "junction, soft to stiff (frozen front, all switched)": (
            E_sad_d - E_min_d, E_sad_d - ch_d.E(np.full(50, ch_d.x_s1)))}
    # 4. dynamics: arriving kinetic energy and the energy balance per unit
    import diode_energy
    ch_d = diode_chain(pot, "soft")
    st = S.stationary_on_profile(ch_d, S.profile(ch_d, ch_d.step_state(20), np.arange(20.0, 38.0 + 1e-9, 0.05)))
    fz = [s_ for s_ in st if s_["index"] == 0][0]
    sd = [s_ for s_ in st if s_["index"] == 1][0]
    r["arrival"] = diode_energy.run_one(GAMMA_PAPER, pot, fz["energy"], sd["energy"], fz["x"])
    r["steady_k80"] = steady_run(pot, K_SOFT, 50, np.arange(15, 41), 1200.0 if source == "beam" else 500.0)
    r["steady_k2100"] = steady_run(pot, K_STIFF, 300, np.arange(150, 251), 900.0 if source == "beam" else 450.0)
    r["seconds"] = time.time() - t0
    return r


def check(r):
    out = []
    pp = r["pinned_pair"]
    out.append((f"pinned fronts at k = 5 N/m: two minima and the saddle between them (Hessian indices)",
                pp["ok"] and [k[1] for k in pp["kinds"]] == [0, 0, 1],
                f"indices {[k[1] for k in pp['kinds']]} (expected [0, 0, 1]); lowest eigenvalues "
                f"{', '.join(f'{k[2]:.2e}' for k in pp['kinds'])} N/mm"))
    out.append(compare("pinned fronts at k = 5 N/m: energy change per unit advanced against -DeltaV", pp["drop"],
                       -r["potential"]["dV"], 1e-6, "translation invariance of a long uniform chain; the front tails "
                       "decay by more than 1e6 over 15 units at this k", "V of this example", relative=True, unit="mJ"))
    sens = r.get("k_c_reading")
    for dd, (lo, hi) in r["k_c_by_d"].items():
        extra = ""
        if sens and float(dd) == float(r["d"]):
            extra = "; reading of V: " + ", ".join(f"{name} gives {1000 * v:.1f} N/m" for name, v in sens.items())
        out.append((f"d = {dd} mm: pinned fronts end at k_c below the paper's smallest k (50 N/m)", hi < 0.050,
                    f"k_c {1000 * hi:.1f} N/m{extra}; paper's range 50-2500 N/m (SI p. 2)"))
    for label in ("k80", "k2100"):
        pr = r["front_profiles"][label]
        out.append((f"uniform chain, {label[1:]} N/m: no stationary point while the front advances 4 units",
                    pr["zeros"] == 0 and pr["ok"] and pr["lam_max"] < 0,
                    f"dE/dp between {pr['lam_min']:.4f} and {pr['lam_max']:.4f} mJ per unit (never zero); "
                    f"DeltaV = {r['potential']['dV']:.4f} mJ"))
    for label in ("k80", "k2100"):
        nu = r["nucleation"][label]
        out.append((f"uniform chain, {label[1:]} N/m: the front started at a free end crosses an index-1 saddle",
                    nu["converged"] and nu["kind"][1] == 1 and nu["all_unswitched"][1] == 0,
                    f"Newton from the continuum profile: {nu['kind'][0]}, lowest eigenvalue {nu['lowest']:.2e} N/mm, "
                    f"{nu['p_saddle']:.2f} units switched; barrier {nu['barrier']:.4f} mJ above the all-unswitched "
                    f"state (a minimum: index {nu['all_unswitched'][1]}); the continuum guess was {nu['guess_barrier']:.4f} mJ"))
    for interface, dd in r["diode"].items():
        # stationary points with the front within 10 units of the junction (between units 25 and 26): p in [15, 35]
        # in both directions; points outside belong to the start of the front at the far end of the chain
        near_f = [s_ for s_ in dd["forward"] if 15.0 <= s_["p"] <= 35.0]
        near_b = [s_ for s_ in dd["backward"] if 15.0 <= s_["p"] <= 35.0]
        far = [(round(s_["p"], 2), s_["kind"]) for s_ in dd["backward"] if not 15.0 <= s_["p"] <= 35.0]
        idx = sorted(s_["index"] for s_ in near_f)
        out.append((f"diode (interface spring {interface}), soft to stiff: one minimum and one index-1 saddle "
                    "with the front within 10 units of the junction", idx == [0, 1],
                    f"stationary points along the front coordinate: "
                    f"{[(round(s_['p'], 2), s_['kind']) for s_ in dd['forward']]}"))
        out.append((f"diode (interface spring {interface}), stiff to soft: no stationary point with the front within "
                    "10 units of the junction; relaxed fronts run out",
                    len(near_b) == 0 and min(dd["relaxed_backward_end_counts"]) > 49.5,
                    f"{len(near_b)} stationary points there" + (f"; elsewhere: {far} (the front more than 10 units "
                    "from the junction, at the stiff free end: the saddle for starting the front there)" if far else "")
                    + f"; {len(dd['relaxed_backward_end_counts'])} relaxations from fronts at 24-27 units with random "
                    f"perturbations end with {min(dd['relaxed_backward_end_counts']):.2f} to "
                    f"{max(dd['relaxed_backward_end_counts']):.2f} of 50 units switched"))
    bd = r["both_directions"]["junction, soft to stiff (frozen front, all switched)"]
    out.append(compare("junction barrier from the front coordinate against the same saddle found again", bd[0],
                       r["diode"]["soft"]["barrier"], 1e-9, "the same stationary points, solved twice; solver tolerance",
                       "this example", relative=True, unit="mJ"))
    arr = r["arrival"]
    a22 = arr["arrival"].get(22.0) or arr["arrival"].get("22.0")
    bar = r["diode"]["soft"]["barrier"]
    out.append(("diode at the paper's damping: energy above the frozen front when the front is 2 units before it, "
                "against the junction barrier (the front cannot cross with less)",
                a22 is not None and a22["H_minus_frozen"] < bar and arr["H_monotone"] and not arr["crossed"],
                f"H - E_frozen at p = 22: {a22['H_minus_frozen']:.3f} mJ (of which kinetic {a22['K']:.3f} mJ), barrier "
                f"{bar:.4f} mJ; the total energy H falls monotonically (largest rise {arr['largest_rise_of_H']:.1e} mJ); "
                f"the front stops at p = {arr['final_p']:.2f}"))
    for label in ("steady_k80", "steady_k2100"):
        st = r[label]
        out.append(compare(f"{label[7:]} N/m: energy dissipated by unit {st['mid_unit']} against DeltaV it releases",
                           st["dissipated_mid_unit"], st["dV"], 0.01, "steady pulse; the remainder is the transient "
                           "and the time sampling (25 steps of 2 us), below 1 %", "energy balance of Eq. 3",
                           relative=True, unit="mJ"))
        out.append(compare(f"{label[7:]} N/m: E/v against DeltaV/(2 gamma)", st["E_over_v"], st["dV_over_2gamma"], 1e-3,
                           "steady pulse; time step 2 us, below 1e-3", "p. 9726", relative=True, unit="mm^2/ms"))
    return out


def summary(r):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items() if k not in ("t", "X")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 10)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    return clean(r)


def pinned_path(pot, k=K_WEAK, n=N_PIN):
    """Minimum energy path of a pinned front advancing one unit: NEB with climbing image, then Newton on its top.

    Returns (front coordinate relative to the first minimum, energy relative to it) along the refined band.
    """
    from reconfig import neb, refine_saddle
    ch, pair = pinned_pair(pot, k, n)
    t = np.linspace(0, 1, 15)[:, None]
    res = neb(ch.landscape(), (1 - t) * pair["a"] + t * pair["b"], k=1.0, climb=True, ftol=1e-6, max_iter=20000)
    top, ok = refine_saddle(ch.landscape(), res.images[res.climbing], 1e-9)
    if not ok or abs(ch.E(top) - ch.E(pair["saddle"])) > 1e-8:
        raise RuntimeError("the band did not reach the saddle found by Newton")
    p0 = ch.switched_fraction(pair["a"]).sum()
    pp = np.array([ch.switched_fraction(x).sum() for x in res.images]) - p0
    return pp, np.array([ch.E(x) for x in res.images]) - ch.E(pair["a"])


def plot(results, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, aqua, ink, muted = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
    plt.rcParams.update({"axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    r = results["fig3a"] if "fig3a" in results else next(iter(results.values()))
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))
    # (a) barrier for a front to advance one unit, against k
    a = ax[0, 0]
    for src, col in (("fig3a", blue), ("beam", orange)):
        if src not in results:
            continue
        rows = np.array(results[src]["pin_rows"])
        a.plot(1000 * rows[:, 0], 1000 * rows[:, 1], color=col, lw=2,
               label="V from Fig. 3A" if src == "fig3a" else "V from our beam model (b = 5.4 mm)")
        kc = 1000 * results[src]["k_c"][1]
        a.axvline(kc, color=col, lw=1, ls=":")
    a.axvspan(50, 2500, color="#f0efec", zorder=0)
    a.text(60, a.get_ylim()[1] * 0.85 if a.get_ylim()[1] > 0 else 50, "paper's range of k", color=muted)
    a.set_xscale("log")
    a.set_xlim(0.4, 3000)
    a.set_xlabel("spring stiffness k (N/m)")
    a.set_ylabel("barrier for the front to advance one unit (uJ)")
    a.set_title("(a) A front is held in place only by very weak springs", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=8)
    # (b) energy as the front advances in a uniform chain
    b = ax[0, 1]
    pp, ee = pinned_path(P.get(r["source"], r["d"]))
    dV = r["potential"]["dV"]
    for j in range(4):           # the same path, one unit further each time (a uniform chain)
        b.plot(pp + j, 1000 * (ee - j * dV), color=orange, lw=2, label="k = 5 N/m: minimum energy path (NEB)" if j == 0 else None)
    pr = r["front_profiles"]["k80"]
    p = np.asarray(pr["p"])
    E = np.asarray(pr["E"])
    b.plot(p - p[0], 1000 * (E - E[0]), color=blue, lw=2, label="k = 80 N/m: lowest energy at each position")
    b.set_xlabel("front position: units switched since the start")
    b.set_ylabel("energy change (uJ)")
    b.set_title("(b) Uniform chain: downhill at the paper's k, hills at weak k", loc="left", fontsize=9)
    b.legend(frameon=False, fontsize=8)
    # (c) the diode
    c = ax[1, 0]
    dd = r["diode"]["soft"]
    for key, col, name in (("profile_fwd", blue, "switched from the soft end: front moving soft to stiff"),
                           ("profile_bwd", orange, "switched from the stiff end: front moving stiff to soft")):
        pr = dd[key]
        p = np.asarray(pr["p"])
        E = np.asarray(pr["E"])
        c.plot(p, 1000 * (E - E[0]), color=col, lw=2, label=name)
    c.set_xlabel("units switched")
    c.set_ylabel("energy change (uJ)")
    c.set_title("(c) Diode: a hill in one direction only", loc="left", fontsize=9)
    c.legend(frameon=False, fontsize=8, loc="lower left")
    # (d) dynamics of the diode: switched fraction against unit and time
    d_ = ax[1, 1]
    pot = P.get(r["source"], r["d"])
    ch = diode_chain(pot)
    t, X, _ = ch.simulate(ch.step_state(1), np.zeros(50), 600.0, dt=0.002, save_every=250, hold=(0, ch.x_s1))
    im = d_.imshow(ch.switched_fraction(X), aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                   extent=[0.5, 50.5, t[0], t[-1]])
    d_.axvline(25.5, color=muted, lw=1, ls="--")
    d_.set_xlabel("unit")
    d_.set_ylabel("time (ms)")
    d_.set_title("(d) Diode, started at the soft end: the front stops", loc="left", fontsize=9)
    d_.grid(False)
    fig.colorbar(im, ax=d_, label="fraction switched")
    fig.tight_layout()
    fig.savefig(folder / "landscape.png", dpi=130)
    plt.close(fig)
    demo_figure(r, folder)


def demo_figure(r, folder):
    """DEMO.md: stored energy against the distance the front has travelled, in both directions, and what happens."""
    import matplotlib.pyplot as plt
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    dd = r["diode"]["soft"]
    fig = plt.figure(figsize=(11.5, 4.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1])
    a = fig.add_subplot(gs[0])
    fw, bw = dd["profile_fwd"], dd["profile_bwd"]
    pf, Ef = np.asarray(fw["p"]), np.asarray(fw["E"])
    pb, Eb = np.asarray(bw["p"]), np.asarray(bw["E"])
    # both read in the direction of travel: distance travelled since the start of the curve
    a.plot(pf - pf[0], Ef - Ef[0], color=blue, lw=2.4, label="soft side first: the front runs into the stiff part")
    a.plot(pb - pb[0], Eb - Eb[0], color=orange, lw=2.4, label="stiff side first: the front runs into the soft part")
    for pp, EE, col, at in ((pf, Ef, blue, 25.5), (pb, Eb, orange, 24.5)):     # where each front meets the junction
        j = int(np.argmin(np.abs(pp - at)))
        a.plot(pp[j] - pp[0], EE[j] - EE[0], "s", ms=7, mfc=col, mec="white", mew=1.5)
    st = dd["forward"]
    jmin = int(np.argmin(np.abs(pf - [s_["p"] for s_ in st if s_["index"] == 0][0])))
    jsad = int(np.argmin(np.abs(pf - [s_["p"] for s_ in st if s_["index"] == 1][0])))
    for j in (jmin, jsad):
        a.plot(pf[j] - pf[0], Ef[j] - Ef[0], "o", ms=9, mfc="white", mec=blue, mew=2)
    a.annotate("stuck here (a valley)", (pf[jmin] - pf[0], Ef[jmin] - Ef[0]), xytext=(2.0, -1.9), color=ink, fontsize=8,
               arrowprops=dict(arrowstyle="-", color=muted))
    bar = Ef[jsad] - Ef[jmin]
    a.annotate(f"hill: {bar:.2f} mJ to climb", (pf[jsad] - pf[0], Ef[jsad] - Ef[0]), xytext=(22.0, -1.1), color=ink,
               fontsize=8, arrowprops=dict(arrowstyle="-", color=muted))
    a.annotate("", xy=(21.5, -3.0), xytext=(16.5, -1.7), arrowprops=dict(arrowstyle="-|>", color=muted, lw=1.2))
    a.text(13.8, -1.55, "downhill: energy is released", color=muted, fontsize=8)
    a.text(0.3, -5.05, "squares: the front reaches the junction", color=muted, fontsize=7.5)
    a.set_ylim(-5.3, 1.6)
    a.set_xlabel("distance the front has travelled (units)")
    a.set_ylabel("change of stored elastic energy (mJ)")
    a.set_title("Energy along the path of the signal", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    pot = P.get(r["source"], r["d"])
    ch = diode_chain(pot)
    for col, (left, hold, title) in enumerate(((True, 0, "started at the soft end: stops"),
                                               (False, 49, "started at the stiff end: passes"))):
        ax = fig.add_subplot(gs[col + 1])
        t, X, _ = ch.simulate(ch.step_state(1, left=left), np.zeros(50), 300.0, dt=0.002, save_every=250,
                              hold=(hold, ch.x_s1))
        ax.imshow(ch.switched_fraction(X), aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                  extent=[0.5, 50.5, t[0], t[-1]])
        ax.axvline(25.5, color=muted, lw=1, ls="--")
        ax.set_xlabel("unit (soft left, stiff right)")
        ax.set_ylabel("time (ms)")
        ax.set_title(title + "\n(dark: switched)", loc="left", fontsize=10)
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(folder / "demo.png", dpi=130)
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("fig3a", "beam", "both"), default="both")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="draw the figures from results/landscape_*.json")
    ap.add_argument("--check-only", action="store_true", help="run the checks on results/landscape_*.json")
    args = ap.parse_args()
    sources = ("fig3a", "beam") if args.source == "both" else (args.source,)
    if args.check_only:
        ok_all = True
        for s in sources:
            r = json.loads((HERE / "results" / f"landscape_{s}.json").read_text())
            print(f"--- potential: {s} (stored results)")
            for name, ok, detail in check(r):
                print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
                ok_all = ok_all and ok
        sys.exit(0 if ok_all else 1)
    if args.plot_only:
        stored = {s: json.loads((HERE / "results" / f"landscape_{s}.json").read_text()) for s in sources
                  if (HERE / "results" / f"landscape_{s}.json").exists()}
        plot(stored, HERE)
        print(f"saved {HERE / 'landscape.png'} and {HERE / 'demo.png'}")
        sys.exit(0)
    results, ok_all = {}, True
    for src in sources:
        r = run(src)
        results[src] = r
        print(f"--- potential: {src} (d = {r['d']} mm), {r['seconds']:.0f} s")
        print(f"k_c = {1000 * r['k_c'][0]:.2f}-{1000 * r['k_c'][1]:.2f} N/m; E_tot (mJ) "
              + ", ".join(f"N={N}: {v:.4f}" for N, v in r["E_tot"].items()))
        for label in ("k80", "k2100"):
            nu = r["nucleation"][label]
            print(f"  {label}: end-nucleation barrier {nu['barrier']:.4f} mJ at p = {nu['p_saddle']:.2f}; "
                  f"front energy {r['front_energy'][label]:.4f} mJ")
        for name, (fwd, bwd) in r["both_directions"].items():
            print(f"  {name}: barrier {fwd:.6f} mJ forward, {bwd:.6f} mJ backward")
        print(f"  diode barrier {r['diode']['soft']['barrier']:.4f} mJ (interface spring soft), "
              f"{r['diode']['stiff']['barrier']:.4f} mJ (stiff); arriving kinetic energy {r['steady_k80']['K']:.4f} mJ")
        res = check(r)
        for name, ok, detail in res:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        ok_all = ok_all and all(ok for _, ok, _ in res)
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / f"landscape_{src}.json").write_text(json.dumps(summary(r), indent=1))
    if args.plot:
        plot(results, HERE)
        print(f"saved {HERE / 'landscape.png'}")
    sys.exit(0 if ok_all else 1)
