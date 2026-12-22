"""The diode: the energy a front brings to the junction against the barrier there, for decreasing damping.

    python examples/signal_chain/diode_energy.py          # the paper's V, d = 17.5 mm (about 1 min)

What can carry the front over the junction saddle is the total mechanical energy H = E_static + K, which can only
fall (the held first unit does no work and the damping removes energy). The front crosses only if H is above the
saddle energy, so the number to compare with the barrier (saddle minus frozen front) is H - E_frozen when the front
arrives, not the kinetic energy alone. For each damping gamma, from the paper's 0.08 N s/m down by factors of 4 to
the stated lower limit, this script runs the diode (25 soft + 25 stiff units, unit 1 held at x = 0, as in run.py),
checks that H falls monotonically, and reports H - E_frozen when the front first reaches p = 20, 22 and 24 units,
the largest p reached, the outcome, and where the energy is at the largest p (static energy above the frozen front,
kinetic energy behind the front in the soft part, near the junction, and in the stiff part).

Energies in mJ; p is the number of switched units (statics.py). Writes results/diode_energy.json.
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import potential as P  # noqa: E402
import statics as S  # noqa: E402
from chain import GAMMA, K_SOFT, K_STIFF, Chain  # noqa: E402

GAMMAS = [GAMMA / 4 ** j for j in range(6)]      # 0.08 down to 7.8e-5 N s/m (the stated lower limit)
ARRIVAL = (20.0, 22.0, 24.0)


def diode(gamma, pot):
    return Chain(pot, np.array([K_SOFT] * 25 + [K_STIFF] * 24), gamma=gamma)


def unit_static(ch, x):
    """Static energy per unit: its on-site V and half of each spring to a neighbour (they sum to E)."""
    x = np.asarray(x)
    e = np.asarray(ch.pot.v(x)).copy()
    s = 0.5 * ch.k * np.diff(x) ** 2
    e[:-1] += 0.5 * s
    e[1:] += 0.5 * s
    return e


def run_one(gamma, pot, E_frozen, E_saddle, x_frozen, t_end=1500.0):
    ch = diode(gamma, pot)
    t, X, V = ch.simulate(ch.step_state(1), np.zeros(50), t_end, dt=0.002, save_every=25, hold=(0, ch.x_s1))
    E = np.asarray(jax.jit(jax.vmap(ch._energy))(jnp.asarray(X)))
    Kunit = 0.5 * ch.m * V ** 2                                    # mJ per unit
    H = E + Kunit.sum(axis=1)
    p = ch.switched_fraction(X).sum(axis=1)
    rise = float(np.max(np.diff(H)))
    out = dict(gamma=gamma, H_monotone=rise <= 1e-9, largest_rise_of_H=rise, arrival={})
    for pa in ARRIVAL:
        j = np.nonzero(p >= pa)[0]
        if len(j):
            j = j[0]
            out["arrival"][pa] = dict(t=float(t[j]), H_minus_frozen=float(H[j] - E_frozen),
                                      static_minus_frozen=float(E[j] - E_frozen), K=float(Kunit[j].sum()))
    jmax = int(np.argmax(p))
    out["largest_p"] = float(p[jmax])
    out["t_largest_p"] = float(t[jmax])
    # energy above the frozen front, unit by unit: on-site part, half of each neighbouring spring, kinetic part
    stat = unit_static(ch, X[jmax]) - unit_static(ch, x_frozen)
    regions = {"soft part behind the front (units 1-20)": slice(0, 20), "junction (units 21-30)": slice(20, 30),
               "stiff part (units 31-50)": slice(30, 50)}
    out["at_largest_p"] = dict(H_minus_frozen=float(H[jmax] - E_frozen), static_minus_frozen=float(E[jmax] - E_frozen),
                               regions={name: dict(static=float(stat[sl].sum()), kinetic=float(Kunit[jmax, sl].sum()))
                                        for name, sl in regions.items()})
    out["final_p"] = float(p[-1])
    out["crossed"] = bool(p[-1] > 45.0)
    out["H_end_minus_frozen"] = float(H[-1] - E_frozen)
    out["barrier"] = E_saddle - E_frozen
    return out


def main():
    pot = P.from_fig3a(17.5)
    ch0 = diode(GAMMA, pot)
    pr = S.profile(ch0, ch0.step_state(20), np.arange(20.0, 38.0 + 1e-9, 0.05))
    st = S.stationary_on_profile(ch0, pr)
    x_frozen = [s_["x"] for s_ in st if s_["index"] == 0][0]
    x_saddle = [s_["x"] for s_ in st if s_["index"] == 1][0]
    E_frozen = [s_["energy"] for s_ in st if s_["index"] == 0][0]
    E_saddle = [s_["energy"] for s_ in st if s_["index"] == 1][0]
    # what crossing asks for: the unstable direction of the saddle and the displacement from the frozen front
    w, vecs = np.linalg.eigh(ch0.hess(x_saddle))
    mode = vecs[:, 0] ** 2
    order = np.argsort(mode)[::-1]
    n90 = int(np.searchsorted(np.cumsum(mode[order]), 0.9) + 1)
    move = np.abs(x_saddle - x_frozen)
    saddle = dict(mode_weight_stiff_part=float(mode[25:].sum()), units_for_90_percent_of_mode=n90,
                  units_moving_more_than_1mm=int(np.sum(move > 1.0)), largest_move_mm=float(move.max()),
                  p_frozen=float(ch0.switched_fraction(x_frozen).sum()), p_saddle=float(ch0.switched_fraction(x_saddle).sum()))
    print(f"saddle: unstable mode has {100 * saddle['mode_weight_stiff_part']:.0f} % of its weight on the stiff units "
          f"(26-50), 90 % on {n90} units; from the frozen front to the saddle {saddle['units_moving_more_than_1mm']} units "
          f"move more than 1 mm (largest {saddle['largest_move_mm']:.2f} mm); p {saddle['p_frozen']:.2f} -> {saddle['p_saddle']:.2f}")
    rows = []
    for g in GAMMAS:
        r = run_one(g, pot, E_frozen, E_saddle, x_frozen)
        rows.append(r)
        arr = ", ".join(f"p = {pa:g}: {a['H_minus_frozen']:.3f} (K {a['K']:.3f})" for pa, a in r["arrival"].items())
        a = r["at_largest_p"]
        reg = "; ".join(f"{name}: static {v['static']:.3f}, kinetic {v['kinetic']:.3f}" for name, v in a["regions"].items())
        print(f"gamma = {g:.6g} N s/m: H falls monotonically: {r['H_monotone']} (largest rise {r['largest_rise_of_H']:.1e} mJ); "
              f"H - E_frozen on arrival [mJ] {arr}; barrier {r['barrier']:.4f} mJ; largest p {r['largest_p']:.2f} at "
              f"{r['t_largest_p']:.1f} ms, final p {r['final_p']:.2f} ({'crosses' if r['crossed'] else 'stops'}); "
              f"energy above the frozen front at the largest p: {a['H_minus_frozen']:.3f} mJ = {reg}", flush=True)
        if r["crossed"]:
            break
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "diode_energy.json").write_text(json.dumps(dict(saddle=saddle, runs=rows), indent=1))
    return rows


if __name__ == "__main__":
    main()
