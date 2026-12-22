"""The paper's mass-spring model of the jump (S5, Eqs. 15-25; main text p. 4, Eq. 2), transcribed and evaluated
with the paper's printed Delta E and Delta y_pole for design C and for the best design D, over the ranges of the
inputs the paper does not give: the masses m_i, m_o and the impact height h_imp (SETUP.md, "Estimated inputs").

    python studies/jump_model.py inputs   # the geometry volumes and the estimated inputs (a second)
    python studies/jump_model.py          # the jump heights over the ranges, with a one-at-a-time sensitivity
                                          # (about 1 min); writes results/jump_model.json

This is the paper's model, not a result of this example's finite elements: k_s = 2 Delta E / Delta y^2 (Eq. 2), the
spring precompressed by Delta y, m_i at h_imp, released at rest; m_i bounces with y_i = 0, v_i = -alpha v_i (Eq. 25);
alpha = 0.5 and c_d = 0.4 kg/s (p. 4); y_jump = max y_i(t). Units: SI inside, mm and mJ outside.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / ".." / ".." / "src"))
sys.path.insert(0, str(HERE))

R_I = 30.0                                     # mm, all prototypes (S2)
T_RING, W_RING = R_I / 30.0, R_I / 10.0        # mm (S2, Eqs. 6a-6c)
# printed values (p. 2-5): Delta E (mJ), Delta y_pole (mm), predicted and measured jump heights (mm)
CASES = {"C": dict(geom=(8.5, 60.0, 16.5, 90.0), dE=31.4, dy=20.89, predicted=41.4, measured=42.9),
         "D": dict(geom=(6.2, 80.0, 12.1, 82.0), dE=324.0, dy=31.7, predicted=275.0, measured=283.0)}
ALPHA, C_D, G = 0.5, 0.4, 9.81
# densities (g/cm^3): low = the paper's rubber density in its 3D simulations (S4.A, rho = 1000 kg/m^3); best = the
# same manufacturer's addition silicone Elite Transparent (safety data sheet, base, 1.08 g/cm^3; the sheets of Elite
# Double 8 and 32 give "not available"); high = 1.15, typical value for filled addition silicones, source needed
RHO = dict(low=1.00, best=1.08, high=1.15)
# h_imp read from Fig. S19 (PDF p. 26, 600 dpi): y_i at t = 0; C: 6.8 mm (+-3 px = +-0.3 mm), D: 14.4 mm (+-3 px =
# +-1.2 mm)
H_IMP = {"C": dict(low=6.5, best=6.8, high=7.1), "D": dict(low=13.2, best=14.4, high=15.6)}


def _shell_volume(R, eta, theta_deg, center, y_base):
    """Volume (mm^3) of a spherical shell of mid radius R, thickness R/eta, centre at height ``center``, cut by the
    plane z = y_base (the part above it)."""
    def cap(r):                                 # volume of the ball of radius r above the plane
        h = r - (y_base - center)
        return np.pi * h * h * (3 * r - h) / 3.0 if h > 0 else 0.0
    t = R / eta
    return cap(R + t / 2) - cap(R - t / 2)


def volumes(design):
    from reconfig.models.axisym_solid import actuator_geometry
    eta_i, th_i, eta_o, th_o = CASES[design]["geom"]
    Ro, Delta = actuator_geometry(R_I, eta_i, th_i, eta_o, th_o)
    yb = R_I * np.cos(np.deg2rad(th_i))
    v_in = _shell_volume(R_I, eta_i, th_i, 0.0, yb)
    v_out = _shell_volume(Ro, eta_o, th_o, Delta, yb)
    x7 = R_I * np.sqrt((1 - 1 / (2 * eta_i)) ** 2 - np.cos(np.deg2rad(th_i)) ** 2)
    x6 = R_I * np.sqrt((1 + 1 / (2 * eta_i)) ** 2 - np.cos(np.deg2rad(th_i)) ** 2)
    v_ring = np.pi * ((x6 + W_RING) ** 2 - x7 ** 2) * T_RING
    # rest heights of the inner cap's pole above the ground (the ring's bottom face, Fig. S1 "rigid surface")
    ground = yb - T_RING
    pole = {f: R_I * (1 + s / (2 * eta_i)) - ground for f, s in (("outer", 1), ("mid", 0), ("inner", -1))}
    return dict(R_o=Ro, Delta=Delta, V_inner_mm3=v_in, V_ring_mm3=v_ring, V_outer_mm3=v_out, pole_rest_height_mm=pole)


def inputs(design):
    v = volumes(design)
    mi = dict(low=RHO["low"] * v["V_inner_mm3"] * 1e-6, best=RHO["best"] * (v["V_inner_mm3"] + v["V_ring_mm3"]) * 1e-6,
              high=RHO["high"] * (v["V_inner_mm3"] + v["V_ring_mm3"]) * 1e-6)          # kg (g/cm^3 * mm^3 * 1e-6)
    mo = {k: RHO[k] * v["V_outer_mm3"] * 1e-6 for k in RHO}
    return dict(volumes=v, m_i_kg=mi, m_o_kg=mo, h_imp_mm=H_IMP[design])


def jump_height(dE_mJ, dy_mm, h_imp_mm, m_i, m_o, *, dt=2e-6, t_end=None):
    """Eqs. 15 and 25 integrated with the classical Runge-Kutta method; returns max y_i (mm)."""
    dE, dy, h = dE_mJ * 1e-3, dy_mm * 1e-3, h_imp_mm * 1e-3
    k = 2.0 * dE / dy ** 2
    L0 = 0.05 + dy                              # only L0 - L = dy enters; L (initial pole distance) is arbitrary here

    def f(Y):
        yi, yo, vi, vo = Y
        fs = k * (yo - yi - L0)
        fd = C_D * (vo - vi)
        return np.array([vi, vo, (fs + fd) / m_i - G, (-fs - fd) / m_o - G])

    Y = np.array([h, h + 0.05, 0.0, 0.0])
    ymax = h
    # the flight lasts about 2 sqrt(2 y / g); stop after the first landing following the highest point
    t_end = 2.5 * np.sqrt(2 * max(dE / ((m_i + m_o) * G), 1e-3) / G) + 0.05 if t_end is None else t_end
    for _ in range(int(t_end / dt)):
        v_prev = Y[2]
        k1 = f(Y)
        k2 = f(Y + 0.5 * dt * k1)
        k3 = f(Y + 0.5 * dt * k2)
        k4 = f(Y + dt * k3)
        Y = Y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if Y[0] < 0.0:
            Y[0] = 0.0
            Y[2] = -ALPHA * v_prev
        ymax = max(ymax, Y[0])
    return 1e3 * ymax


def main():
    from reconfig.checks import difference
    out = {}
    for d, c in CASES.items():
        inp = inputs(d)
        mi, mo, h = inp["m_i_kg"], inp["m_o_kg"], inp["h_imp_mm"]
        best = jump_height(c["dE"], c["dy"], h["best"], mi["best"], mo["best"])
        best_half = jump_height(c["dE"], c["dy"], h["best"], mi["best"], mo["best"], dt=1e-6)
        corners = [jump_height(c["dE"], c["dy"], h[a], mi[b], mo[e]) for a, b, e in
                   itertools.product(("low", "high"), repeat=3)]
        sens = {}
        for name, lo, hi in (("m_i", (h["best"], mi["low"], mo["best"]), (h["best"], mi["high"], mo["best"])),
                             ("m_o", (h["best"], mi["best"], mo["low"]), (h["best"], mi["best"], mo["high"])),
                             ("h_imp", (h["low"], mi["best"], mo["best"]), (h["high"], mi["best"], mo["best"]))):
            sens[name] = [jump_height(c["dE"], c["dy"], *lo), jump_height(c["dE"], c["dy"], *hi)]
        rng = (min(corners), max(corners))
        out[d] = dict(inputs=inp, y_best=best, y_best_half_dt=best_half, y_range=rng, corners=corners,
                      sensitivity=sens, paper_predicted=c["predicted"], paper_measured=c["measured"],
                      predicted_inside=bool(rng[0] <= c["predicted"] <= rng[1]),
                      measured_inside=bool(rng[0] <= c["measured"] <= rng[1]))
        print(f"design {d}: y_jump best {best:.1f} mm (dt halved {best_half:.1f}), range {rng[0]:.1f} to {rng[1]:.1f} mm;"
              f" sensitivity {json.dumps({k: [round(x, 1) for x in v] for k, v in sens.items()})}")
        for ref, src in ((c["predicted"], "paper's model, p. 4-5"), (c["measured"], "measured, p. 3-5")):
            name, detail = difference(f"design {d}: jump height of the paper's model with estimated m_i, m_o, h_imp",
                                      best, ref, "estimated inputs (masses from the stated geometry and an assumed "
                                      "density, h_imp read from Fig. S19); the paper's Delta E and Delta y_pole", src)
            print(f"  {name}: {detail}; ours over the range {rng[0]:.1f} to {rng[1]:.1f} mm: "
                  f"{'inside' if rng[0] <= ref <= rng[1] else 'outside'}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "jump_model.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "inputs":
        for d in CASES:
            print(d, json.dumps(inputs(d), indent=1))
    else:
        main()
