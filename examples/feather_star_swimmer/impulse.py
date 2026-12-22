"""Prescribed-motion comparison of vertical impulse from four idealized fins."""
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

from track_movie import HINGES, PERIOD_S, SCALE_MM_PER_PIXEL


HERE = Path(__file__).resolve().parent
DENSITY = 1000.0
FIN_SPAN_M = 0.045
FIN_CHORD_M = 0.0205
DOWN_TIME_FACTOR = 0.8


def baseline(fps=24):
    raw = np.loadtxt(HERE / "data" / f"jelly_tips_{fps}fps.csv", delimiter=",", skiprows=1)
    t = raw[:, 0]
    tips = raw[:, 1:].reshape(-1, 2, 2)
    shift = tips - HINGES
    angle = np.arctan2(-shift[:, :, 1], np.abs(shift[:, :, 0]))
    # Comparable filter widths for the three sampling rates.
    window = {12: 5, 24: 7, 36: 11}[fps]
    mean_angle = savgol_filter(angle.mean(axis=1), window, 3)
    rest = np.mean(mean_angle[(t < 0.025) | (t > 0.365)])
    mean_angle[(t < 0.010) | (t > 0.390)] = rest
    return PchipInterpolator(np.r_[t, PERIOD_S], np.r_[mean_angle, rest]), t, tips, angle


def stroke(fps=24, samples=1601):
    history, _, _, _ = baseline(fps)
    turn = history.x[np.argmin(history(history.x))]
    end_down = DOWN_TIME_FACTOR * turn
    recovery_factor = (PERIOD_S - end_down) / (PERIOD_S - turn)
    segment_times = np.r_[np.linspace(0.0, turn, samples), np.linspace(turn, PERIOD_S, samples)[1:]]
    candidate_t = np.where(segment_times <= turn, segment_times * DOWN_TIME_FACTOR,
                           end_down + (segment_times - turn) * recovery_factor)
    t = segment_times
    theta = history(t)
    angle_rate = history.derivative()(t)
    warp_factor = np.where(t <= turn, DOWN_TIME_FACTOR, recovery_factor)
    return (
        {"t": t, "theta": theta, "rate": angle_rate, "split": turn},
        {"t": candidate_t, "theta": theta, "rate": angle_rate / warp_factor, "split": end_down},
    )


def four_fin_normal_drag(theta, rate, moment=None):
    # r^2 appears from normal speed of a point r from the hinge.
    if moment is None:
        moment = FIN_CHORD_M * FIN_SPAN_M ** 3 / 12
    return -2 * DENSITY * moment * np.cos(theta) * rate * np.abs(rate)


def integrate(segment):
    time, theta, rate, split = (segment[key] for key in ("t", "theta", "rate", "split"))
    force = four_fin_normal_drag(theta, rate)
    i = np.argmin(np.abs(time - split))
    down = trapezoid(force[:i + 1], time[:i + 1])
    back = trapezoid(force[i:], time[i:])
    # Two alternatives with unknown scaling factored out. Linear normal
    # drag cancels on every closed reciprocal angle path. The added-force
    # impulse is the endpoint change of a periodic fluid momentum model.
    linear_integral = trapezoid(-np.cos(theta) * rate, time)
    momentum_per_mass = -FIN_SPAN_M * np.cos(theta) * rate
    added_integral = momentum_per_mass[-1] - momentum_per_mass[0]
    return {"down_Ns_per_Cd": float(down), "recovery_Ns_per_Cd": float(back),
            "net_Ns_per_Cd": float(down + back),
            "linear_integral": float(linear_integral), "added_integral_s_inv_m": float(added_integral),
            "pivot_angle_range_deg": np.degrees([theta.min(), theta.max()]).tolist(),
            "max_tip_speed_m_s": float(FIN_SPAN_M * np.max(np.abs(rate))),
            "turning_time_s": float(split), "duration_s": float(time[-1] - time[0])}


def span_error():
    radius = np.linspace(0, FIN_SPAN_M, 4097)
    b = FIN_CHORD_M * (1 - radius / FIN_SPAN_M)
    exact = FIN_CHORD_M * FIN_SPAN_M ** 3 / 12
    quadrature = trapezoid(b * radius ** 2, radius)
    return float(abs(quadrature / exact - 1.0))


def movie_summary(fps=24):
    angle, time, tips, raw_angle = baseline(fps)
    y = tips[:, :, 1] * SCALE_MM_PER_PIXEL
    travel = y.max(axis=0) - y.min(axis=0)
    dense = np.linspace(0.0, PERIOD_S, 5001)
    rate = angle.derivative()(dense)
    return {
        "vertical_travel_mm": travel.tolist(),
        "tip_time_correlation": float(np.corrcoef(y.T)[0, 1]),
        "peak_down_rate_ms": float(dense[np.argmin(rate)] * 1000),
        "peak_up_rate_ms": float(dense[np.argmax(rate)] * 1000),
        "rest_to_lower_deg_each": np.degrees(raw_angle.max(axis=0) - raw_angle.min(axis=0)).tolist(),
    }


if __name__ == "__main__":
    print("Movie S3:", movie_summary())
    print("Relative span quadrature error:", span_error())
    print("Baseline and candidate figures both include snapthrough and recovery.")
    for fps in (12, 24, 36):
        for name, segment in zip(("baseline", "candidate"), stroke(fps)):
            print(fps, name, integrate(segment))
