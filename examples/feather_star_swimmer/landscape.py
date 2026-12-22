"""Scalar reconstruction on the observed normalized indentation path."""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter


HERE = Path(__file__).resolve().parent
CASES = ("original", "trimmed", "treated")


def read_panel(case, panel):
    return np.loadtxt(HERE / "data" / f"{panel}_{case}.csv", delimiter=",", skiprows=1).T


def load_force(case, smooth_width=25, raster_stride=1):
    u, measured = read_panel(case, "force")
    grid = np.linspace(0.0, 1.0, 412)
    # Preserve the observed start state. End extrapolation is less than one pixel.
    raw = PchipInterpolator(u[::raster_stride], measured[::raster_stride])(grid)
    # A few columns at overlapping curves sample JPEG color fringes.
    # Replace isolated spikes before fitting around each force extremum.
    median = median_filter(raw, size=9, mode="nearest")
    raw = np.where(np.abs(raw - median) > 0.015, median, raw)
    smoothed = savgol_filter(raw, smooth_width, polyorder=3)
    smoothed[0] = 0.0
    return PchipInterpolator(grid, smoothed, extrapolate=False)


def stationary(force):
    roots = np.unique(force.roots(extrapolate=False))
    work = force.antiderivative()
    return [
        {"u": float(u), "work_N": float(work(u) - work(0.0)),
         "curvature_N": float(force.derivative()(u)),
         "index": int(force.derivative()(u) < 0.0)}
        for u in roots
    ]


def force_extrema(force):
    grid = np.linspace(0.0, 1.0, 4001)
    values = force(grid)
    extrema = []
    for sign, kind in [(1, "max"), (-1, "min")]:
        # About two vertical raster pixels on panel B. Smaller ripples
        # are not resolved force extrema.
        indices, _ = find_peaks(sign * values, prominence=0.02)
        extrema.extend({"u": float(grid[i]), "force_N": float(values[i]), "type": kind}
                       for i in indices)
    return sorted(extrema, key=lambda event: event["u"])


def under_probe_load(force, load_N):
    """Stationary states of the scalar dead-load continuation."""
    w = force.antiderivative()
    return [{"u": float(u), "potential_N": float(w(u) - w(0) - load_N * u),
             "index": int(force.derivative()(u) < 0)}
            for u in np.unique(force.solve(load_N, extrapolate=False))]


def release(force, starts, dt_max=0.1):
    # Unit positive mobility per N defines a numerical descent clock.
    # The endpoints are the limits of the observed response.
    work = force.antiderivative()

    initial_slope = float(force.derivative()(0.0))

    def velocity(_time, y):
        restoring = force(min(y[0], 1.0)) if y[0] >= 0.0 else initial_slope * y[0]
        return [-float(restoring)]

    paths = []
    for start in starts:
        sol = solve_ivp(velocity, (0.0, 25.0), [start], max_step=dt_max,
                        rtol=1e-9, atol=1e-11)
        u = sol.y[0]
        energy = work(np.clip(u, 0.0, 1.0)) - work(0.0)
        paths.append({"start": float(start), "end": float(u[-1]),
                      "increases": float(max(0.0, np.max(np.diff(energy)))),
                      "t": sol.t, "u": u, "work": energy})
    return paths


def projected_analysis(force):
    points = stationary(force)
    maxima = [p for p in points if p["index"] == 1]
    starts = ([maxima[0]["u"] - 0.015, maxima[0]["u"] + 0.015]
              if maxima else [0.25, 0.75, 0.98])
    return points, force_extrema(force), release(force, starts)


if __name__ == "__main__":
    for name in CASES:
        curve = load_force(name)
        points, extrema, paths = projected_analysis(curve)
        print(name, points, extrema)
        print("releases:", [(p["start"], p["end"]) for p in paths])
        print("dimensionless-stroke work/N:", float(curve.integrate(0.0, 1.0)))
