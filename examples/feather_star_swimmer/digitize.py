"""Digitize the published raster curves with fixed plot coordinates.

Usage: python digitize.py /path/to/qing.pdf [--panel force|energy|all].
The companion data files contain only coordinate/value pairs.
"""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
COLORS = {
    "original": np.array([92, 120, 158]),
    "trimmed": np.array([156, 199, 216]),
    "treated": np.array([252, 190, 124]),
}
# Raster pixels in the cropped p. 3 render. The two rows are the points
# (u=0, value=0), (u=1, value at the highest labelled tick).
AXES = {
    "force": (124.5, 499.0, 535.5, 284.1, 2.0),
    "energy": (672.5, 590.3, 1049.5, 298.5, 20.0),
}


def panels(pdf):
    with TemporaryDirectory() as temp:
        prefix = Path(temp) / "qing"
        run(["pdftoppm", "-f", "3", "-l", "3", "-r", "235", "-png", str(pdf), str(prefix)],
            check=True)
        with Image.open(next(Path(temp).glob("qing-*.png"))) as page:
            return np.asarray(page.convert("RGB").crop((90, 300, 1915, 2030)))


def extract(image, panel, color):
    x0, y0, x1, y1, y_high = AXES[panel]
    rows = np.arange(int(y1) - 5 if panel == "energy" else 305,
                     594 if panel == "energy" else 572)
    # The rightmost centers have occasional JPEG halos. Use the adjacent
    # column up to and including the line itself, never the white margin.
    columns = np.arange(int(np.ceil(x0)) + 1, int(np.floor(x1)) + 1)
    selected = image[np.ix_(rows, columns)].astype(float)
    delta = np.linalg.norm(selected - color, axis=2)
    if panel == "force":
        delta[np.ix_(rows < 350, columns < 480)] = np.inf
    if panel == "energy":
        # Legend is below the energy curves here.
        delta[np.ix_(rows > 519, columns > 840)] = np.inf
    points = [(0.0, 0.0)]
    for column, distance in zip(columns, delta.T):
        good = distance < 23.0
        if np.any(good):
            weight = (23.0 - distance[good]) ** 2
            pixel_y = np.average(rows[good], weights=weight)
            points.append(((column - x0) / (x1 - x0),
                           y_high * (y0 - pixel_y) / (y0 - y1)))
    return np.array(points)


def jelly_tips(image):
    # Fig. 2H side-view raster coordinates. The plotting axes are scaled
    # separately in x and z. Keep all detected points since the two time
    # directions overlap in this projection.
    row0, row1 = 1267, 1445
    traces = {}
    windows = {"left": (606, 628), "lateral": (735, 754), "right": (861, 883)}
    for name, (col0, col1) in windows.items():
        region = image[row0:row1, col0:col1].astype(float)
        red, green, blue = np.moveaxis(region, -1, 0)
        if name == "lateral":
            mask = (red - green > 16) & (blue - green > 13) & (blue - green < 55)
        else:
            mask = (blue - red > 40) & (green - red > 35) & (blue > red)
        rows, cols = np.where(mask)
        x_mm = (cols + col0 - 743.6) / 1.794
        z_mm = (1336.9 - rows - row0) / 2.756
        traces[name] = np.column_stack([x_mm, z_mm])
    return traces


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--panel", choices=["force", "energy", "tips", "all"], default="all")
    arguments = parser.parse_args()
    image = panels(arguments.pdf)
    for panel in AXES:
        if arguments.panel not in (panel, "all"):
            continue
        for case, color in COLORS.items():
            points = extract(image, panel, color)
            unit = "N" if panel == "force" else "mJ"
            out = HERE / "data" / f"{panel}_{case}.csv"
            np.savetxt(out, points, fmt="%.7f", delimiter=",", header=f"u_bar,{panel}_{unit}",
                       comments="")
            print(panel, case, len(points), "raster columns", points[-1])
    if arguments.panel in ("tips", "all"):
        for arm, points in jelly_tips(image).items():
            np.savetxt(HERE / "data" / f"fig2h_{arm}.csv", points, fmt="%.5f",
                       delimiter=",", comments="", header="x_mm,z_mm")
            print("Fig. 2H", arm, len(points), "pixels", np.ptp(points, axis=0))


if __name__ == "__main__":
    main()
