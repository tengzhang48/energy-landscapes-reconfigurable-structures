"""Digitize the first side-view arm tips in Movie S3 from the official MP4."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import check_output

import numpy as np


HERE = Path(__file__).resolve().parent
START_S = 7.15
PERIOD_S = 0.4
SLOW_MOTION = 20
CROP_X, CROP_Y, WIDTH, HEIGHT = 420, 100, 540, 285
SCALE_MM_PER_PIXEL = 20 / 68
# Approximate left/right hinge in the cropped front view, read at rest.
HINGES = np.array([[176, 131], [367, 132]])


def track(movie, fps):
    raw_video = check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-ss", str(START_S),
        "-i", str(movie), "-t", str(PERIOD_S * SLOW_MOTION),
        "-vf", f"fps={fps},crop={WIDTH}:{HEIGHT}:{CROP_X}:{CROP_Y},format=gray",
        "-f", "rawvideo", "-threads", "1", "-",
    ])
    video = np.frombuffer(raw_video, np.uint8).reshape(-1, HEIGHT, WIDTH)
    records = []
    for i, frame in enumerate(video):
        xy = []
        for x0, x1, quantile in [(10, 132, 0.02), (422, 517, 0.98)]:
            y, x = np.where(frame[25:235, x0:x1] > 26)
            if x.size < 5:
                xy.extend([np.nan, np.nan])
                continue
            near = np.abs(x - np.quantile(x, quantile)) < 3
            xy.extend([np.mean(x[near]) + x0, np.mean(y[near]) + 25])
        records.append([i / fps / SLOW_MOTION, *xy])
    return np.asarray(records)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("movie", type=Path)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    data = track(args.movie, args.fps)
    good = np.all(np.isfinite(data), axis=1)
    np.savetxt(HERE / "data" / f"jelly_tips_{args.fps}fps.csv", data[good], delimiter=",",
               fmt="%.7f", comments="",
               header="time_s,left_x_px,left_y_px,right_x_px,right_y_px")
    print(f"{good.sum()} of {len(data)} samples with both tips found")


if __name__ == "__main__":
    main()
