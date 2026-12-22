"""Read the moving holder travel from Movie S2 before using Fig. 2C energies."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import check_output

import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = ("original", "trimmed", "treated")
CROP_X, WIDTH, HEIGHT = 330, 648, 1080


def read_frame(movie, time_s):
    raw = check_output(["ffmpeg", "-v", "error", "-threads", "1", "-ss", str(time_s),
                        "-i", str(movie), "-frames:v", "1",
                        "-vf", f"crop={WIDTH}:{HEIGHT}:{CROP_X}:0,format=gray",
                        "-f", "rawvideo", "-threads", "1", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH).astype(float)


def translation(early, late, y, span, displacement_range):
    cols = np.r_[284:315, 345:369]
    reference = early[y - span:y + span, cols]
    reference -= reference.mean()
    best_offset, best_score = 0, -np.inf
    for offset in displacement_range:
        region = late[y + offset - span:y + offset + span, cols].copy()
        region -= region.mean()
        score = np.sum(reference * region) / np.linalg.norm(reference) / np.linalg.norm(region)
        if score > best_score:
            best_offset, best_score = offset, score
    return best_offset, best_score


def scale_bar_px(image):
    assessed = image[1057:1069, 550:640]
    return int(np.max(np.sum(assessed > 220, axis=1)))


def track(movie):
    early = {t: read_frame(movie, t) for t in (5.5, 5.7, 5.9)}
    late = {t: read_frame(movie, t) for t in (25.0, 26.0, 27.0)}
    pixel_bar = scale_bar_px(early[5.7])
    records = []
    for row, name in enumerate(NAMES):
        y = [105, 460, 825][row]
        fixed_y = [293, 652, 1015][row]
        for t0, image0 in early.items():
            for t1, image1 in late.items():
                dy, quality = translation(image0, image1, y, 14, range(65, 100))
                fixed, fixed_quality = translation(image0, image1, fixed_y, 13, range(-4, 5))
                records.append((name, t0, t1, dy, fixed, quality, fixed_quality,
                                pixel_bar, (dy - fixed) * 20 / pixel_bar))
    return records


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    args = parser.parse_args()
    records = track(args.movie)
    out = HERE / "data" / "fixture_movie_s2.csv"
    np.savetxt(out, records, delimiter=",", fmt="%s", comments="",
               header="case,t0_playback_s,t1_playback_s,holder_px,datum_px,holder_correlation,datum_correlation,bar_px,stroke_mm")
    for name in NAMES:
        subset = np.array([r[-1] for r in records if r[0] == name])
        print(name, "Movie S2 stroke [mm]", np.median(subset), subset.min(), subset.max())
