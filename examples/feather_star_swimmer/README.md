# Swimmer arm: how trimming and heating change the resting shapes

Qing et al. built a soft swimmer that moves four arms like a feather star. The arms are a polyester ribbon frame on a
soft pneumatic actuator. They cut beams out of the frame and heat treated it so that it returns after each stroke,
measured the force needed to push the frame on a fixture, and filmed the swimmer under water.

We do three things with their data. We integrate the measured force along the fixture path to get the work and the
resting positions on that path. We compute the stable shapes and transition states of one arm taken alone, as two rods
with clamped roots and a common pinned tip. And we take the arm angle from their movie and compare two timings of the
same stroke with a simple drag model. The transition states are not in the paper.

Source: H. Qing, Y. Zhu, J. Guo, et al., "Minimal-Actuation Feather Star-Inspired Soft Swimmers for Multimodal 3D
Maneuverability", *Science Advances* 12, eaeg9211 (2026), doi:10.1126/sciadv.aeg9211.

![The fixture, the model of one arm and the fin](results/setup.png)

## Run

From the top folder of the repository:

```bash
python -m pip install -e ".[jax,plot]"
python examples/feather_star_swimmer/run.py               # everything below, 30 checks and figures (about 3 min)
python examples/feather_star_swimmer/run.py --skip-rod    # force curves and stroke only (a few seconds)
python examples/feather_star_swimmer/run.py --check-only  # repeat the checks on the stored result
python examples/feather_star_swimmer/run.py --plot-only   # redraw the figures from the stored result
```

The times are for a shared workstation with `OMP_NUM_THREADS=1` and `JAX_PLATFORMS=cpu`; JAX still uses a few
threads of its own. `run.py` overwrites the files in `results/` (with `--skip-rod` it writes a separate summary,
`summary_quick.json`). The checks are numerical, with limits in `expected.toml`. Differences from the paper are printed
without PASS or FAIL.

## Comparison with the paper

The force and energy curves of the paper (Figs. 2B and 2C) are our digitizations. The fixture travel, about 30 mm, is
read from Movie S2.

| Quantity | Here | Paper |
|---|---|---|
| Resting positions on the fixture path: original / trimmed / treated frame | 2 / 2 / 1 | the same (Fig. 2C) |
| Shape of the work curves, after fitting one stroke length to each | RMS difference 0.036, 0.063, 0.017 mJ | Fig. 2C |
| Work at the end of the travel: original / trimmed / treated (mJ) | 17.01 / 9.17 / 15.40 | 19.19 / 12.15 / 17.38 (Fig. 2C) |
| Vertical travel of the left / right arm tip in the jelly stroke (mm) | 48.8 / 47.6 (tracked in Movie S3) | 59.9 / 58.8 (Fig. 2H) |

So the work curves have similar shapes, but ours end 2 to 3 mJ, or 11 to 25 %, lower. The second minimum persists
after trimming the central beams and disappears after heat treatment, as in the paper's account of the fabrication.

![Fixture force, work along the path, and the treated frame under a probe force](results/landscape.png)

## Added here

**One arm as two rods.** Two straight strips are clamped at their roots and joined at a pinned tip. We find four
stable shapes and four transition states (states with one unstable direction) on meshes of 8, 12 and 24 elements per
strip. Two stable shapes have the tip raised or lowered by 16.1 mm (energy 2.0426 EI/L). Two have the tip level with
the clamps and one strip bent up, the other down (2.8070). All four transition states have energy 2.8910. Each joins a
raised or lowered shape to one of the two level shapes. The flat planar state has three unstable directions. Tip height
alone cannot tell the two level shapes apart; the height difference between the strip midpoints can.

![Four stable shapes and four transition states of the pin-joined arm](results/swimmer_transition_graph.png)

The routes were not tested on the published swimmer. Its frame members, welded joint, heat treatment and actuator are
not in this model.

**Stroke timing.** With four rigid fins, quadratic normal drag and the same angle path and period, reaching the lowest
pose 20 % sooner raises the upward impulse over one cycle from 2.58 to 4.64 mN&middot;s per unit drag coefficient.
Pressure and work are not compared, so this is not a comparison at equal input. A single fin in a lattice Boltzmann
immersed-boundary solver at low Reynolds number gives the same ranking, with a baseline impulse close to zero; that
solver is not part of this repository.

![Tip motion and impulse](results/jelly.png)

[RESULTS.md](RESULTS.md) gives all the numbers and their mesh and sampling checks.

## Known differences and limits

- The work along the fixture path is lower than the paper's curve by the amounts above. The stroke length that would
  make them agree is 33.8 to 40.5 mm, against 30.0 to 30.7 mm tracked in Movie S2. We have not established the cause.
- The vertical tip travel from the movie is about 11 mm less than in Fig. 2H. We did not rescale either.
- The fixture path is one coordinate. It does not capture the 16 states of the original four-arm frame in Fig. S6.
- The arm model is an isolated, pin-joined arm with straight stress-free strips. It is compared with Fig. 2D only by
  the look of the shapes. Fig. S9 reports that the number of stable shapes of the assembled frame depends on the arm
  length, which this model cannot show.
- Young's modulus is not reported, so arm energies are in units of EI/L and there is no force scale.
- The drag model has no wake, no interaction between fins, no added-mass history and no buoyancy.

## Repeating the digitizations

The stored values are in `data/`. To repeat them you need your own copies of the article PDF and of Movies S2 and S3,
plus `pdftoppm` and `ffmpeg`. From this folder:

```bash
python digitize.py article.pdf
python track_fixture.py aeg9211_movie_s2.mp4
for fps in 12 24 36; do python track_movie.py aeg9211_movie_s3.mp4 --fps "$fps"; done
```

## Files

| File | Content |
|---|---|
| `run.py` | entry point: work curves, stroke, arm model, checks and figures |
| `landscape.py` | force curves, resting positions and releases along the fixture path |
| `impulse.py` | the recorded stroke and the drag model |
| `arm_pair.py`, `arm_string.py` | two-rod model of one arm; height sweeps and string method |
| `swimmer_stationary_graph.py`, `swimmer_transition_plot.py` | search for stable shapes and transition states; its figure (both called by `run.py`) |
| `plots.py` | the other figures |
| `ibm_compare.py` | plots the stored single-fin fluid histories |
| `digitize.py`, `track_fixture.py`, `track_movie.py` | readings from the paper's figure and movies |
| `expected.toml` | reference value, tolerance and reason of each numerical check |
| `data/` | digitized force and energy curves and tracked points |
| `results/` | `summary.json`, curves, shapes, paths and figures |
| `RESULTS.md`, `SETUP.md`, `SETUP_CARD.md`, `DEMO.md` | full results; geometry and sources; one-page summary; short walk through |
| `FUNCTIONAL_PROTOCOL.md` | the stroke comparison, fixed before the force was evaluated |

A test that runs in seconds is `tests/test_feather_star_swimmer.py`.
