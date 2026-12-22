# Curved rod and rod assembly (RodOri)

This folder holds two related studies that share one rod model.

- **Curved rod** (Leanza et al.). A naturally curved strip is straightened between two clamps and then shortened. It
  first bows in a plane and later, at a second instability, leaves the plane and folds. The paper gives the second
  instability for several natural curvatures, measured force curves, and six such rods in a hexagonal unit that can
  be compressed and twisted.
- **Rod assembly** (J. Lee, Leanza and Zhao). Twelve rods of three kinds sit between two frames. They snap one after
  another, and stopping after a snap and unloading leaves the frame in one of four states with different heights,
  stiffness and resonance frequencies.

We model each strip as a framed elastic rod with clamped ends (32 intervals; 64 for the thresholds). We compute the
thresholds and equilibrium branches, the barrier between the two shapes of one rod at a fixed shortening, the six-rod
unit, and the assembly as the sum of its rods.

Sources: S. Leanza, J. Lee, L. Lu and R. R. Zhao, "Elastic Rod Origami (RodOri) for Programming Static and Dynamic
Mechanical Properties", *Science Advances* 12, eaed1774 (2026), doi:10.1126/sciadv.aed1774. J. Lee, S. Leanza and
R. R. Zhao, "Rod Origami (RodOri) Spring Metamaterials for Tunable Vibration Control via Tailored Structural
Instabilities", *Advanced Science* (2026), e76120, doi:10.1002/advs.76120.

![Geometry and loading of the two examples](setup.png)

## Run

From the top folder of the repository:

```bash
python -m pip install -e ".[jax,plot]"
python examples/rodori/run.py --plot                # all cases, 11 checks and figures (about 2 min)
python examples/rodori/run.py --check-only          # repeat the checks on the stored data (a few seconds)
python examples/rodori/run.py --check-only --plot   # redraw the figures from the stored data
```

The times are for a shared workstation with `OMP_NUM_THREADS=1` and `JAX_PLATFORMS=cpu`; JAX still uses a few
threads of its own. `run.py` overwrites the files in `data/` (`--data DIR` writes elsewhere) and ends with exit code 1
if a check fails. The checks are numerical, with limits in `expected.toml`. Differences from the papers are printed
without PASS or FAIL.

## Comparison with the papers

| Quantity | Here | Paper |
|---|---|---|
| **Curved rod** | | |
| Second instability, shortening &Delta;/L, 0.50 / 1.27 / 1.75 / 2.00 turns | 0.838 / 0.751 / 0.654 / 0.588 | theory: 0.839 / 0.752 / 0.654 / 0.588 (Fig. S3C) |
| Snap seen in the experiments | | none / about 0.65 / 0.63 / 0.50 (our readings of Fig. 2C) |
| Force at the first buckling (N) | 0.0788 | 0.078 theory, 0.048 measured |
| **Rod assembly** | | |
| Order of the three snaps | 1, 2, 3 | 1, 2, 3 |
| Shortening at the snaps (mm) | 165 / 173 / 186 | about 102 / 131 / 149 (our readings of Fig. 4b) |
| Stiffness of the deployed state (N/m) | 208,579 | 3,200 (Fig. 4c) |
| Three folded states that carry the frame weight | not found | at about 45 / 115 / 170 mm |

The thresholds differ from the paper's theory by at most 0.00091 in &Delta;/L. The snaps of the assembly come 37 to
63 mm later than on the published curve, and the deployed state is about 65 times stiffer.

We also read the paper's own assembly curve (a sum of measured single-rod curves) and applied the frame weight to it.
This gives the states at 0.17, 46.0, 119.2 and 171.9 mm, unloading slopes of 8.9, 6.1 and 7.5 N/m (paper: 9.22, 6.79,
8.17), and frequencies of 2.54, 2.10 and 2.33 Hz for a 35 g frame (paper: 2.59, 2.16, 2.25). This checks our reading
of their reconstruction. It is not an independent prediction.

![Force curves of single rods, in newtons](fig2c_dimensional.png)

## Added here: barriers and the six-rod unit

![Branches of one rod and the barrier at a shortening of 0.73](landscape.png)

For the 1.27-turn rod held at &Delta;/L = 0.73 we find the outward-bowed minimum, the folded minimum and the
transition state between them (one unstable direction). Folding costs 0.126 mJ and unfolding 18.13 mJ with 48
intervals; with 32 intervals the values are 0.120 and 18.12 mJ. The review quotes the values with 48 intervals. Both
signs of the unstable direction relax to the two minima. The relaxation shows where the states lead; it is not a
collision-free motion.

![Shapes of one rod and of the six-rod unit](snapshots.png)

In the six-rod unit, held to the symmetry of the hexagon, the torque needed to twist the top frame changes sign at
65.3&deg;. This state has one unstable direction and lies 4.15 mJ above the straight unit. The branch with a prescribed
twist folds at 150.6&deg;. We do not know which state the unit reaches beyond that fold
([clearances and torque](assembly.png)).

## Known differences and limits

- The experiments on single rods snap at smaller shortening than the second instability (about 0.65 against 0.752 at
  1.27 turns), and their forces on unloading differ. The model has perfect geometry and ideal clamps. We did not
  reproduce the paths after the snap.
- The paper's theory puts the second instability at smaller shortening as the natural curvature grows. In our model
  this holds on one of the two bows of equal energy. On the other bow it is at 0.890, 0.913, 0.923 and 0.927
  (32 intervals).
- The paper's loading calculation uses half a rod with a small pre-twist. Ours uses the whole rod.
- We did not establish the folded route of the six-rod unit at 1.27 turns that Fig. 2D of the paper shows. The unit is
  restricted to six equal rods, and contact is only screened from the distances between rod segments.
- For the assembly we did not find the three folded states, and we have not established the cause of this or of the
  other differences. Summing single rods leaves out contact between rods and the motions of the frame, and the model
  has no clamp compliance. The published assembly curve alone cannot tell errors of the single rods from errors of
  the sum.

## Checks

| Check | Computed | Reference and limit |
|---|---:|---|
| Bending (two axes) and twist energy over the closed form | 1 to 7e-16 | 1, limit 1e-10 |
| First buckling force | 0.07880 N | Euler 0.07827 N, limit 0.0009 N |
| Reaction force against the energy difference | 6.1e-11 (relative) | limit 1e-6 |
| Thresholds, 48 against 64 intervals | 0.00043 | limit 0.002 in &Delta;/L |
| Smaller barrier, 32 against 48 intervals | 0.0058 mJ | limit 0.02 mJ |
| States reached by the two signs of the unstable direction | 2 | 2 |
| Unstable directions of minimum / transition state / minimum | 0 / 1 / 0 | exact |
| Endpoint of repeated relaxations, up to the mirror images of the rod | below 1e-12 m | limit 1e-6 m |
| Crossing distance of two made-up crossing segments | 0 | limit 1e-12 m |

## Files

| File | Content |
|---|---|
| `run.py` | entry point: all cases, checks, stored data, figures |
| `rod.py` | the rod energy, its derivatives and the rod data of both papers |
| `paths.py` | branches, branch switching, downhill relaxation |
| `assembly.py`, `contact.py` | six-rod unit and assembly sums; distances between segments |
| `digitize.py` | the values read from the papers' figures (pixel positions and axes) |
| `figures.py` | the figures |
| `expected.toml` | reference value, tolerance and reason of each check |
| `data/` | branches (CSV), full shapes (NPZ), digitized curves, `summary.json` |
| `SETUP.md`, `SETUP_CARD.md`, `DEMO.md` | inputs and assumptions; one-page summary; short walk through |
| `*.png` | figures, drawn from our results and from values read off the papers' figures |

A test that runs in seconds is `tests/test_rodori.py`.
