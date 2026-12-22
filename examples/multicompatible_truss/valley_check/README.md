# Three-plate truss: the published valley shape in our model

A later check of the parent example, cited in the review (Supplementary Note on the plate trusses, Figure S3).

On the path from pose 1 to pose 2 of the three-plate truss, the curve of Ai et al. has an intermediate valley at
3.335 mJ. In the parent example the corresponding shape relaxes to an essentially strain-free one. Our planar model
lets bars and plates cross, so this check asks whether crossing plates explain the difference, and where the difference
otherwise comes from.

**Result.** The published valley shape relaxes in our model to a different, strain-free shape. Overlap of the plates
does not explain this.

Source of the joint coordinates: L. Ai, S. Yin, W. He, P. Zhang and Y. Li, "Easy-to-actuate multi-compatible truss
structures with prescribed reconfiguration", *Nat. Commun.* 15, 4886 (2024),
[doi:10.1038/s41467-024-49210-3](https://doi.org/10.1038/s41467-024-49210-3), source data of Supplementary Figs. 11a
and 12a (52 frames for each path), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The coordinates
in `results/authors_frames_global.npz` were read from those figure files and moved into our frame by a rigid fit on
the ground plate.

## The two shapes

Control: the three prescribed poses have zero energy (below 3e-26 J) and the barriers are 0.012664 J (1 to 2) and
0.031926 J (2 to 3), as in the parent example. The published valley frame (frame 36 of 52) has 3.28 mJ in our model
(3.335 mJ published) and a gradient of 0.022 N, so it is not an equilibrium here. Relaxed, it reaches 0 J at the shape
A1 of the parent example, 2.054 m away (norm over the 16 free joint coordinates).

| | plate B: x, y (m), angle | plate C: x, y (m), angle | elongations of the six bars (mm) |
|---|---|---|---|
| published valley | −2.06, 1.29, 31.3° | 0.03, 2.76, +5.4° | −1, +6, −44, +89, +130, −197 |
| A1 | −1.64, 1.86, 30.4° | 0.48, 2.76, −12.3° | all 0 |

Plate B shifts by 0.70 m almost without turning. Plate C turns by 18° (its centre moves 0.58 m, its farthest joint
0.98 m).

![The published valley shape and the shape it relaxes to](results/shapes.png)

## Does plate overlap explain it?

No. The outlines of the plates already overlap at the three designed poses and along the published path; the design
layers the plates. Relaxation adds no new overlapping pair of plates and no new bar across a plate (overlap of B and C
goes from 0.069 to at most 0.083 and ends at 0.024 m²). A penalty that keeps the overlap no larger than at the
published frame changes nothing. Forbidding any overlap of B and C ends elsewhere: 0.41 m from A1 and 2.4 m from the
published frame, with 0.5 mJ of strain.

## Does the plate model explain it?

No. Rigid plates, five-node plates with the reference point of the paper, the other diagonal or both diagonals, and
plate stiffnesses of 10 and 1000 N/m all relax to A1. Relaxations from 1,500 rigid-plate poses around the frame, and
from 150 random starts in the pin-joint model at each of four distances (0.05 to 0.6 m), find no minimum near the
published shape; the nearest end point is 1.6 m from it. Around A1 the energy changes very little along one direction
(lowest Hessian eigenvalue 0.0012 N/m), so even small forces, such as friction, can shift the shape.

## A possible reason (not established)

- At the published valley frame 99 % of the force is across the path of the frames. On a converged minimum-energy
  path that part is zero.
- The minimum-energy path computed here (steepest descent from both saddles) runs into A1 and back out along the soft
  direction. Published frames 1 to 35 lie within 0.07 m of it; frame 36, the valley, is 0.32 m from it.
- Continuing the 52 published frames with the nudged elastic band of this repository, with the paper's band stiffness
  of 0.5 N/m, lowers the dip from 3.0 to 2.2 mJ (2,000 steps), 0.84 (10,000), 0.42 (30,000) and 0.21 mJ (converged,
  0.50 m from A1); the first hump goes to the saddle value, 12.70 mJ. With 22, 52, 102 and 202 images the converged
  dip is 0.66, 0.21, 0.15 and 0.13 mJ.

This suggests that the published valley is a point of a path that had not fully relaxed in a very flat region. We do
not know the settings at which the paper's computation stopped, so this remains a possibility. Printed plate outlines,
friction and play in the joints are not modelled.

## How to run

From this folder, with the package installed or `PYTHONPATH` set to the repository's `src/`, in this order. Every
script writes into `results/` and overwrites the stored file of the same name.

| Command | What it does | Time |
|---|---|---|
| `python step0.py` | check the frames and the poses (uses the stored coordinates; see below) | 1 s |
| `python control.py` | barriers, and how the two shapes differ (`control_how.json`) | 25 s |
| `python nearby.py` | minima and stationary points near the published frame | 20 s |
| `python overlap.py` | plate outlines, overlap areas, the descent from the frame | 2 s |
| `python variants.py` | other plate models and overlap penalties | 10 s |
| `python band.py` | forces across the published path; continue it with the elastic band | 25 s |
| `python mep.py` | steepest-descent path and bands with 22 to 202 images | 5 min |
| `python figure.py` | `results/shapes.png` | 2 s |

To read the figure files again, download the source data of the paper, put `Supplementary Figure 11a.fig` and
`Supplementary Figure 12a.fig` in `source_data/` and run `step0.py` ([LARGE_FILES.md](LARGE_FILES.md)).
