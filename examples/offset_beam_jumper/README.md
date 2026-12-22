# Offset strip: choosing which side to push

Guo et al. built an insect-scale jumper around a spring-steel strip that is buckled between two clamps. Offsetting one
clamp vertically (by v) makes the strip easier to push out of its shape on one side, the low-energy-barrier side
(LES), than on the other (HES). They mapped which clamp positions leave two stable shapes, measured the push force and
stroke for offsets up to half the strip length, and compared these with finite element simulations.

We model the strip as a planar inextensible elastica with both clamps fixed and a frictionless point tip pushing
10 mm from one clamp. For each offset we compute the two resting shapes, the two transition states between them, the
way down from each transition state, and the response to each push up to the point where the shape loses stability.
The paper does not compute the transition states and barriers.

Source: Q. Guo, Y. Sun, T. Zhang, et al., "Bistable Insect-Scale Jumpers with Tunable Energy Barriers for Multimodal
Locomotion", *Advanced Science* 11, 2404404 (2024), doi:10.1002/advs.202404404. Figure 2, methods and Supplementary
Texts 1 and 2.

![Clamps, strip and push positions](setup.png)

## Run

From the top folder of the repository (NumPy, SciPy and Matplotlib; no JAX):

```bash
python -m pip install -e ".[plot]"
python examples/offset_beam_jumper/run.py          # all states, paths and pushes, 55 checks, comparisons (about 1 min)
python examples/offset_beam_jumper/run.py --plot   # the figures from the stored result (a few seconds)
```

Times are for one CPU core of a shared workstation. `run.py` overwrites the files in `results/` and ends with exit
code 1 if a check fails. The checks are numerical: derivatives, symmetry, the closed-form elastica, and refinement of
the basis and the step (limits in `expected.toml`). The differences from the paper are printed without PASS or FAIL,
because an inextensible strip with a point tip is not the same setup as the paper's simulation or experiment.

## Comparison with the paper

The paper's values are our readings of its Figure 2 (about 0.01 N and 0.3 mm); see [SETUP.md](SETUP.md). Where two
values are given, they are finite elements / measured.

| Quantity | Here | Paper |
|---|---|---|
| Stability of the tested clamp positions (Fig. 2C, 20 markers) | 19 agree | measured |
| Phase boundary (Fig. 2C) | RMS difference 0.40 percentage points of v/S | theory line |
| Peak force, level clamps, either side (N) | 0.522 | 0.580 / 0.588 (LES), 0.571 / 0.592 (HES) |
| Peak force, offset half the length, LES (N) | 0.094 | 0.102 / 0.090 |
| Peak force, offset half the length, HES (N) | 0.524 | 0.571 / 0.502 |
| Stroke at loss of stability, level clamps (mm) | 13.85 | 14.40 / 14.55 |
| Stroke, offset half the length, LES (mm) | 3.42 | 4.05 / 3.30 |
| Stroke, offset half the length, HES (mm) | 20.53 | 20.85 / 18.15 |
| Peak force, all six offsets, both sides | | ours is 10.0 % to 7.7 % below finite elements, and 11.8 % below to 4.3 % above measured |
| Central push: force (N) and stroke (mm) | loses stability at 0.111 N after 0.48 mm | peak of about 0.57 / 0.52 N at about 33 / 30 mm |

The one marker that differs is at h/S = 0.40, v/S = 0.60, reported as one stable shape. Our boundary there is 0.21
percentage points above it.

![Reaction curves and comparison with the reported peaks and strokes](response.png)

The root-mean-square differences between our force curves and the digitized finite element curves of Figs. 2E and 2F
are 0.071 and 0.054 N (LES, HES) with level clamps and 0.027 and 0.048 N with the offset of half the length. The
digitized centrelines of Fig. 2D agree with our resting shapes and our shapes at loss of stability to 0.26 to
0.38 mm RMS. Our largest section stress in these shapes is 5.8 to 7.8 % below the printed von Mises maxima
([shape overlays](shapes_comparison.png)).

## Added here: transition states and barriers

![Unloaded routes, and barriers and push work against offset](landscape.png)

With h/S = 0.40 and both clamps fixed, the two resting shapes have equal energy at every offset: a half turn combined
with reversal of the strip maps one on the other. We find two routes between them, each over a transition state with
one unstable direction. The two signs of that direction lead down to the two resting shapes.

| v/S | Push | Barrier of the route (mJ) | Peak force (N) | Stroke at peak (mm) | Stroke at loss of stability (mm) | Work up to there (mJ) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | LES or HES | 4.367 | 0.522 | 8.31 | 13.85 | 4.471 |
| 0.50 | LES | 0.205 | 0.094 | 2.69 | 3.42 | 0.2047 |
| 0.50 | HES | 5.844 | 0.524 | 6.04 | 20.53 | 5.856 |

Under force control the strip loses stability at the force peak. Under displacement control it stays stable through the
peak, up to a later fold. Continuing the branch beyond the fold brings the force back to zero at the transition state
of that route. For the HES push at v/S = 0.50 this state lies 7.9 mm back in stroke.

![Shapes: resting shape, force peak, fold, transition state and the other resting shape](snapshots.png)

With the LES tip held 0.01 or 0.02 mm past its fold at v/S = 0.50, the strip relaxes to the other resting shape and
releases 0.205 mJ. With the HES tip held past its fold, the other resting shape would cross the pusher shaft 16.28 mm
below the tip, so we did not compute the end of that snap. The overlap is 3.47 mm for either push with level clamps.
If the tip is withdrawn at the peak or at the fold, the strip returns to the starting shape.

The second stable shape disappears at the phase boundary ([phase diagram](phase.png)); at h/S = 0.40 this is at
v/S = 0.6021.

The paper reports that the extra trigger pressure of its robot falls from about 20 to 8 kPa as the offset goes from
30 % to 50 % (Fig. 3I). Our low-side push force also falls with offset. We do not model the pneumatic actuator.

## Known differences and limits

- **Central push not reproduced.** Our strip loses stability by moving sideways at 0.111 N and 0.48 mm. If the shape
  is kept mirror symmetric, the force reaches 1.095 N at 22.46 mm on a branch that is unstable to lopsided shapes. On
  one lopsided branch the force falls at once and a fold follows near 46.24 mm at 0.008 N. The paper reports about
  0.57 N (finite elements) and 0.52 N (measured) at about 33 and 30 mm. The paper does not give the tip radius,
  contact settings, initial gap or loading details for this case, and we have not established the cause.
- **Strokes differ more than peak forces at some offsets.** Ours are 15.5 % below to 0.1 % above the finite element
  strokes, and 9 % below to 23 % above the measured strokes.
- **The push position matters.** Moving the tip by 1 mm either way at v/S = 0.50 changes the LES peak to 0.078 to
  0.114 N and its stroke to 2.80 to 4.14 mm, and the HES peak to 0.468 to 0.597 N and its stroke to 18.09 to
  23.11 mm.
- The shapes at the force peak differ from the paper's finite element shapes by 3.6 to 10.2 mm RMS, much more than
  the resting and fold shapes.
- The model has no gravity, no plate stiffness across the width, no axial or shear strain and no self-contact. The
  routes are those we found in the plane with both clamps fixed. This is not a proof that no other route exists.

## Numerical checks

At v/S = 0.50, a direct root search from five starts finds each transition state. A projected string method converges
on the low route. On the high route its residual stays above 1 after 150 iterations, although its highest image still
starts a Newton iteration that reaches the transition state. The downhill paths establish the two connections without
the string. Going from 40 to 56 sine modes changes the peak forces by at most 0.000081 N and the fold strokes by at
most 0.0005 mm. The push work up to the fold agrees with the rise in strain energy to 2.2 &times; 10<sup>-7</sup> mJ.

## Files

| File | Content |
|---|---|
| `run.py` | entry point: runs all cases, checks them, prints the comparisons, writes `results/` |
| `elastica.py` | energy of the strip, its derivatives, clamp conditions, paths downhill |
| `mechanics.py` | resting shapes, transition states, pushes with contact, closed-form elastica |
| `string_path.py` | projected string method between the two resting shapes |
| `figures.py` | the figures |
| `digitize.py`, `fig2_readings.json` | how the paper's Figure 2 was read, and the values read |
| `expected.toml` | reference value, tolerance and reason of each numerical check |
| `results/` | `checks.txt` (printed output), `summary.json`, `states.csv`, `probe_paths.csv`, `model.json.gz` |
| `SETUP.md`, `SETUP_CARD.md`, `DEMO.md` | model and inputs; one-page summary; a short walk through the result |
| `*.png` | figures, drawn from our results and from values read off the paper's figures |

A test of the model that runs in seconds is `tests/test_offset_beam_jumper.py`.
