# One frustum of a bendy straw: nine stationary points, and how they vanish

A bendy straw is a chain of conical frusta. One elastic frustum has two unknowns and, depending on one
energy ratio γ, four, two or one stable shapes. This small model holds a complete landscape: every stable shape,
every transition state with its index, the paths between them, and what happens to all of them as γ changes.

Source: D. Ilssar and D. M. Kochmann, *J. Mech. Phys. Solids* 217, 106818 (2026), Eq. (1), Fig. 3,
Appendix A and Fig. A.8 (open access, CC BY 4.0). The model and every parameter, with the page it comes from,
are in [SETUP.md](SETUP.md).

```bash
python examples/straw_frustum/run.py          # all checks (about 10 s)
python examples/straw_frustum/run.py --plot   # also writes the two figures and landscape.json
```

## The structure and its energy

The elastic frustum has two unknowns: ζ, the distance between the centres of its bases, and φ, the angle between
them. Eq. (1) of the paper gives the force and moment that hold it at (ζ, φ). They are the two derivatives of one
energy (∂F/∂φ = ∂M/∂ζ exactly), which is the paper's Eq. (A.3). In the variables ζ/ζ̄ and rφ/ζ̄ the energy depends
on γ = β/(αζ̄²) alone; αζ̄⁴ only sets its size (9.09 mJ for the printed frustum, E = 0.92 GPa). `model.py`
writes the energy, its gradient and Hessian, and the stationary points in closed form.

## Steps (in `run.py`)

0. **Check the energy.** Its gradient matches finite differences (largest difference 3.0 × 10⁻⁹, limit 10⁻⁷), and
   in millimetres and radians it equals the force and moment of Eq. (1) as printed (largest relative difference
   1.0 × 10⁻⁸, limit 10⁻⁶).
1. **The published result.** γ of the printed frustum; the number of minima, saddles and maxima at five values of
   γ, from the closed forms and, independently, from Newton iterations at random starts (three seeds); the two
   thresholds, from the closed forms and, independently, by following a minimum in γ with descent steps only;
   the crossover; the statements of Appendix A; positions read from Fig. 3 and energies read from Fig. A.8.
2. **The landscape.** For each saddle, a walk downhill on both sides finds the two stable shapes it connects; the
   barriers follow in both directions. The route between two shapes whose highest saddle is lowest is the easiest
   transition. Then all of this against γ, through both thresholds, with the Hessian eigenvalues of the points
   that merge.

## Results: the published numbers

Values of γ printed in the paper (γ has no unit):

| Quantity | Paper (where) | This code | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| γ of the printed frustum | ≈ 0.398 (p. 6) | 0.39765 | −0.00035 (−0.087 %) | 0.0005 (0.13 %): rounding of the printed value | yes |
| first threshold (bent shapes vanish) | ≈ 0.551 (p. 3, p. 16) | 0.55123 | +0.00023 (+0.041 %) | 0.0005 (0.091 %): rounding of the printed value | yes |
| second threshold (inverted shape vanishes) | 1, an exact bound (p. 3, p. 16) | 1 (exact) | 0 | 0.0005 (0.05 %): chosen here; no reason recorded | yes |
| crossover (inverted = bent energy) | ≈ 0.292 (p. 16) | 0.29165 | −0.00035 (−0.12 %) | 0.0005 (0.17 %): rounding of the printed value | yes |

Counts and routes stated in the paper (no tolerance: the same or not):

| Quantity | This code | Paper | Where |
|---|---|---|---|
| minima, saddles, maxima at γ = 0.2, 0.398, 0.5 | 4, 4, 1 | 4, 4, 1 | p. 16 |
| … at γ = 0.75 | 2, 2, 1 | 2, 2, 1 | p. 16 |
| … at γ = 1.1 | 1, 0, 0 | 1, 0, 0 | p. 16 |
| easiest route folded → deployed | through a bent shape | through a bent shape | p. 9 |
| easiest route bent left → bent right | through the folded shape | through the folded shape | p. 9 |

The paper prints no coordinates or energies of the stationary points. Read from its figures (method in SETUP.md):
all nine positions of Fig. 3 differ from the readings by at most 0.0051 mm and 0.033°, about one pixel, against a
tolerance of 3 pixels of the embedded image (0.016 mm and 0.09°); the five energies of Fig. A.8 differ by at most
0.0113 in U/(αζ̄⁴) (0.84 %), against a tolerance of 0.02 (3 pixels, rounded up; 0.8 to 1.6 % of the values), with
the read values all slightly high, as is the stress-free line (zero by definition, read as 0.010). `expected.toml`
lists each value, its tolerance and its source.

## The landscape of the printed frustum (γ = 0.39765)

U is the energy over αζ̄⁴, zero at the stress-free shape; mJ for the first unit cell. "+" and "−" are the sign of
rφ/ζ̄ (the bent shapes, mirror images).

| Point | ζ/ζ̄ | rφ/ζ̄ | ζ (mm) | φ (°) | U | U (mJ) | index | Hessian eigenvalues |
|---|---|---|---|---|---|---|---|---|
| stress-free (folded) | 1 | 0 | −2.280 | 0 | 0 | 0 | 0 | 8.40, 16.80 |
| bent ± | 0.1200 | ±1.0692 | −0.274 | ∓12.58 | 1.2706 | 11.55 | 0 | 3.78, 9.94 |
| saddle S-B ± (stress-free/bent) | 0.3515 | ±0.8406 | −0.801 | ∓9.89 | 1.3291 | 12.08 | 1 | −2.85, 11.33 |
| inverted (deployed) | −0.8881 | 0 | 2.025 | 0 | 1.5069 | 13.70 | 0 | 5.86, 11.72 |
| saddle I-B ± (inverted/bent) | −0.4715 | ±0.5582 | 1.075 | ∓6.57 | 1.9978 | 18.16 | 1 | −4.45, 8.19 |
| maximum | −0.1119 | 0 | 0.255 | 0 | 2.4419 | 22.19 | 2 | −6.90, −3.45 |

Barriers, from the walks downhill out of each saddle:

| Saddle | connects | barrier out of the first | barrier out of the second |
|---|---|---|---|
| S-B ± | bent ± and stress-free | 0.0585 (0.53 mJ) | 1.3291 (12.08 mJ) |
| I-B ± | bent ± and inverted | 0.7272 (6.61 mJ) | 0.4910 (4.46 mJ) |

- **The bent shapes are shallow.** Leaving a bent shape towards the folded one costs 0.53 mJ; the reverse costs
  12.08 mJ, 23 times more.
- **Folded to deployed** goes through a bent shape, over both saddles; its highest point is the I-B saddle
  (1.9978), well below the maximum on the straight axial route (2.4419). The straight route is not a path over a
  saddle at all: it crosses the index-2 maximum.
- **Bent left to bent right** goes through the folded shape, over the two S-B saddles (1.3291).

## One control varied: γ

![Stationary points, barriers and Hessian eigenvalues against γ](landscape_vs_gamma.png)

![The landscape at γ = 0.2, 0.398, 0.75 and 1.1](landscape_maps.png)

- **Below γ ≈ 0.292** the inverted shape is lower than the bent ones, above it higher (top left).
- **At γ_c1 = 0.55123 the bent shapes vanish.** Each bent shape meets its S-B saddle (bottom left and centre).
  One Hessian eigenvalue of each goes to zero as (γ_c1 − γ)^½ (fitted exponents 0.514 and 0.485), the other stays
  near 11, and the two points approach as (γ_c1 − γ)^½ (exponent 0.500): a fold (saddle-node). The barrier out of
  the bent shape falls to zero there (top centre).
- **Between the thresholds** the I-B saddles now connect the inverted shape directly to the stress-free one (the
  walk downhill from them circles the maximum, map at γ = 0.75).
- **At γ = 1 four points meet at once:** the inverted shape, the maximum and both I-B saddles, at
  (ζ/ζ̄, rφ/ζ̄) = (−½, 0). Both eigenvalues of all four go to zero as (1 − γ)^½ (exponents 0.48 to 0.51). This is
  not a simple fold, which has one vanishing eigenvalue. The reason is in the model: on the axis φ = 0,
  ∂²U/∂φ̂² = ½ ∂²U/∂ζ̂² exactly, so the axisymmetric branch loses its stiffness in φ exactly where it folds in ζ,
  and the bent saddles branch off at that same point. The energy near it, with x = ζ̂ + ½ and y = φ̂, is
  27/8 + (γ − 1)(9/4 − 3x + …) − 2x (2x² + 3y²) + …: no quadratic terms at γ = 1, and a cubic with one real linear
  factor, the form of a hyperbolic umbilic.
- **Above γ = 1** only the stress-free shape is left.

## What to take away

- **The whole landscape of a small model can be listed.** Closed forms and an independent numerical search give
  the same nine points; each is classified by its Hessian, and the walks downhill give the connections.
- **Barriers come in pairs, and they can be very unequal.** A shallow well (the bent shapes, 0.53 mJ against
  12 mJ) is easy to leave; it is also hard for some saddle searches (see `examples/methods_side_by_side`).
- **A threshold is a merger of stationary points.** The Hessian tells which kind: one eigenvalue to zero at the
  fold, both at γ = 1.

## A straw of six cells pulled along its axis (`straw_uniaxial.py`)

```bash
python examples/straw_frustum/straw_uniaxial.py    # about 2 s
```

Section 3.1 and Example I of the paper: six graded cells (E_j = 0.92 [1 + 0.01 (j − 1)] GPa, cell 1 softest),
starting from (F, D, F, D, F, D); only cell 5 is to unfold. With the actuator moving only along the axis, the paper's
rule gives a sequence of extensions and compressions. At each actuator position the script solves for the equilibrium
next to the previous one. Where that branch stops being stable, it solves for the limit point and slides downhill.

| Quantity | This code | Paper |
|---|---|---|
| intermediate configurations | 8: DDFDFD, DDDDFD, DDDDDD, FDDDDD, FFDDDD, FFFDDD, DFFDDD, DDFDDD | 8 (p. 6, p. 10, Fig. 2c) |

The work, a number printed in the paper:

| Quantity | Paper (where) | This code | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| work of the uniaxial actuation | 217.81 mJ (p. 10, Fig. 4e) | 217.91 mJ | +0.10 mJ (+0.047 %) | 2.2 mJ (1 %): set before the comparison, for the paper's damped forward model (actuation increments not printed) against quasi-static minimisation here; the rounding of the printed value alone would be 0.005 mJ | yes |

Values read from Fig. 4(e), set beside the model. They are not checks: no reading accuracy or tolerance was recorded
for them. Actuator positions are distances from the start of the actuation, so no per cent is given:

| Quantity | Read from Fig. 4(e) | This code | Difference | Tolerance | Within tolerance |
|---|---|---|---|---|---|
| actuator position of the snaps, extension (first leg) | about 0.42, 0.81, 1.20 cm | 0.415, 0.818, 1.225 cm | −0.005, +0.008, +0.025 cm | none set | not checked |
| actuator position of the snaps, compression (second leg) | about 0.88, 0.50, 0.11 cm | 0.894, 0.500, 0.108 cm | +0.014, +0.000, −0.002 cm | none set | not checked |

| Quantity | Read from Fig. 4(e) | This code | Difference | Tolerance | Within tolerance |
|---|---|---|---|---|---|
| largest force in each extension (critical force of cells 1, 3, 5) | about 13.7, 14.0, 14.2 N | 13.66, 13.93, 14.21 N | −0.04, −0.07, +0.01 N (−0.3, −0.5, +0.1 %) | none set | not checked |

- **Where the work goes.** 217.91 mJ = 14.24 mJ (the energy of cell 5 deployed, the only difference between the end
  states) + 203.69 mJ released in the nine snaps. A cell is held on its own unstable branch by the others until the
  chain's total compliance vanishes; then it snaps (forces +13.6 N in extension, −7.3 N in compression).
- **Step size.** With actuator steps of 0.02 mm the work is 217.93 mJ; the snap losses are the same to 10⁻⁴ mJ.
  Stopping right after the last snap instead of unloading to zero force gives 219.12 mJ. The paper does not say
  which; both are within the 1 % tolerance (2.2 mJ) set before the comparison: they differ from the printed
  217.81 mJ by +0.12 mJ (+0.06 %) and +1.31 mJ (+0.60 %).
- **The planar path in the same landscape.** For the three-axis actuation the paper prints W = 20 mJ (15.36 + 17.28
  − 12.64 mJ, Fig. 4e), and the path takes cell 5 through bent left (Table 1). The landscape of cell 5 alone gives two
  numbers to set beside it. No quasi-static path can cost less than the energy difference of the end states,
  14.24 mJ. If the climb over each saddle is slow and each descent is a snap (the paper's actuation stands still
  twice, Fig. 4a), the work is E(S-B saddle) − E(bent) + E(I-B saddle) = 12.56 − 12.01 + 18.88 = 19.44 mJ. This is
  an estimate under those assumptions, not a computation of the paper's path.

**What the planar example itself needs.** The kinematics of the cantilevered straw (Eq. 4 and its Jacobian, Eq. B.2);
the paper's elastic band on the total potential energy, with the actuation forces from the generalised inverse
(Eq. 11), their linearisation and the energy of Eq. (D.5), dimensionless unknowns (ζ_typ, φ_typ), 50 images, spring
100 N, regularising springs lowered from 0.3 N in steps of 2 × 10⁻⁶ N (ε_min from Table 1), FIRE to an RMS force of
10⁻¹⁰; the three-stage starting path (single-frustum paths, then the free straw, then the actuated straw); and the
forward model (Eq. 6, damped, with Baumgarte stabilisation) to replay the actuation, discard the intervals where it
stands still and integrate the work. None of this is built here.

## Differences from the paper

- The paper prints γ ≈ 0.398; the printed geometry gives 0.39765. The difference, −0.00035 (−0.087 %), is within
  the rounding of the printed value (0.0005, 0.13 %).
- Fig. 3's colour scale starts near −20 mJ, which fits Eq. (D.4), whose constant of integration is zero (read from
  the figure; the text does not say which energy Fig. 3 shows). This example uses Eq. (A.3), zero at the stress-free
  shape. The two differ by the constant (2 + γ)αζ̄⁴ = 21.8 mJ.
- Values read from Fig. A.8 are 0.0046 to 0.0113 above the model, the same offset as the figure's zero line
  (0.0099).
