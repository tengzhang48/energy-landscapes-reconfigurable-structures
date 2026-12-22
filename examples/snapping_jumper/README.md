# Snapping jumper: a cap filled slowly snaps at constant volume

**Source.** B. Gorissen, D. Melancon, N. Vasios, M. Torbati, K. Bertoldi, *Inflatable soft jumper inspired by shell
snapping*, Sci. Robot. 5, eabb1967 (2020), doi:10.1126/scirobotics.abb1967.

**The question.** A rubber cap pressed by liquid on its convex face is filled slowly; at a certain volume it
snaps at constant volume, the pole travels Delta y_pole and an energy Delta E is released. The paper builds a
two-cap device on this that jumps. It computes the pressure-volume path by arc length (ABAQUS, modified Riks). This
example reproduces the path of the single caps and adds what the paper does not compute: which states are stable
under which control, the two stable shapes and the transition state at fixed volume, the barriers and how they
vanish, and how survey methods fare on this transition state. Its finite elements compute static equilibria only:
no dynamics, no speed of the snap and no jump of our own actuator model; the jump is estimated with the paper's
own mass-spring model and estimated inputs (Part 1, end). A plain-words version is in [DEMO.md](DEMO.md); every setup choice and its source
is in [SETUP.md](SETUP.md).

```bash
python run.py              # three caps of Fig. 1, the landscape of the roller cap, checks and differences (about 50 s)
python run.py --plot       # also pressure_volume.png, landscape.png, shapes.png
python figures.py          # setup.png and snapshots.png (3 s from results/snapshots.json, 10 s the first time)
python run.py --eta 7      # one roller cap of another thickness; --base clamped; --volume 0.75; --nt 8
python studies/cost.py                       # cost of each kind of evaluation (1 min)
python studies/convergence.py thick_clamped  # mesh convergence (also thin_clamped, roller, choices; 2.5 to 17 min each)
python studies/eta_scan.py                   # where snapping begins (5 min)
python studies/probe_mesh.py                 # the probe curve on 4, 8 and 12 elements (6 min)
python studies/outer_cap.py                  # the outer cap alone against Fig. S17D (8 min)
python studies/actuators.py C                # a two-cap actuator, both joints, 3 meshes (A, B, C; 7 to 30 min)
python studies/jump_model.py                 # the paper's jump model over the estimated inputs (5 min)
python compare_methods.py --kappa 1e4        # Part 3, one ratio kappa/mu (7 to 11 min; also 1e3, 1e2)
```

![setup](setup.png)

*The problem as modelled, to scale: a rubber cap (R/t = 8.5, opening angle 60 deg) with a ring at its rim, held by a
roller at the outer base corner and filled at controlled volume on its convex face (A); its mesh (B); the clamped
variant and how the cavity is closed (C). [SETUP_CARD.md](SETUP_CARD.md) gives the setup in nine lines.*

![snapshots](snapshots.png)

*Computed shapes along slow filling, mirrored about the axis at one scale, with the same states marked on the
pressure-volume path: the cap holds until the limit volume (3) and then snaps at constant volume to the inverted
shape (5); state 4 is the transition state at Delta V / R^3 = 0.70.*

**Model** (`reconfig.models.axisym_solid`): axisymmetric 4-node quadrilaterals, Gent energy (J_m = 24) on the
isochoric invariant, one volume ratio per element with kappa/mu = 1e4 (mean dilatation, the element type of the
paper's CAX4H in its incompressible limit). The fluid's pressure acts on the convex face only: the cavity is closed
by the fixed base plane and a vertical wall at the corner (SETUP.md; `tests/test_cavity_closure.py` checks the face
loads for every support option). The model is checked against the closed form of a thick incompressible sphere
(error 3e-4 of the peak pressure with 8 elements through the thickness, second order), for volumetric locking and
for its derivatives: [verification/axisym_solid](../../verification/axisym_solid/). The path in (displacements,
pressure) is followed by pseudo-arc-length continuation (`reconfig.arclength`), and the indices under each control
come from `reconfig.volume_control`.

## Part 1: the published result

The paper does not give its mesh (only "at least four elements through thickness"), does not define its clamped
base, and does not say which point of the pole it follows. Every comparison with its numbers is therefore reported
as a difference, without a verdict, on the finest meshes run (nt = elements through the thickness; aspect = element
length along the arc over element thickness). All values: `studies/convergence.py`, `results/convergence_*.json`.
Our caps carry the base ring of the prototypes (R/30 thick, R/10 wide; the Fig. 1 sketches draw it); "clamped" fixes
the bottom face of the ring; "roller" holds only u_z = 0 at the outer base corner, where the Fig. 1C legend and
Figs. S15A, S15E draw the support.

**Delta E / (mu R^3).**

| cap | paper value and source | our value with its mesh | difference | tolerance and its reason |
|---|---|---|---|---|
| thin, eta = 30, clamped | 1.50e-5 (p. 1) | 1.653e-5 (nt 12, aspect 1); 1.641e-5 (nt 8, aspect 0.5) | +9.4 % to +10.2 % | none: not like for like (mesh and clamp not given); cause of the difference not established |
| thick, eta = 8.5, clamped | 4.78e-6 (p. 2) | 3.674e-6 (nt 24, aspect 1); 3.760e-6 (nt 16, aspect 0.5); 4.209e-6 (nt 8, aspect 0.25) | -23 % to -12 % | none: not like for like; the value still moves along the arc on the finest meshes (it is close to the end of snapping) |
| thick, eta = 8.5, roller | 8.00e-4 (p. 2) | 7.957e-4 (nt 16, aspect 1); 8.130e-4 (nt 8, aspect 0.5); 7.981e-4 (nt 16, aspect 0.5) | -0.5 % to +1.6 % | none: not like for like (mesh not given); our mesh spread is about 2 % |

**Delta y_pole / R** (outer face of the pole).

| cap | paper value and source | our value with its mesh | difference | tolerance and its reason |
|---|---|---|---|---|
| thin, clamped | 1.31e-1 (p. 1) | 0.1300 (nt 12, aspect 1); 0.1297 (nt 8, aspect 0.5) | -1.0 % to -0.8 % | none: not like for like (mesh, clamp and pole point not given) |
| thick, clamped | 6.30e-2 (p. 2) | 0.0636 (nt 24, aspect 1); 0.0640 (nt 16, aspect 0.5); 0.0658 (nt 8, aspect 0.25) | +1 % to +4 % | none: not like for like (mesh, clamp and pole point not given) |
| thick, roller | 2.67e-1 (p. 2) | 0.2854 (nt 16, aspect 1); 0.2866 (nt 8, aspect 0.5); 0.2855 (nt 16, aspect 0.5) | +6.9 % to +7.3 % | none: not like for like (mesh, support position and pole point not given); the difference is not explained (the inner face of the pole is about 4 % lower) |

**Points read from Fig. 1** (600 dpi render, axes from the tick marks), against our finest meshes.

| quantity | paper value (read) and source | our value with its mesh | difference | tolerance and its reason |
|---|---|---|---|---|
| Delta V / R^3 at the limit point, thin clamped cap | 0.0303, Fig. 1B, black marker | 0.03031 (nt 12, aspect 1); 0.03019 (nt 8, aspect 0.5) | -0.4 % to +0.0 % | none: not like for like; reading marker centre +-3 px = +-0.00035 |
| p / mu at the limit point, thin clamped cap | 0.00385, Fig. 1B, black marker | 0.003892 (nt 12, aspect 1); 0.003878 (nt 8, aspect 0.5) | +0.7 % to +1.1 % | none: not like for like; reading marker centre +-3 px = +-0.013e-3 |
| p / mu at the isochoric point, thin clamped cap | 0.001247, Fig. 1B, white marker | 0.001271 (nt 12, aspect 1); 0.001266 (nt 8, aspect 0.5) | +1.6 % to +1.9 % | none: not like for like; reading marker centre +-3 px = +-0.013e-3 |
| Delta V / R^3 at the limit point, thick roller cap | 0.766, Fig. 1C, black marker | 0.7781 (nt 16, aspect 1); 0.7794 (nt 8, aspect 0.5); 0.7786 (nt 16, aspect 0.5) | +1.6 % to +1.7 % | none: not like for like; reading marker centre +-3 px = +-0.0023 |
| p / mu at the limit point, thick roller cap | 0.00715, Fig. 1C, black marker | 0.006834 (nt 16, aspect 1); 0.006748 (nt 8, aspect 0.5); 0.006828 (nt 16, aspect 0.5) | -5.6 % to -4.4 % | none: not like for like; reading marker centre +-3 px = +-0.17e-3 |
| p / mu at the isochoric point, thick roller cap | 0.00151, Fig. 1C, white marker | 0.001534 (nt 16, aspect 1); 0.001478 (nt 8, aspect 0.5); 0.001528 (nt 16, aspect 0.5) | -2.1 % to +1.6 % | none: not like for like; reading marker centre +-3 px = +-0.17e-3 |
| largest pressure p / mu on the path, thick roller cap | 0.0111, Fig. 1C, dashed line near dV/R^3 = 0.41 | 0.01082 (nt 16, aspect 1); 0.01078 (nt 8, aspect 0.5); 0.01082 (nt 16, aspect 0.5) | -2.9 % to -2.5 % | none: not like for like; reading line centre +-5 px = +-0.03e-2 |
| largest pressure p / mu on the path, thick clamped cap | 0.0473, Fig. 1C, dotted line near dV/R^3 = 0.093 | 0.04598 (nt 24, aspect 1); 0.04595 (nt 16, aspect 0.5); 0.04583 (nt 8, aspect 0.25) | -3.1 % to -2.8 % | none: not like for like; reading top edge of the line at 4.762e-2, minus half the line width; +-0.03e-2 |

**How the values depend on the mesh and on the choices the paper leaves open** (kappa/mu = 1e4 unless stated).

| cap | support | nt | aspect | kappa/mu | Delta E / (mu R^3) | Delta y_pole / R (outer, mid, inner) | largest p / mu at Delta V / R^3 | initial dp/dV (mu / R^3) |
|---|---|---|---|---|---|---|---|---|
| thick roller | u_z = 0 at the corner | 4 | 1 | 1e+04 | 8.4760e-04 | 0.2902, 0.2941, 0.2791 | 0.01065 at 0.4194 | 0.08494 |
| thick roller | u_z = 0 at the corner | 8 | 2 | 1e+04 | 7.7196e-04 | 0.2843, 0.2879, 0.2730 | 0.01082 at 0.4241 | 0.08489 |
| thick roller | u_z = 0 at the corner | 8 | 1 | 1e+04 | 8.0441e-04 | 0.2861, 0.2899, 0.2752 | 0.01079 at 0.4254 | 0.08426 |
| thick roller | u_z = 0 at the corner | 8 | 0.5 | 1e+04 | 8.1295e-04 | 0.2866, 0.2903, 0.2758 | 0.01078 at 0.4258 | 0.08408 |
| thick roller | u_z = 0 at the corner | 12 | 1 | 1e+04 | 7.9741e-04 | 0.2855, 0.2892, 0.2746 | 0.01081 at 0.4277 | 0.08377 |
| thick roller | u_z = 0 at the corner | 16 | 1 | 1e+04 | 7.9573e-04 | 0.2854, 0.2890, 0.2745 | 0.01082 at 0.4295 | 0.08335 |
| thick roller | u_z = 0 at the corner | 16 | 0.5 | 1e+04 | 7.9806e-04 | 0.2855, 0.2892, 0.2747 | 0.01082 at 0.4298 | 0.08324 |
| thick roller | u_z = 0 at the corner | 8 | 1 | 1e+05 | 8.0427e-04 | 0.2861, 0.2898, 0.2752 | 0.01079 at 0.4254 | 0.08427 |
| thick roller | u_z = 0 at the corner, no ring | 8 | 1 | 1e+04 | 3.6353e-04 | 0.2411, 0.2442, 0.2317 | 0.00896 at 0.5312 | 0.05259 |
| thick roller | u_z = 0 at the ring bottom below the corner | 8 | 1 | 1e+04 | 9.0712e-04 | 0.2990, 0.3028, 0.2883 | 0.00980 at 0.4861 | 0.07916 |
| thin clamped | ring bottom fixed | 4 | 3 | 1e+04 | 1.9184e-05 | 0.1368, 0.1372, 0.1358 | 0.00412 at 0.0318 | 0.13484 |
| thin clamped | ring bottom fixed | 4 | 2 | 1e+04 | 1.7138e-05 | 0.1319, 0.1323, 0.1310 | 0.00394 at 0.0305 | 0.13455 |
| thin clamped | ring bottom fixed | 4 | 1 | 1e+04 | 1.6119e-05 | 0.1292, 0.1296, 0.1284 | 0.00384 at 0.0298 | 0.13436 |
| thin clamped | ring bottom fixed | 8 | 1 | 1e+04 | 1.6468e-05 | 0.1299, 0.1303, 0.1291 | 0.00389 at 0.0302 | 0.13429 |
| thin clamped | ring bottom fixed | 8 | 0.5 | 1e+04 | 1.6406e-05 | 0.1297, 0.1301, 0.1289 | 0.00388 at 0.0302 | 0.13427 |
| thin clamped | ring bottom fixed | 12 | 1 | 1e+04 | 1.6532e-05 | 0.1300, 0.1304, 0.1292 | 0.00389 at 0.0303 | 0.13427 |
| thin clamped | ring bottom fixed | 8 | 1 | 1e+05 | continuation stopped before the volume minimum (not resolved) | - | 0.00389 at 0.0302 | 0.13431 |
| thin clamped | cap base fixed, no ring | 8 | 1 | 1e+04 | 1.6223e-05 | 0.1286, 0.1290, 0.1278 | 0.00392 at 0.0294 | 0.13946 |
| thick clamped | ring bottom fixed | 4 | 1 | 1e+04 | 2.9256e-06 | 0.0604, 0.0630, 0.0584 | 0.04519 at 0.0878 | 0.54273 |
| thick clamped | ring bottom fixed | 8 | 2 | 1e+04 | 1.3769e-06 | 0.0501, 0.0523, 0.0485 | 0.04569 at 0.0891 | 0.54025 |
| thick clamped | ring bottom fixed | 8 | 1 | 1e+04 | 3.3414e-06 | 0.0622, 0.0648, 0.0602 | 0.04579 at 0.0893 | 0.53947 |
| thick clamped | ring bottom fixed | 8 | 0.5 | 1e+04 | 4.0246e-06 | 0.0651, 0.0678, 0.0630 | 0.04582 at 0.0893 | 0.53925 |
| thick clamped | ring bottom fixed | 8 | 0.25 | 1e+04 | 4.2086e-06 | 0.0658, 0.0685, 0.0637 | 0.04583 at 0.0894 | 0.53920 |
| thick clamped | ring bottom fixed | 12 | 1 | 1e+04 | 3.4293e-06 | 0.0626, 0.0652, 0.0606 | 0.04589 at 0.0896 | 0.53893 |
| thick clamped | ring bottom fixed | 16 | 1 | 1e+04 | 3.5790e-06 | 0.0632, 0.0659, 0.0612 | 0.04594 at 0.0897 | 0.53855 |
| thick clamped | ring bottom fixed | 16 | 0.5 | 1e+04 | 3.7603e-06 | 0.0640, 0.0666, 0.0620 | 0.04595 at 0.0897 | 0.53849 |
| thick clamped | ring bottom fixed | 24 | 1 | 1e+04 | 3.6741e-06 | 0.0636, 0.0663, 0.0616 | 0.04598 at 0.0898 | 0.53834 |
| thick clamped | ring bottom fixed | 8 | 1 | 1e+05 | 3.3263e-06 | 0.0622, 0.0648, 0.0602 | 0.04579 at 0.0893 | 0.53956 |
| thick clamped | cap base fixed, no ring | 8 | 1 | 1e+04 | no snap | - | 0.04444 at 0.0832 | 0.57068 |

Conclusions. Roller cap: on the finest meshes Delta E lies between -0.5 % and +1.6 % of the printed value (the mesh
spread itself is about 2 %); Delta y_pole is 6.9 to 7.3 % above it (outer face; the inner face is closer), and the
volume and pressure at the limit point differ from Fig. 1C by +1.6 to +1.7 % and -4.4 to -5.6 %, beyond the reading
accuracy; these differences are not explained. The support position matters: with the pin at the ring's bottom node
below the corner instead (nt 8), Delta E is 9.07e-4 and the pressure peak, 0.0098 at Delta V / R^3 = 0.49, moves
away from the one in Fig. 1C. Thick clamped cap: close to the end of snapping; Delta E still changes by about 15 %
between the finest meshes along the arc and lies 12 to 23 % below the printed value, Delta y_pole lies 1 to 4 %
above it, and the peak pressure 3 % below Fig. 1C. Without the ring (cap base fixed) this cap does not snap. Thin
clamped cap: converged in both directions (0.4 %); the limit point agrees with Fig. 1B within the reading in volume
and within 1 to 2 % in pressure, but Delta E is 9 to 10 % above the printed value. We checked the definition of
Delta E (Eq. 1 and Fig. S14: the area between the path and the vertical line; here computed as that area and as the
energy drop, which agree to 2.4e-7 relative), where the isochoric point is taken (the first point of the lower
branch at V_L, after the volume minimum, as in Fig. 1B), and the clamp (1.647e-5 with the ring and 1.622e-5 without
it, nt 8). A coarser mesh along the arc does not bring it down: with elements two or three times longer along the
arc than through the thickness Delta E rises (1.714e-5 and 1.918e-5 at nt 4, against 1.612e-5). The cause of the
thin cap's difference is not established.

**Which clamp the paper supports.** The only fully fixed base the paper states is that of the outer cap in its design
maps ("for the outer cap we assume that the base is completely fixed (Fig. S17B)", PDF p. 23); the sketches of Fig. 1
draw the single caps with the ring and the clamp's hatching under it. Both support the first choice here (ring, its
bottom face fully fixed) and neither removes the open differences: without the ring the thin cap gives 1.622e-5
(+8 %) instead of 1.647e-5 (+10 %, nt 8), and the roller's Delta y_pole (+7 %) does not involve the clamp (without
the ring the roller's Delta E drops to 3.6e-4, so the ring that Fig. 1C draws is needed).

**Attempted, not reproduced: the two-cap actuators.** Our two-cap model (`studies/actuators.py`) is softer than the
paper's from the start of inflation. It follows the paper's procedure (one axisymmetric body, one fluid cavity,
u_x = 0 on the axis, u_y = 0 at the point of contact of the two caps; S4.B, Fig. S13A) with the outer cap's base
bonded to the ring; with only point 6 shared the base sinks into the ring, so that variant is not a valid model. On
the paper's axisymmetric curves (Fig. S10, PDF p. 20, read here at 600 dpi) the limit point of design B is at
13.9 mL and 5.25 kPa, ours at 23.8 to 23.9 mL and 2.49 to 2.52 kPa (+72 %, -52 %); design A 3.6 mL against 5.7 to
6.1 mL (+59 % to +70 %). Design C: limit point 38.1 to 38.3 mL at 3.31 to 3.33 kPa, against 32.0 to 37.1 mL and 4.16
to 5.00 kPa in the paper's three axisymmetric versions of that curve (Figs. 2A, S10, S13C), so up to +20 % in volume
and -34 % in pressure (against Fig. 2A); at 10.8 mL our pressure is 1.83 kPa against 2.26 to 2.6 kPa (-19 % to
-30 %). The released energy is +140 % to +172 % (A, 2.10 to 2.38 mJ, not converged in thickness) and +120 % (B, 12.45
to 12.58 mJ) above the printed 0.875 and 5.67 mJ, and -6 % (C, 29.6 mJ) below the printed 31.4 mJ; the pole travel
is +26 % to +29 % (A), +40 % (B) and -8 % (C). Fig. S22 of the paper reads 1.33e-3 mu_i R_i^3 = 12.6 mJ at the
stiffness ratio of design B (1) and 3.12e-3 = 29.5 mJ on its curve at the ratio of design C (5.8); the main text prints
5.67 and 31.4 mJ, and three other places give about the printed value for B (the label in Fig. 2A, 5.67 mJ; the square
#B of Fig. 4A, about 5.6 mJ; the lobe of the S10B curve, about 6.9 mJ, the last two read by the independent review).
The cause is not established. Ruled out: the coupling procedure (the paper's own), the outer cap alone (within 1.3 %
of Fig. S17D up to Delta V/R_o^3 = 5), the inner cap alone (Fig. 1C), the mesh (below 1 % for B and C) and the
joint variants. By the independent review's split of the linear compliance (not recomputed here), most of the extra
compliance sits in the coupling of the two caps through the base, where the ring turns about point 6. Every printed
value of the paper comes from its axisymmetric runs (Delta E is taken from the Riks path, S4.B), so the limit to
axisymmetric shapes does not explain the difference. No jump height is computed from this actuator model.
(`python studies/tables.py` prints these differences from the readings in `paper_readings.toml`.)

**The jump, with the paper's own model.** The example's device-level statement. The paper predicts the jump with a
two-mass model (S5, Eqs. 15-25;
k_s = 2 Delta E / Delta y_pole^2, alpha = 0.5, c_d = 0.4 kg/s) but gives neither the masses nor the impact height
h_imp. Estimated from the paper itself (SETUP.md, section 6: masses from the stated geometry and a density of 1.00 to
1.15 g/cm^3; h_imp read from the paper's Fig. S19) and evaluated with the paper's printed Delta E and Delta y_pole
(`studies/jump_model.py`; this is the paper's model, not this example's finite elements):

| quantity | paper value and source | ours at the best estimate | ours over the range | paper value inside the range |
|---|---|---|---|---|
| jump height, design C | 41.4 mm (the paper's model, p. 4); 42.9 mm (measured, p. 3) | 39.0 mm | 36.8 to 43.5 mm | yes; yes |
| jump height, design D (best design) | 275 mm (the paper's model, p. 5); 283 mm (measured, p. 5) | 302.9 mm | 250.6 to 353.4 mm | yes; yes |

The inner mass matters most (C: 41.4 mm without the ring at 1.00 g/cm^3, 37.9 mm with it at 1.15; D: 342 to 284 mm),
then h_imp for D (314 to 286 mm over 13.2 to 15.6 mm) and the outer mass. The range is wide because the paper does
not say whether the ring belongs to m_i and the rubber's density is not on its data sheets.

## Part 2: the landscape behind the snap (thick roller cap, 4 elements through the thickness)

All results of this part are among axisymmetric shapes. The paper's 3D simulations show asymmetric deformation for
two of its devices (Fig. S12) and for single caps whose axisymmetric curves self-cross (Fig. S16; "a more favorable
asymmetric deformation path with low ΔEi and Δypole", p. 4); an asymmetric path, if one exists, would have a lower
barrier than those given here, which are then upper bounds. The values are those of the 4-element mesh, whose
Delta E (8.476e-4) is 4 to 7 % above that of the finest meshes run (Part 1).

**1. Which states are stable under which control.** The pressure is a follower load: it acts on the deformed face.
With the closure of SETUP.md its work is p dV, so it has the potential -p Delta V and its load stiffness
-p d^2V/dq^2 enters the Hessian. Under pressure control the index is the number of negative eigenvalues of
H = Hess(E - p Delta V); under volume control it is the index of H on the tangent space of Delta V = const, computed
as n_neg(H) + [b.H^-1 b > 0] - 1 with b = grad Delta V (Haynsworth inertia additivity). run.py checks both counts
against dense eigenvalues at every tenth point of the path (17 points, no mismatch).

| stretch of the path (Delta V / R^3) | index, pressure control | index, volume control | meaning |
|---|---|---|---|
| 0 to 0.418 (up to the pressure maximum) | 0 | 0 | stable under both |
| 0.429 to 0.780 (pressure maximum to limit point L) | 1 | 0 | **stable only when the volume is held** |
| 0.781 to 0.534 (the loop, back to the volume minimum M) | 1 or 2 | 1 | unstable under both |
| 0.534 to beyond the isochoric point I (lower branch) | 1 | 0 | stable only when the volume is held |

So under a held pressure the cap would already lose stability at the pressure maximum (Delta V / R^3 = 0.42); under a
held volume it stays stable until L (0.78). (`pressure_volume.png`; the thin clamped cap has the same pattern with a
very short volume-only stretch, because its pressure maximum and limit point nearly coincide.)

**2. Two stable shapes, the transition state and the barriers at fixed volume.** Every stationary point at fixed
volume on the branch connected to the rest state is a point of the path where Delta V = V0, so the path gives them
(other branches were not searched); each is refined by Newton's method on the bordered system and classified on the
constraint (sparse inertia and dense eigenvalues agree).

| Delta V / R^3 | indices on the constraint (A, S, B) | barrier A to B | barrier B to A | E_A - E_B |
|---|---|---|---|---|
| 0.5438 | 0, 1, 0 | 5.837e-4 | 8.095e-6 | -5.756e-4 |
| 0.5775 | 0, 1, 0 | 4.701e-4 | 7.284e-5 | -3.973e-4 |
| 0.6112 | 0, 1, 0 | 3.675e-4 | 1.670e-4 | -2.004e-4 |
| 0.6449 | 0, 1, 0 | 2.721e-4 | 2.793e-4 | +7.201e-6 |
| 0.6786 | 0, 1, 0 | 1.840e-4 | 4.043e-4 | +2.204e-4 |
| 0.7123 | 0, 1, 0 | 1.050e-4 | 5.394e-4 | +4.344e-4 |
| 0.7460 | 0, 1, 0 | 3.967e-5 | 6.838e-4 | +6.441e-4 |
| 0.7797 (L at 0.7810) | 0, 1, 0 | 2.747e-7 | 8.413e-4 | +8.410e-4 |

(energies in mu R^3; `python studies/tables.py` prints this table from `results/run_paper.json`). The barrier out
of the upper shape A falls to zero at the limit point, where A and S merge. A least-squares fit of log(barrier)
against log(V_L - V) gives the exponent 1.497 for V_L - V from 2.5e-4 to 1.2e-2 (6 volumes, 0.1 % to 5 % of
V_L - V_M), against the 3/2 of a fold (run.py check, tolerance 0.02); over V_L - V from 2.5e-4 to 0.099 (4 volumes,
up to 40 % of V_L - V_M) it gives 1.485. The two shapes have equal energy near Delta V / R^3 = 0.644 (linear
interpolation in the table); above that the inverted shape is lower but the cap stays in A until its well
disappears. **Delta E is the drop between the two stable shapes at the limit volume**: at 0.1 % of V_L - V_M below
V_L the drop is 8.463e-4 against Delta E = 8.476e-4, and the difference is the first-order change
(p_A - p_B)(V_L - V), because dE/dV = p at a stationary point at fixed volume (run.py check). Delta E computed as
the area -int p dV and as the drop E(L) - E(I) agree to 2e-7 relative.

**3. The picture** (`landscape.png`): the energy at fixed volume against the prescribed mean vertical displacement
of the pole region (the outer face within 20 deg of the pole, weighted by area), with that region held by a
distributed load, the volume held and everything else relaxed (the pressure and the load are the two multipliers).
run.py checks that this curve is single-valued from A to B, that the zeros of the load along it are S and B of the
pressure-volume path (refined with the region released), and that its highest point is the transition state within
the sampling (on 4 elements 0.06 % below S; tolerance 1.4 %, the energy drop from the highest sample to its lower
neighbour). As the volume grows the upright well becomes shallower and vanishes past the limit point.

The first version of this picture held the pole node alone, and that coordinate fails on finer meshes
(`studies/probe_mesh.py`, figures `probe_mesh.png` for the pole node and `probe_patch.png` for the pole region).

**Highest energy along the probe curve against the transition state** (in brackets: the number of folds, points
where the prescribed displacement turns back).

| elements through the thickness | Delta V / R^3 = 0.7, pole node held | Delta V / R^3 = 0.7, pole region held | Delta V / R^3 = 0.75, pole node held | Delta V / R^3 = 0.75, pole region held |
|---|---|---|---|---|
| 4 | -0.01 % (0) | -0.06 % (0) | -0.15 % (0) | -0.19 % (0) |
| 8 | +7.16 % (2) | -0.06 % (0) | +27.21 % (2) | -0.03 % (0) |
| 12 | +6.91 % (2) | -0.00 % (0) | +24.72 % (2) | -0.23 % (0) |

**Where the pole-node curve folds** (u_pole / R; in brackets the width of the multi-valued stretch).

| elements through the thickness | Delta V / R^3 = 0.7, pole node held | Delta V / R^3 = 0.7, pole region held | Delta V / R^3 = 0.75, pole node held | Delta V / R^3 = 0.75, pole region held |
|---|---|---|---|---|
| 4 | none | none | none | none |
| 8 | -0.4858, -0.4682 (0.0176) | none | -0.4727, -0.4640 (0.0087) | none |
| 12 | -0.4914, -0.4614 (0.0300) | none | -0.4753, -0.4570 (0.0183) | none |

With the pole node held, the curve folds twice near the transition state on 8 and 12 elements: the prescribed pole
displacement turns back, so the energy against it is multi-valued, and its highest point is the second fold, a cusp
7 % (Delta V / R^3 = 0.70) and 25 to 27 % (0.75) above the transition state; Newton's method started there does not
converge. It is not a second stationary state: along the curve the pole force vanishes only at S and B, and refined
with the pole released these are the path's S and B (energy to 1e-12 of the barrier). It is not the step control: a
five times smaller step gives the same folds (to 6e-5 R) and highest point (to 0.07 %). At the folds the softest
mode of the problem with the pole and the volume held is largest about one thickness from the pole (polar angle 5 to
6 deg) while the held node does not move: the cap gives way around the held node. The transition state converges
(barrier 1.2761e-4 and 1.2823e-4, pole of S at -0.4815 and -0.4818 on 8 and 12 elements), the folds do not: the
multi-valued stretch widens from 0.018 R to 0.030 R at 0.70 and from 0.009 R to 0.018 R at 0.75. That is how a point
constraint behaves in a solid: its hold weakens as the elements shrink (in the continuum, prescribing the
displacement of a single point costs no energy), and on 4 elements the pole region is stiff enough to keep the curve
single-valued. The mean displacement of the pole region is a distributed constraint: its curve is single-valued on
4, 8 and 12 elements at both volumes, its highest point lies at most 0.23 % below S (the sampling), and Newton
started there converges to S in every case.

**4. What is stored, what is released, where the snap starts.** At L the cap stores E(L) = 6.750e-3 mu R^3, equal to
the work of the fluid up to L (6.749e-3, run.py check). The drop to the isochoric state is 8.48e-4, 12.6 % of it.
The base third of the cap and the ring give up 2.06e-3 while the pole third takes up 1.33e-3 as it inverts (energies
per region from `results/run_paper.json`). The critical mode at L (zero eigenvalue on the constraint) is
concentrated at the pole: largest at the pole, 0.11 of that at the base. Both shapes exist at the same volume, so
the snap needs no liquid to enter or leave; the paper attributes the speed of the release to this ("Because the
instability occurs at constant volume and does not involve transfer of fluid, the release of energy is extremely
fast", p. 5) and takes the released energy as the energy of the jump (p. 4). The speed of the snap is not
computed here; the jump is estimated only with the paper's own mass-spring model (Part 1).

**5. Where snapping begins** (theta = 60 deg, the support of the inner caps of Fig. 3; `studies/eta_scan.py`,
`eta_scan.png`). Bisection on the existence of a volume limit point gives eta_c in [6.750, 6.758] with 4 elements
through the thickness, [6.789, 6.797] with 6 and [6.797, 6.805] with 8: no isochoric snap for eta below about 6.80.
Fig. 3A, read at the 60 deg tick, puts the end of the no-snap region at eta of about 6.3 (the neighbouring cell
column gives 7.1; the map has cells of 0.5 in eta). At eta_c the volume maximum and minimum are
born together (a cusp): at the upper end of each bracket V_L - V_M is 6.6e-5, 6.4e-5 and 1.7e-5 (nt 4, 6, 8), and
Delta E grows from zero: with 8 elements 4.1e-9 at eta = 6.805, 6.5e-8 at 6.8125, 3.1e-6 at 6.875, 2.1e-5 at 7.0 and
2.1e-4 at 7.5 (mu R^3); with 4 elements 8.5e-4 at 8.5 and 1.36e-3 at 10.

## Part 3: survey methods on the transition state at fixed volume (Delta V / R^3 = 0.70)

The question: given only the two stable shapes A and B at a fixed volume, does a general method find the
transition state S between them, and at what cost? Same cap and mesh as Part 2 (roller, 4 elements through the
thickness); `compare_methods.py --kappa K` runs every row for one ratio kappa/mu. The volume constraint is eliminated
exactly for the methods that need an unconstrained energy (385 unknowns); the bordered Newton, the probe and the path
keep the pressure as a Lagrange multiplier. The path methods and the first climb work in coordinates scaled by the
Hessian at A. The "drag start" is 5 equilibria at fixed volume with the pole node held at equally spaced positions
between A and B; all lie at most 1.23e-4 mu R^3 above A (kappa/mu = 1e4), below the barrier. Part 3 still holds the
pole node, which works on this 4-element mesh but not on finer ones (Part 2, item 3); it was not rerun with the pole
region. Each
row is run from 3 random perturbations of its start (seeds 0, 1, 2; the perturbation raises the energy at A by about
0.1 of the barrier); the probe and the path are deterministic and run once. A run succeeds when its end point, after a
final Newton refinement, is a stationary point with one negative eigenvalue on the constraint and the energy of S
within 1e-6 of the barrier; the methods' own convergence is not required (NEB, for example, succeeds at
kappa/mu = 1e3 and 1e2 with its band not converged after 3000 to 5000 iterations). "Repository defaults" are the
parameters of `reconfig.neb` as shipped. A row marked "corrected set-up" was added after a set-up failure of the row
above it and does not replace it: the scaled NEB keeps its images in the valid range, and the second climb uses the
exact softest mode in the original coordinates. As in Part 2, all shapes are axisymmetric, so S is the transition
state among axisymmetric shapes.

**Cost basis.** Every evaluation is counted by kind and converted into gradients of the full model (0.11 ms each)
with ratios measured once by `studies/cost.py` (`results/cost.json`): energy 0.41, sparse Hessian 11.5, gradient of
the reduced energy 2.26, its value 1.32, a Hessian-vector product of the reduced energy 9.6, a dense Hessian of the
reduced energy 453. The final Newton refinement of the reduced energy uses dense Hessians, so a few Newton steps
cost as much as several hundred gradients.

**Set-up or method.** A failure is one of the set-up when it is traced to a choice made here: a step in absolute
units that sends images out of the model's valid range within 2 or 3 iterations; coordinates in which every
direction at A has curvature 1, so that the softest mode at A is arbitrary; a start far from S; or another set-up of
the same method succeeds at the same kappa/mu (rule applied by `studies/tables.py`). It is one of the method when no
error of the set-up was found and no set-up tried here succeeds at that kappa/mu; a set-up not tried might.

**Runs that end at S, out of the seeds run.**

| method | set-up | kappa/mu = 1e4 | kappa/mu = 1e3 | kappa/mu = 1e2 |
|---|---|---|---|---|
| NEB + Newton | repository defaults, straight start | 0/3 | 0/3 | 3/3 |
| NEB + Newton | repository defaults, drag start | 0/3 | 3/3 | 3/3 |
| NEB + Newton | spring = barrier / spacing^2, dt 0.01, drag start (corrected set-up) | 0/3 | 0/3 | 0/3 |
| string + Newton | 7 images (drag start), 30 iterations of 20 L-BFGS steps | 0/3 | 3/3 | 3/3 |
| BITSS + Newton | between the drag images next to the highest | 0/3 | 0/3 | 1/3 |
| BITSS + Newton | from the two stable shapes (straight start) | 0/1 | 0/1 | 0/1 |
| climb + Newton | coordinates preconditioned at A, start at A | 0/3 | 0/3 | 0/3 |
| climb + Newton | original coordinates, exact mode every 20 steps, start pushed along the softest mode at A (corrected set-up) | 0/3 | 0/3 | 1/3 |
| bordered Newton | from the straight-line midpoint, randomly perturbed | 0/3 | 0/3 | 0/3 |
| bordered Newton | from the highest drag image, randomly perturbed | 0/3 | 0/3 | 1/3 |
| probe at fixed volume + bordered Newton | pole held, volume held (continuation) | 1/1 | 1/1 | 1/1 |
| pressure-volume path, crossing V = V0 | the path of Part 1 (continuation in the volume) | 1/1 | 1/1 | 1/1 |

Every failed run ended without a converged end point (the final Newton did not converge, or an image left the valid
range), except one bordered Newton run at kappa/mu = 1e2 (seed 2), which converged to the stable shape A
(`python studies/tables.py` also prints the end point of each seed and each method's own message).

**Whose failure it is.**

| method | set-up | kappa/mu = 1e4 | kappa/mu = 1e3 | kappa/mu = 1e2 |
|---|---|---|---|---|
| NEB + Newton | repository defaults, straight start | set-up: images leave the valid range | set-up: images leave the valid range | - |
| NEB + Newton | repository defaults, drag start | set-up: images leave the valid range | - | - |
| NEB + Newton | spring = barrier / spacing^2, dt 0.01, drag start (corrected set-up) | method | set-up: another set-up of this method succeeds | set-up: another set-up of this method succeeds |
| string + Newton | 7 images (drag start), 30 iterations of 20 L-BFGS steps | method | - | - |
| BITSS + Newton | between the drag images next to the highest | method | method | method |
| BITSS + Newton | from the two stable shapes (straight start) | method | method | set-up: another set-up of this method succeeds |
| climb + Newton | coordinates preconditioned at A, start at A | set-up: arbitrary mode at A | set-up: arbitrary mode at A | set-up: arbitrary mode at A |
| climb + Newton | original coordinates, exact mode every 20 steps, start pushed along the softest mode at A (corrected set-up) | method | method | method |
| bordered Newton | from the straight-line midpoint, randomly perturbed | set-up: start far from S | set-up: start far from S | set-up: start far from S |
| bordered Newton | from the highest drag image, randomly perturbed | method: small basin | method: small basin | method: small basin |
| probe at fixed volume + bordered Newton | pole held, volume held (continuation) | - | - | - |
| pressure-volume path, crossing V = V0 | the path of Part 1 (continuation in the volume) | - | - | - |

**Cost per run, in gradients of the full model** (range over the seeds).

| method | set-up | kappa/mu = 1e4 | kappa/mu = 1e3 | kappa/mu = 1e2 |
|---|---|---|---|---|
| NEB + Newton | repository defaults, straight start | 49 | 49 | 1.1e+05 |
| NEB + Newton | repository defaults, drag start | 50 | 1.1e+05 | 1.1e+05 |
| NEB + Newton | spring = barrier / spacing^2, dt 0.01, drag start (corrected set-up) | 1.3e+05 | 1.3e+05 | 1.3e+05 |
| string + Newton | 7 images (drag start), 30 iterations of 20 L-BFGS steps | 5.9e+04 to 6.6e+04 | 2.8e+04 to 3.2e+04 | 3.5e+04 to 3.7e+04 |
| BITSS + Newton | between the drag images next to the highest | 8.8e+04 | 1e+05 to 1.1e+05 | 4.4e+04 to 1.1e+05 |
| BITSS + Newton | from the two stable shapes (straight start) | 7.4e+04 | 1.1e+05 | 1.1e+05 |
| climb + Newton | coordinates preconditioned at A, start at A | 1.2e+04 to 4.4e+05 | 2.4e+04 | 2.3e+03 to 3.8e+04 |
| climb + Newton | original coordinates, exact mode every 20 steps, start pushed along the softest mode at A (corrected set-up) | 1.8e+05 | 1.8e+05 | 1.6e+05 to 1.8e+05 |
| bordered Newton | from the straight-line midpoint, randomly perturbed | 6.1e+02 | 6.1e+02 | 6.2e+02 |
| bordered Newton | from the highest drag image, randomly perturbed | 6e+02 | 6e+02 | 1.9e+02 to 6e+02 |
| probe at fixed volume + bordered Newton | pole held, volume held (continuation) | 5.3e+03 | 2.6e+03 | 2.2e+03 |
| pressure-volume path, crossing V = V0 | the path of Part 1 (continuation in the volume) | 1.2e+04 | 8e+03 | 5.4e+03 |

**Why the general methods fail at kappa/mu = 1e4: a hypothesis and its test.** In the coordinates used, the straight
line from A to B passes through states of high volumetric energy: its highest point lies 12.2 mu R^3 above A, 9.2e4
times the barrier. Hypothesis: the near-incompressibility defeats these methods, because interpolated states are
very high in energy and steps sized for the soft directions are unstable in the stiff volumetric ones. Test: the same
methods, seeds and budgets at kappa/mu = 1e3 and 1e2.

| kappa/mu | barrier A to B (mu R^3) | highest energy on the straight line A-B, minus E_A (mu R^3) | straight-line maximum over the barrier | wall time of the series (min) |
|---|---|---|---|---|
| 1e4 | 1.3257e-04 | 12.22 | 9.22e+04 | 7.3 |
| 1e3 | 1.3315e-04 | 1.226 | 9.2e+03 | 8.8 |
| 1e2 | 1.3895e-04 | 0.1259 | 906 | 10.7 |

The straight-line maximum falls in proportion to kappa/mu, while the barrier changes by 0.4 % and 4.8 % and the
limit volume V_L by 0.04 % and 0.4 % (0.7810, 0.7813, 0.7842): near A, S and B the landscape is nearly the same.
NEB with the repository defaults from the drag start, followed by Newton, then succeeds in 3 of 3 seeds at both lower
ratios, and from the straight start at 1e2; the string followed by Newton succeeds in 3 of 3 at both. For these two
methods the test supports the hypothesis. BITSS (1 of 3 seeds between the drag images at 1e2, none otherwise), the
climb pushed along the soft mode (1 of 3 at 1e2) and bordered Newton from perturbed starts (1 of 3 from the highest
drag image at 1e2) stay unreliable at the lower ratios: their failures are not explained by near-incompressibility,
and their cause was not established. The scaled NEB removes the failure it was meant to remove (its images stay in
the valid range at 1e4), but it fails at every ratio, including those at which the defaults succeed.

**What this shows, for this case only** (roller cap, 4 elements through the thickness, Delta V / R^3 = 0.70, the
set-ups and budgets in the tables, 3 seeds). At kappa/mu = 1e4 none of the general methods tried found S. The two
methods that keep the volume constraint and follow a branch by continuation found it: the probe at fixed volume
(pole node held) followed by bordered Newton from its maximum, at 5.3e3 gradients, and the pressure-volume path of
Part 1, whose crossings with V = V0 are A, S and B (1.2e4 for the whole path from rest to Delta V / R^3 = 1.06,
which gives these states at every volume on the branch). The probe row holds on this mesh and volume only: with the
pole node held, Newton from the curve's highest point does not converge on 8 and 12 elements, and at
Delta V / R^3 = 0.75 it converges to A even on 4 elements; with the pole region held it converges to S on 4, 8 and
12 elements at both volumes (`studies/probe_mesh.py`). At kappa/mu = 1e3 and 1e2 NEB and the string find S at
2.8e4 to 1.1e5 gradients per run. Other meshes, volumes, numbers of images and step sizes were not tested.

## Files

`run.py` (Parts 1 and 2, checks), `caps.py` (cases, snap summary), `landscape.py` (stationary points at fixed
volume, barriers, probe profile, critical mode), `methods.py` and `compare_methods.py` (Part 3), `studies/` (cost,
convergence, eta scan and the probe on finer meshes, with their run times; `tables.py` prints the README tables from
`results/`), `expected.toml` (every compared value with its tolerance, basis and source), `paper_readings.toml`
(readings of the paper's figures used in the actuator note), `SETUP.md`, `DEMO.md`, figures, `results/` (JSON of the
runs).

The comparison of the review that adds a candidate rim, with dimensions inferred from the paper's
renderings, was made with separate scripts that are not part of this repository.
