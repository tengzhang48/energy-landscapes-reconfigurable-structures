# Setup of the magnetic ribbon, from the paper and from the authors' code

Paper: Z. Wang, G. Alkuino, S. J. Avis, Y. Li, X. Zhang, Y. Zhang, S. Li, H. Kusumaatmaja, T. Zhang, X. Wang,
"Magnetically reconfigurable multistable ribbon arrays for liquid manipulation", *Device* 4, 100986 (2026),
doi 10.1016/j.device.2025.100986. Page numbers below are the article's (p. 1 to 15) and the supplement's (S p. 1
to 11).

Code: Zenodo record 10.5281/zenodo.16934736 (version of 24 August 2025), archive `Magnetic_acutation.zip`:
`matlab/creased_ribbon_lammps_octa_20240207.m` (lattice and magnetic forces), the Abaqus mesh
`creased_ribbon_3D_01mm_m03_t18c09_1207.inp`, and for each of three runs (`Lmag-cw`, `Rmag-cw`, `Cmag-ccw`) the
LAMMPS input `in.lat_magnetic_creased_ribbon`, data file, force file and `log.lammps` (LAMMPS 23 Jun 2022);
`improper_octa.cpp` (the volumetric term). The liquid parts of the record are not used.

The code's units: length 0.1 mm, time 0.1 ms, force 1 uN, energy 1e-10 J, stress 100 Pa, density 100 kg/m^3
(comment in the MATLAB file). Energies in this example are reported in uJ (1 code unit = 1e-4 uJ).

## Geometry

| Quantity | Value | Source |
|---|---|---|
| ribbon between the pads | 7.51 mm long, 0.82 mm wide | mesh (x from 0.92 to 8.43 mm, y from -0.41 to 0.41 mm) |
| parts along the ribbon | crease 0.34, left segment 1.87, crease 0.51, centre segment 2.07, crease 0.51, right segment 1.87, crease 0.34 mm | mesh |
| segment thickness | 0.18 mm (6 element layers) | mesh (file name "t18"); the paper's film is 200 um (p. 12) |
| crease thickness | 0.09 mm, the bottom half of the section (3 layers) | mesh ("c09") |
| pads (bonding sites) | 0.92 mm long, 1.54 mm wide, 0.18 mm thick | mesh |
| elements | 54,774 trilinear hexahedra (C3D8R in Abaqus), 67,536 nodes, size about 0.03 mm | mesh; paper p. 12: "~55,000 hexahedral elements, with an average size of 0.03 mm" |

The ribbon in the experiments (Fig. S1) spans about 4.5 mm between bonding sites in the centre-peak state (base
4.61 and 4.46 mm, heights 2.76 and 2.63 mm, S p. 2); the simulated ribbon spans 5.26 mm between its pads after
compression. The paper does not give the simulated geometry; the mesh is the source.

## Material

| Quantity | Paper | Code | Used |
|---|---|---|---|
| energy density | G/2 (I1 - 3) + K/2 (ln J)^2 - G ln J - (1/mu0) F B~r . B^a (p. 12) | the same, through springs, `improper_style octa` and nodal forces | same |
| shear modulus | G = 0.72 MPa (p. 12) | mu = 0.72e6/1e2 | 7200 code units |
| (ln J)^2 coefficient | K = 10 G, called the bulk modulus (p. 12) | lambda = 10 mu, called the Lamé constant | 10 G. The numbers agree; the name differs: the small-strain bulk modulus of this energy is K + 2G/3 = 10.67 G (Poisson's ratio 0.455) |
| density | 2.0 g/cm^3 (p. 12) | rho = 2e3/1e2 | 20 code units |

## The lattice model (paper p. 12, ref. 45; MATLAB file)

- Each hexahedron becomes 28 harmonic springs of zero rest length, one per node pair, with LAMMPS stiffness
  K = -mu/2 int(dN_a . dN_b) (2 x 2 x 2 Gauss points), merged over shared node pairs: 761,894 springs, of which
  75,784 have negative stiffness. Their energy equals the element's G/2 I1 term.
- Volumetric term per element: v0 (-G ln J + K/2 (ln J)^2), J = V/v0 with V the exact volume of the deformed
  trilinear element (`improper_octa.cpp`). It computes forces only: the logged `PotEng` contains springs (and, in
  the magnetic stage, gravity), not this term.
- Magnetic energy: nodal forces f_a = (1/mu0) B^a (B~r . int dN_a) computed once in the reference state
  (constant), so the magnetic energy is -sum f_a . x_a. Valid only for a uniform field (p. 12).
- Masses: row sums of the consistent mass matrix.

## Magnetisation (paper pp. 3, 12; Fig. 2 "simulation setup"; MATLAB file)

Magnetising field along the ribbon, from right to left (-x) (p. 11-12). In the model the remanent flux of each
part in the flat reference state points at pi minus the part's inclination in the shape it was magnetised in
("subtracting the inclined angle from the magnetizing field angle", p. 12). The angles (from +x towards +z):

| Pattern | left segment (+ left half of crease 2) | centre segment (+ inner halves of creases 2, 3) | right segment (+ right half of crease 3) | creases 1 and 4 |
|---|---|---|---|---|
| flat | 180 | 180 | 180 | 180 |
| left-peak | 110 | -120 | 180 | 180 |
| centre-peak | 120 | 180 | -120 | 180 |
| right-peak | 180 | 120 | -110 | 180 |

Source: the MATLAB file; Fig. 2 (green arrows) agrees. The element columns centred exactly on the part boundaries
33.85 and 59.65 (code units) fall in the centre part in the authors' single-precision mesh; this is kept. The
field strength is b = B~r B^a / (mu0 G).

## Loading and boundary conditions (LAMMPS input; paper p. 12)

| Step | Code | Paper |
|---|---|---|
| fixed ends | all nodes with centred x < -37.5 or > 37.5 (the two pads, all of their thickness): zero force and velocity | "The bottom surface of each end of the ribbon was held fixed" |
| buckling | box shrunk 30 % in x over 0.05 s with all coordinates remapped (`fix deform x erate -0.0006`, 1e6 steps); the pads move in with it. Cylindrical indenter (radius 1 mm, axis along y, at x = 0, rising from z = -1.1 to 1.4 mm, K = 200) during the compression | "the simulation box was slowly deformed, and an indenter was introduced to push the ribbon to one of the left-, center-, and right-peak states" |
| start state of all three runs | centre peak (indenter at x = 0); relaxed 0.1 s without the indenter | the paper says the indenter set one of the three states |
| adhesion | `fix wall/lj93 zlo -1.0 0.25 0.10 1.0`: eps = 2.5e-11 J, sigma = 0.01 mm, cutoff 0.1 mm, on every node; the wall is 0.01 mm below the bottom surface | eps = 2.5e-10 J, sigma = 0.1 mm, cutoff 1 mm, "an effective adhesion energy of 36 mJ/m^2" (p. 12): each value is ten times the deposited one. With the node density of the deposited mesh the deposited values give 29 mJ/m^2 in the model; the text states 36 mJ/m^2 (how it was obtained is not stated). The deposited values are used |
| gravity | 9.8 m/s^2 along -z on every node (energy counted in the magnetic stage) | not mentioned |
| damping | `fix langevin`, damping time 0.1 ms; temperature 0.01 (compression) and 1e-4 (afterwards) code units, i.e. 1e-12 and 1e-14 J | not mentioned |
| time step | 0.0005 = 50 ns | 50 ns (p. 12) |
| y-motion in the magnetic stage | frozen: `fix setforce NULL 0.0 NULL`, y-velocities set to zero | not mentioned |
| field strength | b = 0.01 (`variable bmax equal 0.01`, also in all three logs) | b = 0.02 "most consistent with the observed deformation" (p. 12) |
| field ramp and hold | b ramped linearly from 0 over 0.1 s at the start angle, then held 0.15 s | the same (p. 12) |
| rotation | 180 deg in 0.25 s, pause 0.05 s, 180 deg in 0.25 s, hold 0.05 s (period 0.5 s) | "rotated the external magnetic field at a period of 0.5 s" (p. 12) |
| left-magnetised run (Fig. 2A) | start 180 deg (field to -x), clockwise: 180 -> 0, pause, 0 -> -180 | field to the left, then right, then left |
| right-magnetised run (Fig. S3) | the same as the left-magnetised run | the same |
| centre-magnetised run (Fig. 2B) | start 2 deg (the bias of p. 3-4), counterclockwise: 2 -> 182, pause, 182 -> 362 | field "at a small angle from the x axis", then counterclockwise |
| flat-magnetised run (Fig. 2C) | no input in the archive (the force file exists); here taken as the left-magnetised protocol (start 180 deg, clockwise), which matches the field directions drawn in Fig. 2C | field to the left, right, left |

Field angle phi is measured from +x towards +z (z up, x along the ribbon from left to right). Clockwise, as seen
in the paper's figures, means decreasing phi.

## What the paper reports (Fig. 2, pp. 3-5, Fig. S3)

- Three stable states without a field: centre, left and right peak (pp. 2, 3; Fig. S1).
- Left-magnetised: left peak with the field to the left, right peak after 180 deg clockwise, left peak after a
  further 180 deg (Fig. 2A). The sentence on p. 3 reads: "Further clockwise rotation returns the ribbon
  structure to the right-peak state." Fig. 2A, its caption and the deposited snapshot show the left-peak state;
  this example compares with the figure. The centre peak is never reached.
- Right-magnetised: the mirror image (Fig. S3): right peak, then left, then right.
- Centre-magnetised: right peak at about 0 deg, centre peak after 180 deg counterclockwise, left peak after
  another 180 deg (Fig. 2B).
- Flat-magnetised: no change of state, centre peak throughout (Fig. 2C).
- No field angles of the switches are given in the paper; the authors' logs give them (kinetic-energy peaks):
  left-magnetised L -> R at 4-7 deg, then in the second rotation a main event at -87 to -91 deg and a small one
  at -162.5 deg; right-magnetised R -> L at 33-39 deg and L -> R at -129 to -141 deg; centre-magnetised C -> R
  during the ramp at 2 deg (b = 0.007-0.0085), R -> C at 72-74 deg, C -> L at 312 deg.
- The paper computes no transition states, paths or barriers (text searched for saddle, transition state,
  elastic band, string method, minimum energy path, barrier, energy landscape).

## Statements about the paper checked against its text

| Item | Status |
|---|---|
| creased magnetic ribbons, three stable shapes (centre, left, right peak) | confirmed (pp. 2-3, Fig. S1) |
| switched by rotating an approximately uniform field | confirmed (Fig. 2 caption; p. 12) |
| magnetised while held in one shape; the remanence rotates with the material | confirmed (p. 12) |
| left-magnetised: left and right only; centre-magnetised: all three; flat: none | confirmed (pp. 3-5, Fig. 2) |
| the flat-magnetised ribbon still has its stable shapes | not stated; implied (its states are mechanical) and computed here |
| magnetic lattice model in LAMMPS, hexahedra converted to springs, hard-magnetic soft material | confirmed (p. 12; code) |
| no path search in the paper | confirmed (text search) |

## Choices made here and how each is tested

1. **Elements across the width.** The magnetic stage of the authors' input freezes y but keeps x and z free at
   every node. Here x and z are assumed in addition to be the same across the width. For such width-uniform
   deformations a mesh with fewer elements across the width (same x-planes and layers) has exactly the same
   energy per width if the wall strength per node is scaled by 28/(n_y + 1) (verification/magnetic_lattice,
   check C, to 1e-15). The assumption itself is tested at the zero-field minima only (check G: in the
   27-element model with x and z free at every node, C and L relax by 40 and 36 code units, 0.8 % of the
   ribbon's elastic energy; E(L) - E(C) 1417.7 against 1413.2; both stay minima with the same lowest modes).
   Saddles and folds under field are not tested in full width. In the buckling stage (y free) the one-element-wide mesh can twist and escape sideways,
   so there the two nodes across the width move symmetrically; the resulting centre state, relaxed in the
   authors' full-width model, is compared with their log (checks E and F).
2. **Pads.** All pad nodes are fixed, so only their planes next to the ribbon enter; pad elements are dropped.
3. **Field strength.** The deposited inputs set B~r B^a/(mu0 G) = 0.01 (`variable bmax`, echoed in the three
   logs); the methods text gives 0.02. Both refer to the same normalisation (the deposited force files correspond
   to B~r B^a/(mu0 G) = 1). Which value was used for Fig. 2 cannot be decided from the archive. The comparison
   with the deposited logs uses 0.01; the quasi-static protocol is also run at 0.02.
4. **Start states.** The centre-peak state is found along the authors' path, quasi-statically (compression
   with the rising indenter, then the indenter removed and the ribbon relaxed); their dynamic buckling is
   compared through their logged energy of the buckled state (checks E and F).
5. **Dynamics.** Velocity Verlet with the Langevin friction of the code (damping time 0.1 ms) and its
   temperature 1e-4, at a time step of 200 ns (the code's is 50 ns; 200 ns is 70 % of the stability limit,
   285 ns). Checks: `dt_check.py` (segment heights within 0.27 um of the 50 ns run over 150 time units after the
   field is switched on); the four patterns at 100 and 200 ns reach the same states at the end of the ramp; the
   centre's second-rotation switch at 100 ns peaks at the same angle as at 200 ns (window). The whole protocol was
   run in two GPU runs, the second started after the pause from the saved positions (velocities zero, thermostat
   re-seeded).
6. **Flat-magnetised protocol.** As stated above (no input in the archive).
