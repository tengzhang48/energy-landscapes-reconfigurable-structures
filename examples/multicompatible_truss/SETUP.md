# Setup: the multi-compatible truss structures of Ai et al. (2024)

Paper: L. Ai, S. Yin, W. He, P. Zhang, Y. Li, "Easy-to-actuate multi-compatible truss structures with
prescribed reconfiguration", Nat. Commun. 15, 4886 (2024), doi:10.1038/s41467-024-49210-3.
References below: main text by page, supplement (SI) by section and equation, source-data sheets by
name, and the published MATLAB code (Supplementary Code 1, `SC1_StepbyStep2P4B.m`) by line.

## The idea

Plates joined by pin-jointed bars. The bar rest lengths are chosen so that every bar is at its rest
length at several prescribed poses of the moving plate(s); at those poses the strain energy is zero
and the structure is stable ("multi-compatibility", Eqs. 1-2 of the main text, SI Sec. 2). Between the
prescribed poses the bars must deform, so energy barriers separate the states.

## The two structures of this example (Stage 1: planar)

| Item | 2P4B | 3P6B | Source |
|---|---|---|---|
| plates | 2 (1 fixed at the ground) | 3 (1 fixed) | Fig. 2a, c |
| bars between plates | 4, rest lengths 2.0624, 2.0372, 2.0523, 2.0747 | 6, rest lengths 2.9714, 2.2239, 2.6474, 2.6474, 2.5425, 2.9142 | SI Table 1; this file, below |
| prescribed poses of plate 2 | P = (0,0), (2,3), (4,1); theta = 0, −30°, −5° | P = (−2,−1), (−1.5,2), (3,0); theta = 0, +30°, +60° | SI Eq. 54 and Table 1; SI Eq. 55 |
| prescribed poses of plate 3 | — | P = (−3,1), (1.5,2), (1.5,−2); theta = 0, +30°, +15° | SI Eq. 55 |
| designed stable states | 3 | 3 | Fig. 2a, c |
| bar stiffness (N/m) | 1 | 0.1 | main text p. 5 |
| plate stiffness (N/m, triangulated truss bars) | 10 | 40 | main text p. 5-6 |
| "elastic bands" | 10 | 0.5 | main text p. 5-6; read as the NEB spring constant of SI Sec. 4.2 |

Geometry files: `data/p2p4b_geometry.json` and `data/p3p6b_geometry.json` (node coordinates at
configuration 1, fixed nodes, bars with rest lengths).

- The 2P4B geometry is the paper's own solution, SI Table 1 (Sec. 11.4.3). One printed value is
  inconsistent: the y coordinate of joint A14 at configuration 2 prints as 2.5526, while the exact
  prescribed pose of the printed configuration-1 joints gives 2.5559; all other eleven joints of that
  configuration, and all joints of configuration 3, match their exact poses to at most 9e-05. We use
  2.5559 and note the correction here. With it, the bar lengths at the three poses agree to 2.3e-04
  (  the table prints four decimals) and the residual energy at each pose is below 2e-6 J. The poses of
  Table 1 correspond to theta = 0, −30°, −5° (SI Eq. 54 prints the negative signs; Eq. 62 and line 8
  of SC1 print +30°, +5°; the printed coordinates match the negative angles).
- The 3P6B geometry was reconstructed from the source data of SI Figs. 11d and 12d (MATLAB figure
  files; 52 frames per path, six bars per frame in bar-fixed reference frames). The twelve bar
  endpoints were grouped into three plates of four joints by distance constancy over all frames; the
  bar rest lengths are equal at configurations 1, 2 and 3 to 1e-13; the rotations of the moving plates
  between the configurations are +30.000°/+60.000° and +30.000°/+15.000°, matching SI Eq. 55, and the
  translation part fixes the global frame with a residual of 8e-10. So the reconstruction is the
  paper's own 3P6B design.

## Model

Planar pin-jointed truss. Each bar is a two-node linear axial spring with energy

E = k/2 (l − l0)^2,

the form obtained by integrating the truss force law t = k·x of SI Eq. 32 (x is the elongation); the
paper does not divide by l0. The plates are triangulated: each plate's four joints are joined by four
edge bars and one diagonal (5 bars per moving plate) with the plate stiffness; the ground plate's
nodes are fixed and its bars carry no energy. The stiffness values are model values used by the
authors for the path finding (main text p. 5), not stiffnesses of the printed parts.

- 2P4B: 8 nodes (4 fixed), 4 bars k = 1 N/m, 5 plate bars k = 10 N/m; 8 free degrees of freedom.
- 3P6B: 12 nodes (4 fixed), 6 bars k = 0.1 N/m, 10 plate bars k = 40 N/m; 16 free degrees of freedom.

Which diagonal stiffens a plate is not stated in the paper or the code; we use the diagonal
(node 0, node 2) of each plate's joint ordering. The plate is stiff either way and its bars stay at
rest length at every prescribed pose, so the prescribed rest poses are compatible with either diagonal; additional folded configurations can depend on it.

## What the paper computes, and the references we check against

- Minimum-energy paths between Config. 1 and 2 and between 2 and 3 by the nudged elastic band
  (main text p. 5, Fig. 4a-d, SI Sec. 4.2, 52 images; our paths use this repository's methods).
  We compare energy above each path’s initial value. The horizontal coordinates are computed model arc length and published image order, each scaled to unit length.
- For 2P4B the all-elastic 1111 series on SI Fig. 6 gives 0.003402 and 0.033621 J, consistent with the plotted scale and the first-path values of SI Eq. 60. The Fig. 4 worksheet lists much larger peaks of 0.025355 and 0.256139 J for these two paths. The workbook does not explain the discrepancy. SI Eq. 58 includes a fifth moving-plate reference point P. Our four-joint triangulation is a reduced representation.
- The 3P6B path 1-2 passes a local minimum at Ee = 0.00334 J and path 2-3 one at Ee = 2.3e-05 J
  (Fig. 4c; the paper reports "two additional locally stable states").
- Pulling actuation: one cable between a ground node R and a node S of a moving plate, chosen so that
  L(R, S) decreases monotonically along the path (main text Eq. 3, Fig. 1d, SI Sec. 5). The paper's
  R and S are shown graphically in Fig. 4e, f; their numbers are not published, so we optimize R and
  S with the paper's own criterion (Eq. 3) on our paths and state that the mounting points are ours.
- Cable-force experiments (Figs. 5 and 6, sheets 'Fig. 5' and 'Fig. 6'): the force returns to zero
  when the structure reaches a stable state; for the 3P6B it returns to zero in the middle of each
  pull at the intermediate stable states. Force magnitudes depend on the printed TPU parts and are
  not expected to match the truss model; only the shape and the zero crossings are compared, as
  differences, not like-for-like.

## Items of the task table checked against the paper

| Item | Confirmed? | Where |
|---|---|---|
| multi-compatibility concept, Eqs. 1-2 | yes | main text Eqs. 1-2, SI Sec. 2 |
| 2P4B prescribed poses P = (0,0),(2,3),(4,1) | yes | SI Eq. 54, Eq. 61 |
| 2P4B rotations theta = 0, 30°, 5° | sign: SI Eq. 62 and SC1 line 8 print +30°, +5°; SI Eq. 54 prints −30°, −5°, and the published Table-1 coordinates match the negative angles (max deviation 0.0034) | SI Secs. 11.1, 11.4 |
| 3P6B: three plates, six bars, tri-stable, two moving plates with three poses each | yes | Fig. 2c, SI Eq. 55 |
| truss model, stiffnesses 10/1/10 and 40/0.1/0.5 N/m | yes | main text p. 5-6 |
| what the "elastic bands" are | not stated explicitly; read as the NEB springs of SI Sec. 4.2 (no elastic-band element appears in any structural equation); interpretation stated wherever used | main text p. 5-6, SI Sec. 4.2 |
| paths by NEB under PCA projection and in (Px, Py, theta) | yes | Fig. 4a-d, SI Secs. 4.2, 11.2 |
| two additional stable states on the 3P6B path | yes | Fig. 4c, sheet 'Fig. 4' |
| at least five additional stable states in the 3P6B prototype | yes (photographs only) | SI Sec. 11.3, SI Fig. 21 |
| cable criterion: L(R,S) monotonically decreasing | yes | Eq. 3, Fig. 1d, SI Sec. 5 |
| force-displacement experiments, Figs. 5-6, TPU relaxation | yes | Figs. 5-6, SI Sec. 9 |
| truss energy form k/2 (l−l0)^2 (no 1/l0) | yes (force law t = k x) | SI Eq. 32 |

## Inputs by source

| Input | Source |
|---|---|
| 2P4B node coordinates, bar rest lengths | SI Table 1 (paper's own design) |
| 3P6B node coordinates, bar rest lengths, topology | reconstructed from source-data MATLAB figures of SI Figs. 11d, 12d (paper's own design; method above) |
| prescribed poses | SI Eqs. 54, 55, 61-62 |
| stiffnesses | main text p. 5-6 |
| NEB spring constants ("elastic bands") | main text p. 5-6 (method parameter) |
| path reference data | 2P4B SI Fig. 6 (1111); 3P6B Fig. 4 |
| force experiment data | source-data sheets 'Fig. 5', 'Fig. 6' |
| cable mounting points R, S | computed here with Eq. 3 (not published numerically) |
| plate diagonals | chosen here (not stated in the paper) |

## Not confirmed / not available

- The exact numbers of the actuator mounting points R and S (only graphical, Fig. 4e, f).
- The NEB implementation details beyond SI Sec. 4.2 (step size, convergence tolerance) and the
  per-example feature matrices used for the PCA plots (SI Sec. 11.2 gives the 2P4B one).
- Which plate diagonal the authors triangulated with.
- Whether the "elastic bands" are the NEB springs (our reading) or a structural element (no evidence).
