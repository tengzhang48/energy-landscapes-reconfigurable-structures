# Meta-ribbon: a ring folded by kinks and creases

A closed loop of thin ribbon can be folded into a compact three-layer star in two ways (W. Huang, T. Yu, K. J.
Hsia, S. Adriaenssens, M. Liu, *Matter* 7, 3007 (2024), doi:10.1016/j.matt.2024.04.031): by corners cut into the
ribbon's own plane (kinks, angle psi at each of N corners of a polygon) or by folds across the ribbon (creases,
angle phi along N radial lines of an annulus). The paper finds that kinks fold the loop continuously and creases
make it jump, and that with both at every corner the path in the (psi, phi) plane decides which. Its "energy map"
is the energy of the shape that dynamic relaxation reaches at each pair of angles; it computes no transition
states, no paths between shapes and no barriers.

This example reproduces the paper's main results with the repository's shell (`reconfig.models.gingold_shell`)
instead of the paper's discrete elastic rod, and computes the landscape behind them: the families (branches) of
stable and unstable shapes with their stability index (the number of negative Hessian eigenvalues), the angles
where a stable shape ends, the interval in which two stable shapes coexist, the transition states between them
and the barriers. `DEMO.md` tells the story for a general reader; `SETUP_CARD.md` gives the setup in ten rows.

![setup](setup.png)

*The problem as modelled: (a) the open flat layout of the kinked strip, whose two ends are glued into a ring; (b) one
corner at its real size with the mesh and the ghost rows; (c) the creased annulus with its crease lines and the three
points that remove the rigid motions; (d) how a crease is imposed; (e, f) the held and moved points of Fig. 6.*

![snapshots](snapshots.png)

*Computed shapes along the crease fold (8 creases, top two rows: side and top views) and the kink fold (8 kinks,
bottom two rows), each with its angle, energy and stability index, and marked on the energy curves (right). Grey
shapes are unstable (index 1). All figures come from `python figures.py` (or `python run.py --plot`) in 8 s, from
the files in `results/` alone (the shapes from `results/figure_states.npz`).*

## Files

| File | What it does |
|---|---|
| `SETUP.md`, `SETUP_CARD.md` | the paper's model, inputs and protocols against this example's, with pages; the short card |
| `ring.py` | the ring as a shell: creases, kinks or both; energies in the paper's unit E = energy x l / GJ |
| `paths.py` | relaxation, sweeps, continuation, branch switching at a pitchfork |
| `switching.py` | the held path of Fig. 6 and the refinement of its zeros on the free ring |
| `methods.py` | the survey methods of Part 3 with their preconditioner |
| `studies/*.py` | the computations (table below); their results in `results/*.json` |
| `run.py` | model checks, the stored results, `check()`, the refinement report and `differences()` |
| `figures.py` | the figures, drawn from `results/` alone |
| `fold_check/` | later check: is the end of the open family a fold or a pitchfork? ([its README](fold_check/README.md)) |
| `states.py` | where the full states of the studies are kept; a study started without the states it needs stops and names the study to run first |
| `../../src/reconfig/models/closed_strip.py` | closed strips with the rest shape of an open flat strip |
| `../../src/reconfig/jax/continuation.py`, `newton.py` | pseudo-arclength continuation with the Hessian index, Newton steps |

The studies, in the order in which they must run. Each writes its result to `results/` and its full states (the node
positions along its families) to `$META_RIBBON_STATES` (default `states/` beside this file; about 100 MB in all, not
part of the repository); the last column names the studies whose full states it reads. A study started without
them stops and names the study to run first. The shapes drawn in the figures are kept in `results/figure_states.npz`
(121 kB, single precision), so `figures.py` needs no full states. Times are wall times on one core of a loaded
machine.

| Study (command) | Writes | Time | Reads the full states of |
|---|---|---|---|
| `sweep.py creases 8 --top 70 --no-down`; `sweep.py creases 6`; `sweep.py kinks 8 --top 44 --no-down` | `sweep_creases_N8`, `sweep_creases_N6`, `sweep_kinks_N8` | 456 s, 1190 s, 143 s | - |
| `branches.py creases 6 --only-A` | `branches_creases_N6` | 188 s | `sweep.py creases 6` |
| `crease_ts.py 8 --top 115`, then `crease_ts.py 8 --resume` | `crease_ts_N8` | 678 s | `sweep.py creases 8` |
| `folded.py 8`; `folded.py 8 --W 200` | `folded_N8`, `folded_N8_W200` | 160 s, 277 s | - |
| `bisect_index.py creases 8 folded_N8_down.npz`; the same with `folded_N8_W200_down.npz --W 200 --skip-above 31` | `bisect_folded_N8_down`, `bisect_folded_N8_W200_down` | 45 s, about 11 min | `folded.py 8`, `folded.py 8 --W 200` |
| `crease_table.py 8` | `crease_table_N8` | 103 s | `sweep.py creases 8`, `crease_ts.py`, `folded.py 8` |
| `kink_branch.py 8`; `kink_branch.py 8 --turns 1 --modes 2 --tag _sides`; `kink_branch.py 8 --resume kink_branch_N8_one_turn_mode2.npz --tag _sides_cont` | `kink_branch_N8`, `kink_branch_N8_sides`, `kink_branch_N8_sides_cont` | about 1200 s, 783 s, 609 s | - (the third command: the second's) |
| `rolling.py kinks 8 80` | `rolling_kinks_N8` | 19 s | `kink_branch.py` (first and second commands) |
| `ghost_check.py`; `corner_energy.py` | `ghost_check_kinks_N8`, `corner_energy_N8` | 40 s, 3 s | `rolling.py`; `kink_branch.py` (second and third commands) |
| `switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 --dmax 0.2 --max-points 150 --tag _A`, then `--ends` | `switch_kinks_N8_A` | 885 s, 20 s | `rolling.py`; `--ends`: the held path's own |
| `switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 --red 2,6 --dmax 0.06 --max-points 150 --tag _folds`, then `--ends` (the stored run started from the same state already refined at 80 deg) | `switch_creases_N8_folds` | 1112 s, 70 s | `crease_ts.py`; `--ends`: the held path's own |
| `methods_run.py kinks 8 80 --held _A`, then `--only string --seeds 1,2 --noise-energy 0.1 --append` | `methods_kinks_N8` | 1771 s, 187 s | `switch.py kinks ... --tag _A` and its `--ends` |
| `cuts.py psi120`; `cuts.py psi60 --kink-states kink_branch_N8_one_turn_mode2.npz --starts anchor_down,anchor_up,small_phi_up --max-points 300 --max-switches 1`; `cuts.py phi120 --starts small_psi_up,anchor_down --max-points 300 --max-switches 1`, then `--sweep-from small_psi_up --step 1 --top 53` | `cut_psi120`, `cut_psi60`, `cut_phi120`, `cut_phi120_sweep` | 811 s, 2540 s, 705 s, 350 s | -; `kink_branch.py` (second command); -; the first `cuts.py phi120` |
| `width_check.py 8 --W 200` | `width_check_N8_W200` | 1527 s | `folded.py 8 --W 200` |
| `model_checks.py` (part 4 alone: `--only sheared`) | `model_checks` | 393 s (2 s) | - |
| `figure_states.py` | `figure_states.npz` (the shapes of the figures) | 8 s | `sweep.py` (creases 8, kinks 8), `crease_ts.py`, `folded.py 8`, `kink_branch.py` (second and third commands), `rolling.py`, both `switch.py` held paths |

## The model and its checks

The strip has width w = l/100 and thickness w/20 (the paper's w/t, supp. p. 2), two rows of near-equilateral
triangles across, a straight seam across the strip at every fold, and a ghost row of triangles outside each edge.
Poisson's ratio 0.373 gives the shell the paper's stiffness ratios in the narrow-strip limit, a = 274.6 and b =
0.6866 (SETUP.md, section 1). Creases are rest angles of the seam hinges, made rigid by a penalty, as the paper makes
its folds stiff; as in the paper (p. 3013), the energy at the creases (here the penalty) is not part of E. Three
findings shaped this model; each is a test in `tests/test_closed_strip.py`:

- On right-angled triangles (a quad mesh cut along diagonals) the shell's shape operator gives 3.17 times the
  energy of a uniform twist (Koiter's D (1 - nu) tau^2); on equilateral triangles it is exact (ratio 1.0000), as is
  cylindrical bending on both. A folding ring twists everywhere, so the triangles are equilateral.
- The Gingold shell computes a triangle's curvature from the dihedral angles at its edges and takes the angle at an
  edge with no neighbour as zero. On this grid a strip bent along its length needs a non-zero angle there, so a
  straight strip closed into a band came out 30 % too stiff (17.58 against 13.55). The ghost rows, one row of
  triangles outside each free edge with Young's modulus 1e-6 of the strip's, make every boundary edge a hinge whose
  angle the strip sets itself (a discrete moment-free edge). Their energy is not part of E; on the band it is 2e-5
  and the band's energy is the same for ghost moduli 1e-4, 1e-6 and 1e-8. At the mitred corners of the kinked
  saddle they are not passive (Part 2.1).
- `kappa0` of the shell also acts on boundary edges. Creases are given by the rest angles `Th0`, which act on
  interior hinges only; with `kappa0` on boundary slots a creased strip cannot relax (residual energy 17 % of the
  fold's bending energy, fold angle 72.6-75.4 deg instead of 70 deg).

Checks against closed forms (`studies/model_checks.py`; energies in GJ / l):

| Quantity | Closed form | Shell | Difference | Remark |
|---|---|---|---|---|
| band (psi = 0), w = l/100, two rows | 2 pi^2 b = 13.551 | 13.765 | +1.58 % | rod = narrow-strip limit |
| band, w = l/200 | 13.551 | 13.634 | +0.61 % | |
| band, w = l/400 | 13.551 | 13.584 | +0.24 % | |
| band, w = l/100, four rows | 13.551 | 13.675 | +0.92 % | |
| twisted straight strip, no seam, 23 w long | GJ Phi^2 / 2L | 1.0196 x | +2.0 % | clamped ends |
| twisted strip with three seams | GJ Phi^2 / 2L | 1.0833 x | +8.3 % | each seam adds the twist energy of about 0.5 w |
| in-plane bending of a planar ring, a | (1 + nu)/2 (w/t)^2 = 274.6 | 412.7 (two rows), 309.1 (four rows) | +50 %, +12.5 % | a stays far above b |

Exact zero-energy shapes of the model (each E < 1e-12, `tests/test_meta_ribbon.py` and `run.py`): the flat octagon
(psi = 45 deg, E = 7e-22); the flat three-layer star (psi = 135 deg, E = 2e-21); the meta-ribbon polygons on
tan^2(psi/2) + tan^2(phi/2) = tan^2(k pi/8), k = 1, 3, built crease by crease, which close to 1e-12; the annulus
with two creases, which folds freely about its diameter (the paper's zero-energy mode, p. 3013); and the folded
creased annulus at the closure angle phi* (Part 1.1).

All numbers below are for w = l/100 and two rows of triangles unless a width is given; one refinement at w = l/200
is reported in Part 2.1.

## Part 1: the paper's results

All comparisons in this part are between two models (the paper's discrete elastic rod; this shell with rigid
creases), so they are reported as differences, without PASS or FAIL. Values of the paper are read from its figures
at 600 dpi (`expected.toml` gives the reading accuracy of each figure). The energies of the paper's Fig. 2F and Fig.
6 lie about 1.6 % above its own Fig. S3 at the same angle (15.53-15.58 against 15.29 at psi = 80 deg): two of the
paper's computations differ by that much.

### 1.1 Creases

**Eight creases.** Raising the crease angle from the flat annulus, the ring first keeps the eight-fold symmetry,
then takes a saddle-like open shape whose energy rises with phi; this family of shapes ends in a fold (the stable
shape meets a transition state and both disappear) at **phi = 116.31 deg** (w = l/100), where the ring has no stable
shape nearby and must jump to the folded three-layer star. The folded family has a zero-energy shape at the closure
angle **phi\* = 131.06 deg**. The creases of a flat annulus all pass through its centre, so the folded ring is a fold
about one vertex: an arc (rotation 2 pi/N about the normal) and a crease (rotation phi about a radial line) compose
to a rotation theta with cos(theta/2) = cos(pi/N) cos(phi/2), and the ring closes in three turns when theta = 6 pi/N,
that is when cos(phi\*/2) = cos(3 pi/N)/cos(pi/N). This is geometry, the same for the paper's rod and for the shell
at any width. The paper's computed curve for 8 creases (Fig. 3F) has its minimum at 131.3 +- 0.5 deg (read here by
parabola fits to the curve after the jump), at the closure angle; the paper's text gives 6 pi/N = 135 deg (p. 3013).

Energy of the open (unfolded, stable) family, 8 creases:

| phi (deg) | paper, Fig. 3F (read) | paper, Fig. S4 (read) | here | difference to Fig. 3F | what differs |
|---|---|---|---|---|---|
| 20 | 1.30 | 1.43 | 1.157 | -11 % (E read to +-0.45) | rod (dynamic relaxation; AUTO in Fig. S4) against shell |
| 40 | 4.80 | 4.72 | 4.828 | +0.6 % | same |
| 60 | 11.14 | 10.94 | 11.250 | +1.0 % | same |
| 80 | 20.57 | 20.13 | 20.790 | +1.1 % | same |
| 100 | 33.2 | 32.6 | 33.872 | +2.0 % | same |

Energy of the folded (stable) family, 8 creases:

| phi (deg) | paper, Fig. S4 (read) | here | difference | what differs |
|---|---|---|---|---|
| 40 | 51.1 | 53.00 | +3.7 % | rod (AUTO) against shell |
| 60 | 30.7 | 31.63 | +3.0 % | same |
| 80 | 15.6 | 16.00 | +2.6 % | same |
| 100 | 5.67 | 5.81 | +2.5 % | same |

Angles, 8 creases:

| Quantity | paper, value and source | here | difference | what differs |
|---|---|---|---|---|
| end of the open family (the jump on raising phi) | "~110 deg" (supp. p. 11); 112.1 deg (Fig. 3F, read); 109.9-111.5 deg (Fig. S4, read) | 116.31 deg (a fold), w = l/100; 113.71 deg at w = l/200 | +6.3 deg (l/100), +3.7 deg (l/200) against 110 | angle: rod against shell. Type: the paper's AUTO diagram shows a subcritical pitchfork and the shell has a true fold; our own rod also ends in a fold, near 113.9 deg, so rod against shell alone does not explain the type (`fold_check/`) |
| end of the folded family (the jump on lowering phi) | 29.0-30.7 deg (Fig. S4, read: the black line begins there) | 23.11 deg (w = l/100), 27.75 deg (w = l/200); a pitchfork, index 0 -> 2 | -7 deg at l/100, -2 deg at l/200 | rod against shell; the rod is the limit w/l -> 0 |
| equal energies of the two stable shapes | about 77 deg, E about 18 (Fig. S4, read) | 76.1 deg (w = l/100) | -1 deg | rod against shell |

**Six creases.** The stable family followed from the flat annulus keeps index 0 at all 98 points of the continuation
up to 165 deg and has no fold: no jump, as the paper reports for N <= 6 (p. 3013). Raising and lowering the angle give
the same energies to 1e-13. Other families of six creases were not searched for.

| phi (deg) | paper, Fig. 3D (read) | here | difference | what differs |
|---|---|---|---|---|
| 40 | 2.08 | 2.105 | +1.2 % | rod (dynamic relaxation) against shell |
| 80 | 8.83 | 8.975 | +1.6 % | same |
| 120 | 21.71 | 22.057 | +1.6 % | same |
| 155 | 39.6 | 40.471 | +2.2 % | same |

**Scaling with (N - 2)^2.** E/16 (six creases) and E/36 (eight) at 20, 40, 60 and 70 deg: 0.0313/0.0321,
0.1316/0.1341, 0.3050/0.3125, 0.4219/0.4335 (`run.py`): they collapse to within 2-3 %, as in the paper's Fig. 3K.
Other numbers of creases (the jump angles of Fig. 3E-I for N = 7, 9, 10, 11): not computed.

### 1.2 Kinks

**Eight kinks** (figure `kinks_N8.png`). From the cylindrical band (psi = 0) the ring bends into a dome whose
energy falls to zero at the flat octagon (psi = 45 deg); the sweep in 2-degree steps stays on one stable shape
(index 0 at every step). Above 45 deg the flat octagon is unstable: at psi = 45.087 deg two Hessian eigenvalues
cross zero together (a pair, from the octagon's symmetry) and two families of saddle-shaped rings leave it, one with
the saddle's peaks at side midpoints (index 0, stable) and one with the peaks at kinks (index 1). The stable saddle
deepens with psi: index 0 at all 599 continuation points from 45.09 to 132.25 deg, no fold, towards the flat
three-layer star at 135 deg (zero energy, an exact shape of the model). The families were followed from the band
and from the octagon; no search for other stable shapes with random starts was made. On the families found, the
ring folds without a jump, as the paper finds.

Energy of the stable family, 8 kinks:

| psi (deg) | paper, Fig. S3 (read) | paper, Fig. 2F (read) | here | difference to Fig. S3 | what differs |
|---|---|---|---|---|---|
| 20 | 10.9 | 10.99 | 11.064 | +1.5 % | rod (AUTO; dynamic relaxation in Fig. 2F) against shell |
| 40 | 2.85 | 2.95 | 2.893 | +1.5 % | same |
| 60 | 8.93 | 8.98 | 9.404 | +5.3 % | same |
| 80 | 15.29 | 15.58 | 16.517 | +8.0 % | same |
| 90 | 16.09 | | 17.656 | +9.7 % | same |
| 100 | 15.29 | 15.71 | 17.131 | +12.0 % | same |
| 120 | 8.93 | 9.30 | 10.666 | +19.4 % | same |

Not computed: the over-curved three-fold star above 135 deg (Fig. S3 to 160 deg) and other numbers of kinks (the
collapse against psi N of Fig. 2K).

On the saddle side the shell is stiffer than the rod, by 5 % at 60 deg and up to 19 % at 120 deg: the paper's
curve is symmetric about 90 deg, the shell's is not (9.404 at 60 deg, 10.666 at 120 deg). A hypothesis, not tested:
the finite corners. Each mitred corner is a region of length w tan(psi/2) on each side of the kink, where the rod has
a point. In the stable saddle the corner regions (the mitre and one cell on each side) carry 0.71, 0.66 and 0.54
times the energy per triangle of the rest of the strip at 60, 80 and 120 deg, on 18, 18 and 27 % of the triangles
(`studies/corner_energy.py`); if that missing share of deformation had to be taken up by the rest of the ring, E
would rise by about 5.4, 6.5 and 13.9 %, against the measured excess of 4.7-5.3, 6.0-8.0 and 14.7-19.4 % (Fig. 2F to
Fig. S3). The corner regions shrink in proportion to w; the run at w = l/200 that would test the hypothesis was not
made. Two other causes are excluded: the polygon layout shears the triangles near the corners (by up to tan(psi/2)),
but on a uniformly sheared equilateral grid the shell's energy of a uniform twist and of cylindrical bending is
exact to 3e-4 for shears up to 1.73 (`studies/model_checks.py`, part 4); and the in-plane stiffness of the two-row
strip (a = 413 instead of 274.6) acts only on the membrane energy, 0.381 of 16.517 (2.3 %) in the stable saddle at
80 deg (`studies/ghost_check.py`), so it accounts for at most about 1 % of E there. On the dome side the excess
(+1.5 % at 20 and 40 deg) is that of the band (+1.58 %).

### 1.3 Kinks and creases together: the four cuts of Fig. 4

The meta-ribbon of Fig. 4 is the octagon with straight sides, a kink psi and a crease phi at every corner; at psi = 0
it is the straight strip (the band) with eight creases, which closes as a rigid octagonal tube at phi = 45 deg.
Each cut is followed by continuation from the rigid polygon where it meets tan^2(psi/2) + tan^2(phi/2) =
tan^2(3 pi/8) (zero energy, three turns) and from the stable shape at its small end, with the index at every point
and branch switching at pitchforks (`studies/cuts.py`; figure `cuts_N8.png`; `python run.py --cut psi60`). The
shapes reached when the swept angle is raised from 0, as in the paper (w = l/100):

| Cut | paper (Fig. 4, read) | here | what differs |
|---|---|---|---|
| psi = 120 deg, phi raised (Fig. 4E) | continuous | continuous: index 0 along the whole path; at phi = 60.90 deg a pitchfork of two equal modes joins the saddle family to the three-turn family without a jump | rod against shell |
| psi = 60 deg, phi raised (Fig. 4D) | jump at phi = 94.3 deg (E 30.9 -> 9.2) | jump at the fold phi = 98.72 deg (E 34.0 -> 7.5): the kink-type saddle is stable from phi = 0 to 23.4 deg, the crease-type open shape from 22.4 deg to its fold; the two orientations exchange stability between 22.4 and 23.4 deg without a jump | +4.4 deg; rod against shell |
| phi = 60 deg, psi raised (Fig. 4B) | continuous | not computed, except that the three-turn family is stable from its rigid polygon (psi = 133.8 deg) down to 121.75 deg, where a pitchfork of two equal modes continues it with a stable branch | |
| phi = 120 deg, psi raised (Fig. 4C) | jump at psi = 52.8 deg (E 47.7 -> 1.3) | jump between psi = 52 and 53 deg (E 48.41 -> about 1.2): the open tube (E = 38.73 at psi = 0) followed by continuation to 9.1 deg, where the corrector failed, then by relaxation steps of 1 deg (the paper's protocol), stable up to 52 deg and lost at 53 deg; the folded shape is stable at every psi from 0 to 118.5 deg | rod against shell |

Energies along the cuts (`run.py` prints every reading of the paper beside the value here): psi = 120 deg, 10.72
against 9.33 at phi = 10 deg, 3.42 against 3.06 at 80 deg, 0.82 against 0.76 at 100 deg (+8 to +15 %, as for the
kinked ring at 120 deg, Part 1.2); phi = 120 deg, the open tube 39.02, 41.52, 43.97, 47.53 against 39.77, 41.78,
43.79, 46.61 at psi = 10, 30, 40, 50 deg (-1.9 to +2.0 %).

### 1.4 Rotated saddles switched by a held displacement (Fig. 6)

The kinks or creases break the ring's rotational symmetry, so the saddle-shaped ring can rest in a few
orientations, copies of one shape turned round the ring. The paper moves two points of the ring to a height d and
lets two others, at 90 degrees to them, slide on a horizontal line; raising d takes the ring from one copy to the
next. The marked points are side midpoints in Fig. 6A (kinks) and creases in Fig. 6D (creases: the lower red circle
sits on a cusp of the lower outline in every shape). Here the held path follows d by continuation from the stable
saddle, with the same points, and every zero of the force F = dE/dd is refined on the free ring
(`studies/switch.py`; `switching.py`; figures `switch_kinks_N8.png`, `switch_creases_N8.png`).

| Quantity | paper (Fig. 6, read) | here (w = l/100) | difference | what differs |
|---|---|---|---|---|
| 8 kinks, psi = 80 deg: E of the stable saddle | 15.530 | 16.517 | +6.4 % | rod against shell (Part 1.2) |
| 8 kinks: highest E on the path (the transition state, F = 0) | 15.555 | 16.548 | +6.4 % | same |
| 8 kinks: barrier | 0.025 | 0.031 (strip energy, ghost modulus 1e-6); depends on the ghost modulus (Part 2.1) | | not established at this mesh |
| 8 kinks: d of the stable / unstable shapes | 0, +-0.14 / +-0.095 | 0, +-0.1295 / +-0.0918 | -8 %, -3 % | same |
| 8 creases, phi = 80 deg: E of the stable saddle | 20.4398 | 20.7897 | +1.7 % | rod against shell with rigid creases |
| 8 creases: highest E on the path (the transition state, F = 0) | 20.4423 | 20.8008 | +1.8 % | same |
| 8 creases: barrier | 0.0025 | 0.0110 | 4.4 times | same |
| 8 creases: d of the stable / unstable shapes | 0, +-0.036 / +-0.025 | 0 / +-0.0311 | / +24 % | same; see below for the copies one side on |

With these loading points the shell's stable saddles sit at d = 0, as the paper's middle stable shapes do: for the
kinked ring the four marked side midpoints are level (the saddle's peaks are at side midpoints), for the creased ring
the four marked creases are level (its peaks are at creases). For 8 kinks the held path runs from the stable saddle
over the transition state (d = +-0.0918) to d = +-0.1295, where d turns round; refined on the free ring, the state
there is the stable saddle relabelled by one side (distance 2e-8): the neighbouring copy, as in the paper (d =
+-0.14). For 8 creases the held path runs over the transition state (d = +-0.0311) to d = +-0.0408, where it turns
round at a state that is not an equilibrium (E = 20.7950, F = -+1.33), and then over a second transition state to
the copy two sides on, again at d = 0; the copy one side on, at d = +-0.036 in the paper, is not on this held path.

## Part 2: the landscape the paper does not compute

### 2.1 Branches with their stability: why creases jump

Eight creases (figures `creases_N8.png`, `snapshots.png`). The open family (index 0) ends at a fold at 116.31 deg
(w = l/100). Past the fold the same branch returns towards smaller angles with one negative Hessian eigenvalue at
every one of its 224 points: it is the family of **transition states** between the open loop and the star. It runs
down to 23.11 deg (w = l/100), where it meets the folded family at the angle where the folded star loses stability
(two eigenvalues cross zero there). In between the ring has two stable shapes, separated by the transition state.
Each row is one crease angle; the three states are refined at that angle (`studies/crease_table.py`; w = l/100):

| phi (deg) | E open | E folded | E transition state | barrier open -> folded | barrier folded -> open |
|---|---|---|---|---|---|
| 30 | 2.668 | 65.906 | 66.211 | 63.542 | 0.305 |
| 50 | 7.674 | 41.577 | 45.912 | 38.239 | 4.335 |
| 60 | 11.250 | 31.624 | 39.501 | 28.251 | 7.877 |
| 70 | 15.605 | 23.108 | 35.441 | 19.836 | 12.333 |
| 80 | 20.790 | 15.993 | 33.680 | 12.890 | 17.687 |
| 90 | 26.859 | 10.240 | 34.224 | 7.364 | 23.984 |
| 100 | 33.872 | 5.806 | 37.140 | 3.268 | 31.334 |
| 110 | 41.888 | 2.647 | 42.579 | 0.692 | 39.932 |

The barrier out of the open loop falls to zero at the fold: there the loop snaps when the angle is raised (the
paper's jump). The barrier out of the star falls to zero where the folded family ends: there the star snaps back
when the angle is lowered. The paper's sweeps only raise the angle, but its Fig. S4 shows this lower end: the folded
black branch begins there (29.0-30.7 deg, read).

The end at 116.31 deg is a true fold of this shell model and not a pitchfork made imperfect by the mesh: the mesh
has all the symmetries of the ring, the mode that becomes unstable keeps the symmetry of the state, and the fold is
there with four rows across the width (115.58 deg) and at w = l/200 (113.71 deg). Our own implementation of the
paper's rod also ends in a fold (113.9 deg); its two pitchforks shortly before cause no jump. Whether the shell
fold becomes the paper's pitchfork as the strip narrows remains open ([fold_check/](fold_check/README.md)).

One refinement, at half the width (w = l/200, two rows; `studies/width_check.py`, `bisect_index.py`):

| Quantity | w = l/100 | w = l/200 | change | paper (rod, Fig. S4 read) |
|---|---|---|---|---|
| end of the open family (fold), deg | 116.31 | 113.71 | -2.60 | 109.9-111.5 |
| end of the folded family (pitchfork), deg | 23.11 | 27.75 | +4.64 | 29.0-30.7 |
| E open at 80 deg | 20.790 | 20.245 | -2.6 % | 20.13 |
| E folded at 80 deg | 15.993 | 15.784 | -1.3 % | 15.6 |
| E transition state at 80 deg | 33.680 | 31.695 | -5.9 % | 30.55 (dashed line) |
| barrier open -> folded at 80 deg | 12.890 | 11.450 | -11.2 % | |
| barrier folded -> open at 80 deg | 17.687 | 15.911 | -10.0 % | |

Every quantity moves towards the paper's rod values as the strip narrows (the rod is the limit w/l -> 0). The
barriers change most, by about a tenth for half the width: the barriers of the table above are not converged in the
width, and their values carry an uncertainty of that order.

The paper's dashed curve in Fig. S4 runs over the whole range: below 30 deg it continues the folded branch (the
shell's folded family has index 2 there), above 110 deg it continues the open branch past the paper's subcritical
pitchfork (the shell's open family ends in a fold; its eight-fold shape goes on as an unstable shape with two
unstable directions, not joined to that family). Only its middle part, between the
two black branches (about 30-110 deg), can be the transition-state family; there the shell's transition states lie
+8 to +10 % above it at 60-90 deg at w = l/100 (33.68 against 30.55 at 80 deg; 31.69 at w = l/200). The paper gives
no index for its dashed curve; the calculation here gives 1.

Six creases: the stable family followed from the flat annulus has index 0 and no fold up to 165 deg; other families
were not searched for.

Eight kinks (figure `kinks_N8.png`): on the families followed (from the band and from the octagon), no interval of
two stable shapes. The dome (0-44 deg, index 0 at every step) and the saddle with its peaks at side midpoints
(45.1-132.2 deg, index 0 at all 599 points, no fold) form one stable family. The other family that leaves the
octagon, the saddle with its peaks at kinks, has index 1 at every point (both copies followed, 45.1-135 deg). It is
the transition state between a stable saddle and its copy rotated by one side: at 80 deg the held path joins the two
over it (Part 2.3). The energy difference between the two orientations (strip energy, ghost
modulus 1e-6):

| psi (deg) | 46 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 |
|---|---|---|---|---|---|---|---|---|---|---|
| E, peaks at side midpoints (stable) | 0.7021 | 3.4914 | 9.4036 | 13.7568 | 16.5167 | 17.6555 | 17.1306 | 14.8575 | 10.6655 | 4.2180 |
| E(peaks at kinks) - E(peaks at sides) | 1e-5 | 6.3e-4 | 0.0063 | 0.0174 | 0.0307 | 0.0434 | 0.0517 | 0.0531 | 0.0412 | 0.0116 |

This barrier is not established at this mesh: it depends on the modulus of the ghost rows, which at the mitred
corners of the stable saddle are strained (`studies/ghost_check.py`, at 80 deg). The transition state does not
change; the stable saddle does:

| ghost modulus / strip modulus | E stable saddle | E transition state | barrier (strip energy) | barrier (whole energy, with the ghost rows) |
|---|---|---|---|---|
| 1e-6 (the example) | 16.5168 | 16.5476 | 0.0309 | 0.0242 |
| 1e-5 | 16.5289 | 16.5476 | 0.0188 | 0.0181 |
| 1e-4 | 16.5301 | 16.5476 | 0.0175 | 0.0175 |

### 2.2 Where two stable shapes coexist in the (psi, phi) plane

The cuts give the boundary of the region as the points where a stable family ends (a fold, or a pitchfork after
which no stable shape is nearby); all at w = l/100:

| Cut | the open (one-turn) shape ends, raising the angle | the folded (three-turn) shape ends, lowering the angle | two stable shapes |
|---|---|---|---|
| psi = 0 (creased band) | the open tube is stable from phi = 45 deg (zero energy) at least to 121.9 deg | the three-turn family is stable at phi = 120 deg | at least at phi = 120 deg |
| psi = 60 deg | fold at phi = 98.72 deg | pitchfork at phi = 36.03 deg (all new branches have index 1 or 2) | 36.0 < phi < 98.7 deg |
| psi = 120 deg | none: the two families join at a pitchfork at phi = 60.90 deg with a stable branch | | none |
| phi = 60 deg | not computed | the three-turn family is stable down to psi = 121.75 deg, where it joins a stable branch | not known |
| phi = 120 deg | between psi = 52 and 53 deg (relaxation steps) | none: the three-turn family has index 0 at all 58 points from 118.5 deg down to psi = 0 | 0 <= psi < 52-53 deg |

On psi = 60 deg the family of transition states (index 1) runs from the folded family's end (36.03 deg) to the open
family's fold (98.72 deg). The paper's map is the energy of the shape reached on its path: one value at each point,
with a cliff where the open shape ends on the way up. It cannot show the second stable shape, the transition states,
the barriers, or the lower boundary of the region (where the folded shape ends on the way down), and the place of
its cliff depends on the direction of the path.

### 2.3 The transition state between neighbouring saddles

**Eight kinks at 80 deg** (`studies/rolling.py`, `studies/switch.py`): A, the stable saddle (E = 16.5167544, index
0, peaks at side midpoints); B, the same shape relabelled one side further on (E equal to 2.5e-14, index 0); the
transition state, the saddle with its peaks at a kink (E = 16.5476296, index 1). The held path of Fig. 6 joins them:
from A (d = 0) over the transition state (d = 0.0918, F = 0, E on the path 16.54762) to the state where d turns round
(d = 0.1295, E on the path 16.51675), which refined on the free ring is B; the other way round it reaches the copy one
side back. The held ring has index 0 at every point of the path. So the kink-peaked saddle connects the two
neighbouring copies along a path of minima at fixed held displacement. The barrier between them is 0.031 in the
strip's energy at ghost modulus 1e-6 and depends on that modulus (Part 2.1).

**Eight creases at 80 deg**: the held path loaded at creases starts at the stable saddle (d = 0, E = 20.789744,
index 0) and passes the transition state (d = +-0.0311, F = 0; refined on the free ring E = 20.800763, index 1, the
saddle with its peaks between creases); every one of its 10 zeros of F refines to one of these two states or to the
copy two sides on. On every passage over a transition state the highest energy of the path is that of the free
transition state (to 1e-5): the unstable shape on the paper's path is the transition state, and the highest energy
on the path is the barrier, 0.0110 (strip energy; 0.0111 with the crease penalty and the ghost rows; w = l/100).

### 2.4 In plain words

**Why kinks fold smoothly and creases jump.** A ring rests at the bottom of a valley of its energy, and as a fold
angle changes the valley moves. With kinks the calculation finds one valley at every angle on the families it
follows: the dome, the flat octagon, then a saddle that deepens towards the three-layer star, one family of stable
shapes from 0 to 132 deg with no end on the way. The other family, the saddle turned by half a side, is a low pass
between copies of the same valley, not a second valley. So the ring always has a resting shape next to its present
one and follows it. With eight creases there are two families of stable shapes, the open loop and the folded star,
and they coexist over an interval of angles (23-116 deg for this strip of width l/100; 28 deg to 114 at
l/200), separated by a ridge whose lowest pass is the family of transition states. The open loop's family ends at
the upper end of the interval, where it meets that pass and both disappear (a fold); the ring then has no resting
shape nearby and falls into the star, far away in shape and about 46 units of E lower: the jump. Lowering the angle,
the star holds until its own family ends at the lower end. With six creases the open family has no end up to 165
deg, and nothing jumps. What makes a jump is the end of the present shape's family inside the range of angles, and
whether a second valley is waiting there.

**What the path in the (psi, phi) plane does.** The region where the open and the folded shapes coexist lies at
small and moderate kink angles and large crease angles: on the cut psi = 60 deg it spans phi = 36-99 deg, on
phi = 120 deg it spans psi = 0-52 deg, and on psi = 120 deg it is absent (w = l/100). A path that leaves the region
through the edge where the open shape ends jumps: raising phi at psi = 60 deg (at 98.7 deg), or raising psi at phi =
120 deg from the open tube (at 52-53 deg). A path that goes round the region does not: with kinks of 120 deg set
first, raising phi takes the ring continuously into the star. Which shape the ring has inside the region is decided
by the way it came in, which the paper's map, one energy per point, does not record.

## Part 3: methods on one transition state

The transition state of Part 2.3 for eight kinks at psi = 80 deg (the saddle with its peaks at a kink, index 1)
between the stable saddle A and its copy B one side on, both taken from the held path (`studies/methods_run.py
kinks 8 80 --held _A`, `methods.py`).

**Set-up.** The methods run in preconditioned coordinates y, x = x_A + S y with S^T (H(x_A) + mu I) S = I, mu =
0.05 (about the softest eigenvalue at A), applied by banded triangular solves of the Cholesky factor of H(x_A) + mu I
after a reverse Cuthill-McKee ordering (band 89 for 2682 unknowns). The first path of the path methods is made of
states of the held path from A over the transition state to B, taken as they are (a straight line between two
neighbouring states would stretch the strip, since the whole ring turns in the unknowns' frame along the roll); its
highest image is 16.54756 against the transition state's 16.54767. The straight line between A and B, which stretches
the strip, is kept as its own row.

**Budget** (the same for every method): about 20,000 gradient evaluations (string: 12 images x 12 steps x 40 L-BFGS
steps; elastic band: 10 images x 2,000 steps; binary image search: 14 rounds x 3 minimisations of at most 230 steps
of two images; climb: at most 8,000 steps), then Newton steps in the raw unknowns.

**Success criterion** (the same for every method): the Newton-refined end point (|dE/dx_i| <= 1e-6, the round-off
floor of the gradient) has exactly one negative Hessian eigenvalue and the energy of the reference transition state
within 1e-6 of it (relative). "Path converged" (path methods): the highest image's energy changed by less than 1e-3
of the barrier over the last two steps (string), or the band met its force tolerance. Counts: gradient evaluations
(an evaluation of the energy with or without its gradient counts one) and Hessian-vector products (an assembled
sparse Hessian counts as many products as its colouring needs; the preconditioner is one assembled Hessian).

Seeds: for the path methods, seed 0 is the held path and seeds 1 and 2 add random noise to its inner images; for the
climbs, seed 0 kicks A along its softest mode, seed 1 against it, seed 2 along a random direction. The second-order
climb has its own limit (1,500 steps or 15 minutes), since each of its steps assembles and factorises the Hessian.
Every row ends with Newton steps from its end point (`run.py` prints the same rows from the stored results):

| Method | Seed | Transition state found | Path converged | Gradient evaluations | Hessian-vector products | Wall (s) | End point after Newton steps; cause of the failure |
|---|---|---|---|---|---|---|---|
| string from the straight line between A and B (set-up row) | 0 | no | no | 20,659 | 2,464 | 89 | index 51 (Newton diverged); a straight line between two turned copies stretches the strip: the highest image is at E = 7.5e5 after the first step |
| string from the held path | 0 | no | no | 21,271 | 2,464 | 86 | a minimum (index 0, E = 16.5256), neither A nor B; the highest image is at E = 366 after the first step and at 97 after the twelfth |
| string, noise 0.1 x the image spacing (set-up rows) | 1, 2 | no | no | 19,327; 12,607 | 2,464 | 84; 60 | index 37, 58; the noise, about 130 in each preconditioned coordinate, puts the images at E ~ 4e11 |
| string, noise of energy 0.1 x the barrier in the metric of the preconditioner | 1, 2 | no | no | 21,247; 21,223 | 2,464 | 85; 93 | index 30; a minimum (index 0, E = 16.8040) that is neither A nor B. The noisy images start at E = 334 and 93 instead of about 16.55; the highest image is at E = 366 after the first step and at 103 and 100 after the twelfth |
| elastic band with climbing image, from the held path | 0, 1, 2 | no | no | - | - | 3-4 each | stopped by an error in the first steps: the springs between images 1,264-1,553 apart in the preconditioned coordinates blow the images up, and the Newton steps on the blown-up end point meet a singular factor |
| binary image search from A and B | 0 | no | - | 55,152 | 2,464 | 110 | index 70 (E = 5e13); its inner minimisations exceed the budget |
| climb from A along the softest mode (preconditioned coordinates) | 0, 1 | no | - | 23 each | 1,001 each | 17; 10 | back at A after 12 steps (the cause was not established) |
| the same, random direction | 2 | no | - | 2,967 | 4,928 | 37 | index 30 (E = 3e14) |
| climb from A along the softest mode, exact Hessian at every step (raw unknowns) | 0, 1 | no | - | 1,531 each | 117,887 each | 586; 582 | index 36, 50; after 1,500 steps the lowest eigenvalue is still positive (2,304 and 2,775: the strip is stretched) |
| held path from A (the paper's protocol, Part 2.3), Newton steps at F = 0 | - | yes | yes | not counted | not counted | 885 | the transition state, E = 16.547630, index 1 |
| continuation of the kink-peaked family from the octagon's pitchfork (45.09 deg) to 80 deg, Newton steps | - | yes | - | not counted | not counted | 584 + 19 | the transition state |

Not run: a climb from the highest image of a string or band (no path came near the transition state), and a third
seed of the second-order climb (each seed costs about 10 minutes).

No survey method found this transition state within the budget. A and B are the same shape turned along the ring by
one side, so every material point travels about a side length and the stiff in-plane directions of each piece of
strip turn with it. The preconditioner, built from the Hessian at A, does not fit the shapes further along: noise of
energy 0.0024 in its metric raises the energy of the images by 77-317 (string, seeds 1 and 2), and the midpoint of a
straight segment, in x or in y, between neighbouring states of the held path (d about 0.002 apart) has E up to 22.47
against the transition state's 16.55 (`methods_run.py`). Every path method above places or pulls images along
straight segments in these coordinates (redistribution of the string, springs of the band, the pair of images of the
binary search), and each stretched the strip; the climbs from A came back to A or ended in stretched shapes. The two
calculations that found the transition state follow it by continuation in one control (the held displacement d, or
the kink angle from the octagon) with Newton steps, which keep the strip unstretched at every point.
