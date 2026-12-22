# Creased ring, eight creases: fold or pitchfork?

A later check of the parent example, cited in the review (Supplementary Note on the creased ring).

Huang et al. (*Matter* 7, 3007 (2024), doi:10.1016/j.matt.2024.04.031) attribute the jump of the creased ring near a
crease angle of 110° to a subcritical pitchfork of their rod model. In the parent example, a shell model of a strip of
finite width, the open loop is instead lost at a fold, at 116.31° for a width of 1/100 of the loop length. A mesh that
is not quite symmetric can turn a pitchfork into something that looks like a fold. This check asks which of the two it
is.

**Result.** The end of the open family is a true fold of our shell model. The mesh has all the symmetries of the ring,
so it is not a pitchfork made imperfect by the mesh. Our own implementation of the paper's rod also ends in a fold,
near 113.9°; the two pitchforks it has shortly before, near 102° and 108°, pass the ring between shapes of almost equal
energy without a jump. Our rod is not the authors' code, and whether the shell fold becomes the paper's pitchfork as
the strip narrows remains open.

## Numbers

The stored states satisfy the equilibrium equations to 9.6e-7 on every nodal unknown; the stable states have no
negative Hessian eigenvalue and the states past the fold have one.

| | shell, w = l/100 | w = l/100, 4 rows across | shell, w = l/200 | our rod (w → 0) |
|---|---|---|---|---|
| end of the open family, deg | 116.31 | 115.58 | 113.71 | 113.89 (extrapolated from 114.03, 113.93, 113.90 at m = 16, 32, 64) |
| type; unstable mode at the end | fold; keeps the symmetry of the state | fold; same | fold; same | fold; same |
| lowest symmetry-breaking eigenvalues A2, B1, B2 at the fold (next invariant one) | 4.9, 45, 78 (23) | 1.09, 17, 28 (8.6) | 1.60, 23, 37 (11) | all positive |
| barrier proportional to (fold angle − angle)^p: p; zero of barrier^(2/3) | 1.502; 116.313 | not computed | 1.502; 113.713 | not computed |
| is the eight-fold shape stable against the two-lobed deformation? | at no sampled angle (14 to 120°) | not computed | at no sampled angle (20 to 113.7°) | yes, from 102.5 to 108.4° |
| E(eight-fold) − E(two-lobed) at 101° and 110° | 0.030, 0.030 | not computed | 0.012, 0.017 | below 0.001 |

Energies are in the paper's unit, energy × l / GJ; l is the loop length and GJ the twisting stiffness.

**Symmetry of the mesh.** The mesh, with its ghost rows and crease hinges, maps onto itself under all eight rotations
and eight reflections of the ring. With a rigid motion of matching orientation the energy of an arbitrary shape is
unchanged to 8e-15 (relative) and the gradient follows to 3e-13; the wrong orientation changes the energy by at least
0.4 %. The open loop is eight-fold symmetric up to about 11°. Beyond that it keeps a two-fold symmetry, a half turn
and two mirrors through the crease lines at 45° and 135°, up to the fold and down the whole returning branch to 23°.

**The mode that becomes unstable** (w = l/100) has the same symmetry as the state and equals the tangent of the branch
(overlap 1.000000). It has a small but non-zero projection on the change of the gradient with the crease angle
(3e-7 of its norm; at most 3e-14 for the other symmetry classes). Its eigenvalue goes as (fold angle − angle)^0.44
(a fold gives 1/2, a pitchfork 1), and the barrier out of the open loop as the 1.50 power (a fold gives 3/2, a
pitchfork 2). The nearest symmetry-breaking eigenvalue rises towards the fold (0.76 at 100°, 4.9 at the fold, 13 at
100° on the way back). None crosses zero.

**The paper's rod.** We wrote an inextensible Kirchhoff rod with the paper's stiffnesses a, b, c, rigid creases and
exact eight-fold symmetry (`rod.py`). Against the paper's Fig. S4 (computed, then read from the figure): open loop at
80°, 19.85 and 20.13; folded star at 80°, 15.66 and 15.6 (m = 16 points per arc; the Newton solve of the folded star at
m = 32 did not converge); unstable branch at 60, 70, 80, 90°, 36.5, 32.4, 30.7, 31.3 and 36.7, 32.4, 30.55, 31.4; at
160°, 94.1 and about 95. The energy of the rod is nearly flat against the two-lobed deformation:

- at 102.5° the two-lobed shape flattens into the eight-fold shape (a pitchfork);
- the eight-fold shape is stable to 108.4° and then hands over to a stable two-lobed shape (a supercritical pitchfork,
  no jump);
- that shape is lost in a fold at 113.9°. At m = 16 the barrier left is about 0.25 at 110° and 0.08 at 112°.

(The angles 102.5° and 108.4° are at m = 64.) Making the in-plane stiffness a 1.5 times larger moves the fold by less
than 0.01° (m = 32).

**Why shell and rod differ.** In the shell the eight-fold shape is unstable against the two-lobed deformation at every
angle sampled, so both pitchforks are absent: one two-lobed family runs from about 11° to the fold. Its energy gain
over the eight-fold shape shrinks as the strip narrows. The fold itself moves from 116.3° (l/100) to 115.6° (four
rows) and 113.7° (l/200), towards the rod's value. The penalty creases are not the cause: the hinge angles stay within
0.03° of the crease angle.

## Not shown

- Our rod is not the authors' code. Their continuation smooths the creases, and their discrete rod stiffens them with a
  penalty.
- Their jump near 110 to 112° and our rod's fold at 113.9° differ. An early jump over a barrier of about 0.5 % of the
  energy during their dynamic relaxation is possible but was not tested.
- The narrow-strip limit of the shell is not established: at w = l/400 the start state did not relax (two attempts; the
  log of one is `results/step4_w400.log`), and l/200 is already 0.2° below the rod.
- No contact; other numbers of creases and disconnected families were not examined.

## How to run

From this folder, with the package installed or `PYTHONPATH` set to the repository's `src/`. Every script writes into
`results/` and overwrites the stored file of the same name.

These scripts need no other data (they build the mesh or read the small files in `results/`):

| Command | What it does | Time |
|---|---|---|
| `python step1_mesh.py` | is the mesh, and the energy, symmetric? | 20 s |
| `python rod_branch.py 16` (also `32`) | continuation of the rod's two-lobed branch from 80° | 10 to 30 s |
| `python rod_pitchfork.py 16` (also `32`, `64`); `python rod_pitchfork_a413.py 32` | where the eight-fold rod changes stability | 10 to 70 s |
| `python rod_above.py 16` (also `32`, `64`); `python rod_above_a413.py 32` | the rod's two-lobed branch above 110°, to its fold | 15 to 100 s |
| `python rod_dashed.py` | the rod's unstable branches against Fig. S4 | 15 s |
| `python nw4_check.py` | symmetry and index of points on the four-row branch | 10 s |
| `python summary.py` | collects the numbers into `results/summary.json` | 1 s |

These scripts read full ring states that are not part of the repository ([LARGE_FILES.md](LARGE_FILES.md) says how to
make them):

| Command | What it does | Time |
|---|---|---|
| `python step0_control.py` | reload the states, residuals, index, fold angle | 2.5 min |
| `python step2_symmetry.py` | symmetry group of every state | 20 s |
| `python step3_fold.py 100`; `python step3_fold.py 200` | unstable mode, other symmetry classes, fold scaling | 1 and 4 min |
| `python rod_check.py` | the rod at 80°, started from shell states | 10 s |
| `python shell_sym.py 100`; `python shell_sym.py 200` | the shell's eight-fold shape and its eigenvalues | 2.5 to 3.5 min |
| `python step4_nw4.py` | four rows of elements across the width | 2 to 9 min |
| `python step4_w400.py` | w = l/400; stops with an error, as in `results/step4_w400.log` | not timed |
| `python crease_dev.py` | how far the hinge angles are from the crease angle | 5 s |

`modes.py` (symmetry classes of the Hessian) and `common.py` are shared by the scripts. In
`results/rod_branch_m16_b0.6866.json` the "fold" at 100.98° is the continuation retracing through the pitchfork, not a
fold. The labels of the two eigenvalue classes B1 and B2 in the rod's two-lobed results can swap between runs, because
the sign of the mode that starts the branch is arbitrary and the two signs give copies turned by 90°. In the
shell_sym results the two lowest eigenvalues of the eight-fold shape are equal (a pair), so which of the two labels A1
and A2 comes out lower can also change.
Times are those of single-thread runs on a shared machine.
