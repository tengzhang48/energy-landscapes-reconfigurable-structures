# Report: the co-rotational bonded-particle rod of LAMMPS bpm/rotational in JAX

Every number below is taken from runs of the scripts in this directory unless
labelled READ (code/paper, with file:line) or ESTIMATE. The scripts write to
runs/ (ignored by git); copies of their results are in results/
(lammps_comparison, energy_checks, cantilever, port_equilibrium, hessian).
Reproduce with `PYTHONPATH=src` and a Python with JAX (CPU). LAMMPS is a
development build of 30 Sep 2026 with the package BPM; give its path as the
first argument of a script or in the environment variable `LMP`.

Contents:

- `src/reconfig/models/bpm_rod.py` -- `BPMBonds` (bond references stored
  exactly as LAMMPS `store_bond`/`store_data` does: reference vector
  r0*x-hat in the *global* frame at creation, pointing from the lower to
  the higher atom tag, cpp:156/221), the force-law port
  `bpm_forces(x, q)` of `average_frame_forces` (elastic only, `smooth no`,
  `normalize no`, EPSILON = 1e-10 branches), the energy model
  `bpm_energy(x, phi)` + `energy_grad` + `reanchor` (q = exp(phi) (x) q_ref,
  a spatial, i.e. global-frame left rotation; torques are -dE/dphi),
  the EB stiffness mapping, and LAMMPS data/input writers.
- `tests/test_bpm_rod.py` -- 13 CPU tests, all passing (see E below).
- `verification/bpm_rod/check_A_lammps.py`, `check_B_energy.py`,
  `check_C_cantilever.py`, `check_C_port.py`, `check_E_hessian.py` -- the
  acceptance runs below (C and E redone or added in review by Claude).

## A. The port equals LAMMPS -- MEASURED (except where noted; rerun by Claude in review: identical)

Procedure (`check_A_lammps.py`): write the reference state as an
`atom_style bpm/sphere` data file, `run 0` (this stores the bond
references at run setup), then move/rotate particles with
`set atom ... x/y/z` and `set atom ... quat axis angle-degrees`
(quaternions reconstructed on both sides by the same arithmetic as
set.cpp:2054) and `run 0` again, dumping fx fy fz tqx tqy tqz at
17 digits.  Damping coefficients are 0 (with `damping derivative` the
stored prior angles start at zero, so a deformed first step would
otherwise add damping forces); thresholds 1e30, `break no`, `smooth no`.
Cases: (a) one bond; (b) a 20-particle chain.  Deformations: reference;
1e-3-scale random positions + rotations; random rotations up to 30, 90,
170 (and 300, which crosses the `quat_average` sign flip, dot < 0) with
position noise 0.1*l0; 10% stretch; fully random (positions 0.3*l0,
rotations up to 170 deg).  Requirement: max |delta| <= 1e-10 * max
magnitude per case.  From `runs/A/results.json`:

| case | kind | max abs delta | max magnitude | ratio | verdict |
|---|---|---|---|---|---|
| a_onebond | small1e-3 | 1.49e-15 | 1.72e-02 | 8.7e-14 | OK |
| a_onebond_rot30 | rot30 | 6.7e-16 | 3.18 | 2.1e-16 | OK |
| a_onebond_rot90 | rot90 | 9.2e-15 | 8.69 | 1.1e-15 | OK |
| a_onebond_rot170 | rot170 | 1.8e-15 | 7.74 | 2.3e-16 | OK |
| a_onebond_rot300 | rot300 (flip) | 8.9e-15 | 23.3 | 3.8e-16 | OK |
| a_onebond_stretch10 | stretch10 | 0.0 | 0.7 | 0 | OK |
| a_onebond_random | random | 8.9e-15 | 17.6 | 5.0e-16 | OK |
| b_chain_reference | reference | 0.0 | 0.0 | 0 | OK (zero forces both sides) |
| b_chain_small1e-3 | small1e-3 | 2.33e-11 | 7.27e-02 | **3.2e-10** | over by 3.2x |
| b_chain_rot30 | rot30 | 1.5e-14 | 4.75 | 3.2e-15 | OK |
| b_chain_rot90 | rot90 | 1.2e-14 | 10.5 | 1.1e-15 | OK |
| b_chain_rot170 | rot170 | 2.1e-14 | 34.9 | 6.1e-16 | OK |
| b_chain_stretch10 | stretch10 | 0.0 | 0.5 | 0 | OK |
| b_chain_random | random | 1.9e-14 | 45.1 | 4.1e-16 | OK |

13/14 within 1e-10 relative; the exception is the smallest-deformation
chain case at 3.2e-10 *relative* (2.3e-11 absolute).  Cause (MEASURED
bisect):
the law computes psi = 2 acos(w) with w = 1 - psi^2/8, so a 1-ulp
difference in a quaternion product is amplified by ~1/psi ~ 1e3 at
1e-3-rad twists.  A strict NumPy transcription of the C++ (a
scratch script, not kept) reproduces LAMMPS to ~1e-18 on the same
case, so the residual is XLA-vs-NumPy last-ulp rounding, not a logic
difference.  EPSILON branches themselves never fired differently in any
case (no configuration approached the 1e-10 thresholds; MEASURED).

## B. The energy model -- MEASURED (`check_B_energy.py`, runs/B/results.json)

- Reference state (straight chain, identity quaternions): E = 2.33e-31,
  forces exactly 0, torques 3.4e-16 (round-off).
- Finite-difference check of -grad E (central differences, h = 1e-6, a
  random state with |F|,|T| scale 12.3): relative error 6.1e-11 (forces),
  8.9e-11 (torques) -- consistent with O(h^2) truncation.
- Rigid motion (rotation 47 deg + translation): E = 2.5604214981850166
  vs E(Rx+t) = 2.5604214981850077, |diff| = 8.9e-15 (3.5e-15 relative).
- Port (1) vs energy gradient (2): along a random deformation direction
  scaled by lambda, max force/torque difference = 1.17e-3, 1.05e-2,
  1.16e-1, 1.03, 1.07e1, 9.0e1, 1.04e3 at lambda = 1e-3 ... 1
  (diff/lambda^2 = 1.17e3 constant); fitted growth order 1.98.  The two
  force laws therefore agree to first order and differ at second order,
  quantifying that the paper's energy (its Eq. 10) is approximate --
  READ (paper Sec. "Bonded-particle model for elastic rods", Eq. 10 text).

Implementation note (READ, module docstring): the energy evaluates the
same kinematics but replaces the port's clipped-acos angles with
atan2-based forms (equal to round-off away from the degenerate points)
because d acos(w)/dw diverges at the reference; even a zero cotangent
through it poisons jax.grad of the shared graph (0 x inf = NaN), which
is why the energy path also omits the port-only acos quantities.

## C. Cantilever benchmarks -- MEASURED (redone in review by Claude; `check_C_cantilever.py`, runs/C/results.json, cantilever.png)

*Review note.* GLM's first version of this section compared the rod with a
wrong elastica: its shape integration used `cos(th[:-1] + th[1:]) * 0.5`
(the cosine of the sum of neighbouring angles, halved) instead of the mean
of the two cosines. That passes the small-load limit (sin(2a)/2 ~ a) but
gives y/L = 0.2800 at mu = 1 instead of 0.3017, and GLM concluded that the
BPM force law is 7.8% off the elastica. Its log labelled a check "by the
classical table at mu = 1 (tip y/L = 0.280025)" as MEASURED; no table was
consulted. With the same theta and the correct trapezoid the tip is
30.17208 (mu = 1) and 9.89907 (mu = 0.3). The script was rewritten: the
elastica now integrates x, y and the bending energy inside the ODE and is
checked against scipy's `solve_bvp`; the load is an argument of the
energy (`args`), so one compiled function serves all loads of an N.

Setup (READ authors' `bend-static-point-load.in`): E = 1, nu = 0.5,
diameter d = 1, L = 100; per-bond kr = EA/l0, ks = 12EI/l0^3, kt = GJ/l0,
kb = EI/l0; particle 0 clamped (x and phi fixed); minimisation of
E_rod(x, phi) - P y_tip with `reconfig.jax.minimize`, finished by Newton
steps on the exact sparse Hessian (final |grad| 1e-16 to 1e-12). Large
loads are reached by continuation in steps of 0.25 in mu = P L^2/(EI).

Elastica (mu: y/L, 1 - x/L, tip angle): 0.3: 0.098991, 0.005899, 0.14878;
1: 0.301721, 0.056433, 0.46135; 2: 0.493457, 0.160642, 0.78175;
5: 0.713792, 0.387628, 1.21537; 10: 0.810609, 0.554996, 1.43029.

**Small deflection** (mu = 0.3, the load whose linear tip deflection is 0.1 L):

| N | tip y | rel. error vs elastica | vs linear EB | energy error vs elastica | vs linear EB energy |
|---|---|---|---|---|---|
| 4 | 9.90092248 | 1.9e-4 | 9.9e-3 | 2.8e-4 | 1.48e-2 |
| 8 | 9.89953315 | 4.6e-5 | 1.0e-2 | 6.9e-5 | 1.50e-2 |
| 16 | 9.89919245 | 1.2e-5 | 1.0e-2 | 1.8e-5 | 1.51e-2 |
| 32 | 9.89910770 | 3.3e-6 | 1.0e-2 | 4.9e-6 | 1.51e-2 |
| 64 | 9.89908654 | 1.2e-6 | 1.0e-2 | 1.7e-6 | 1.51e-2 |
| 128 | 9.89908125 | 6.2e-7 | 1.0e-2 | 9.3e-7 | 1.51e-2 |

The paper (READ, S3.1) reports for this test an energy error of "approximately
1.5% at N = 4 [that] does not decrease further due to the inherent
discretization error", measured against the linear energy P^2 L^3/(6EI).
The same 1.5% appears here against the linear energy, but against the exact
elastica energy the error is 2.8e-4 at N = 4 and falls about 4x per doubling.
The 1.5% is the gap between linear theory and the elastica at 10%
deflection, not a discretisation error of the BPM.

**Large deflection** (tip y relative error against the elastica):

| N | mu = 1 | mu = 2 | mu = 5 | mu = 10 |
|---|---|---|---|---|
| 4 | 1.6e-3 | 4.0e-3 | 7.5e-3 | 1.0e-2 |
| 8 | 4.1e-4 | 9.8e-4 | 1.8e-3 | 2.3e-3 |
| 16 | 1.0e-4 | 2.5e-4 | 4.7e-4 | 6.2e-4 |
| 32 | 2.9e-5 | 7.1e-5 | 1.4e-4 | 2.0e-4 |
| 64 | 1.0e-5 | 2.6e-5 | 5.8e-5 | 9.6e-5 |
| 128 | 5.6e-6 | 1.5e-5 | 3.8e-5 | 7.0e-5 |

The error falls about 4x per doubling at small N (second order) and levels
off at large N, at a value that grows with the load (5.6e-6 at mu = 1,
7.0e-5 at mu = 10). It is probably the rod's axial and shear compliance, which the inextensible elastica neglects: the axial strain P/(EA) is 6e-6 at mu = 1 and 6e-5 at mu = 10, the size of the two floors (ESTIMATE; a test with stiffer axial and shear springs did not finish). The horizontal tip position, the whole curve
(at equal reference arc length) and the energy behave the same way
(runs/C/results.json). Fitted orders over N >= 8, floor included: 1.57,
1.53, 1.42, 1.28 for mu = 1, 2, 5, 10.

**The ported force law and LAMMPS at an equilibrium** (mu = 1, N = 16):
`check_C_port.py` (runs/C/port.json). The energy model's equilibrium is not
exactly the port's: there the port's residual is 2.3e-4 of the load. Damped
dynamics with the ported force law (`relax_port`) brings it to 9.6e-7; the
two equilibria are 1.45e-7 apart (tip y 30.1752129658 vs 30.1752130384, in a
rod of length 100). LAMMPS `run 0` at the port's equilibrium gives a residual
of 9.6e-7 of the load (torques 1.5e-10 of P L), and its forces and torques
there agree with the port's to 1.4e-10 of the largest component. So LAMMPS,
the port and the energy model share the equilibrium to within the
relaxation tolerance. (The first run inside check_C_cantilever.py, with a
tighter tolerance, gave 1.48e-7 and a LAMMPS residual of 2.9e-7.)

## D. Twisting -- NOT done (stretch goal)

## E. Hessian -- MEASURED (`check_E_hessian.py`, runs/E/results.json; the equality also in tests/test_bpm_rod.py)

A clamped-free column (N = 16, same rod) under a compressive dead load P
at the free end.
- Buckling load from the lowest eigenvalue of the straight state (linear
  interpolation between mu = 2.4 and 2.6): mu_c = 2.4691, against Euler's
  pi^2/4 = 2.4674 (relative 7.0e-4).
- At mu = 3: the straight state has index 2 (eigenvalues -7.880e-9 twice:
  the two bending planes of the circular section); the buckled state
  (tip at (65.45, 66.30)) has index 0, with one zero eigenvalue
  (+1.3e-17, rotation of the buckling plane about the column axis).
  Index from `SparseHessian.count_below` and from the dense eigenvalues
  agree; SparseHessian against `jax.hessian`: 5.5e-17 (straight) and
  1.7e-16 (buckled), relative to max |H|.

## Tests and lint

- `JAX_PLATFORMS=cpu PYTHONPATH=src python -m pytest -q tests`: 49 passed
  (whole suite, ~56 s), including the new test of `args` in test_jax.py.
- `pyflakes` clean on src, tests and verification/bpm_rod.
- In review, `args` was added to `minimize` and `newton_refine` (performance;
  the functions had been compiled again at every step).

## Open

- D (twisting; onset of writhing) not done.
- The large-N floor of the cantilever error (see C).
- The 14th LAMMPS case of A (3.2e-10 relative at 1e-3 rad twists) is
  last-bit rounding through acos; not chased.
