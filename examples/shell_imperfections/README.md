# A dimple in a pressurized hemispherical shell: knockdown and barrier

How much does one dimple weaken a spherical shell, and what does it do to the energy landscape? Lee et
al. measured and computed the knockdown of the buckling pressure of clamped elastomer hemispheres
against the depth of an engineered dimple. Here the axisymmetric shell model of this repository, with
the tools of `examples/probing_spherical_shell`, reproduces their knockdown curves. It then computes the enthalpy barrier between the prebuckled shell and its
transition state, which the paper does not report, and how the barrier vanishes at the buckling
pressure.
[Lee, López Jiménez, Marthelot, Hutchinson & Reis (2016)](https://doi.org/10.1115/1.4034431)

![Measured knockdown with the model for the three mold shapes, and the dimple shapes used](knockdown_experiments.png)

The model is the clamped Hookean shell of `reconfig.models.axisym_shell_clamped` under live pressure.
The dimple is built into its stress-free shape (`profile_dome.py`). For the experiments the dimple
shapes are Lee's FEM profiles read from their Fig. 3b. Those are published only at δ = 207 µm, so they
are scaled by δ; the paper's shapes widen slightly with δ. The model passes through the measured points
with an rms deviation of 0.068, 0.071 and 0.037 for the three molds. This is about the scatter of the
measurements about Lee's own FEM lines. On average the model lies 0.015-0.037 above the measurements.
The shells also carry defects of their own: those made without a dimple buckle at 0.69 ± 0.06.
[Setup and choices](SETUP_CARD.md)

![Knockdown for Lee's eight Gaussian dimple widths, model on the paper's computed curves](knockdown_gaussian.png)

For Lee's Gaussian dimple (their Eq. 2) the problem is the same on both sides: geometry, clamp, live
pressure and defect. Only the shell theory and the discretisation differ. Over eight widths and 13
amplitudes the model differs from the paper's curves by at most 2.3 %, mostly below 1 %. The plateau
levels agree within 0.9 %. The maxima of the four branches in Lee's Fig. 5b are matched within 0.4 %.

| Observable | Lee et al. | This model | Difference (tolerance) |
|---|---|---|---|
| p_max/p_c, β0 = 8.83°, δ/t = 0.03 / 0.1 / 0.3 / 1 | 0.8951 / 0.7516 / 0.5348 / 0.2607 (Fig. 5b, read) | 0.8951 / 0.7489 / 0.5339 / 0.2607 | +0.01 / −0.37 / −0.17 / −0.02 % (1.4 % + reading) |
| p_max/p_c, eight λ × 13 δ (Fig. 6a) | read curves | `results/knockdown_gauss_*.txt` | largest 2.27 % (λ = 5, δ/t = 2.5), all 92 read points within |
| plateau level, λ = 1.5 … 5 (Fig. 7a) | 0.354 … 0.150 | 0.354 … 0.151 | at most 0.86 %, 8 of 8 within |
| measured knockdown, three molds (Fig. 4) | 16 / 15 / 18 points | rms 0.068 / 0.071 / 0.037 | within the scatter about Lee's FEM (13 / 4 / 11 points usable) |
| p̄ on the descending branches at w/t = 2, 4, 6, 8 (Fig. 5b) | read curves | `results/branch_fig5_dbar*.npz` | largest 1.71 %, 14 of 14 within (1.4 % + 0.003) |

All lines, with each tolerance and its basis, are in `results/comparisons.txt`. The tolerances were
fixed before the first comparison.

**Two maxima on the plateau of the wide dimples.** For λ ≥ 4 beyond the plateau onset, the pressure
path has two maxima. At λ = 4.5 and δ/t = 2.5 the first, at w/t = 1.6, reaches 0.153 p_c. The
pressure then dips and rises again to a second maximum of 0.163 p_c at w/t = 7.8. Lee define the
buckling pressure as the largest pressure of the path (Sec. 3.2). With that definition our values
agree with their plateau within 1 %, while the first maxima (open circles) lie up to 6 % below it. For
the narrow dimples the plateau has one maximum. What the shell does between the two maxima was not
examined.

## Barriers against pressure

![Branches beside Lee's Fig. 5b, barrier against pressure, near-fold scaling, transition-state shapes](barrier.png)

The equilibrium branch of the free shell rises to p_max and then descends. Lee's shell theory traces
the same branch with the pole deflection prescribed. At a pressure below p_max the branch holds the
prebuckled minimum on the rising part and, past the fold, a state with one negative Hessian eigenvalue
on the descending part. That state is the transition state of the axisymmetric landscape. The
barrier is the difference of their enthalpies G = E + pV. Lee did not compute barriers; their Fig. 5b
branches, which contain these transition states, agree with ours within 1.7 % out to w/t = 8.

| p/p_max | 0.7 | 0.8 | 0.9 | 0.95 | 0.99 | 0.995 | 0.999 |
|---|---|---|---|---|---|---|---|
| δ/t = 0.03 (p_max = 0.8951 p_c) | 2.25e-3 | 9.27e-4 | 2.41e-4 | 7.08e-5 | 5.28e-6 | 1.82e-6 | 1.59e-7 |
| δ/t = 0.1 (0.7489 p_c) | 3.23e-3 | 1.43e-3 | 4.16e-4 | 1.33e-4 | 1.10e-5 | 3.87e-6 | 3.43e-7 |
| δ/t = 0.3 (0.5339 p_c) | 5.06e-3 | 2.27e-3 | 6.81e-4 | 2.23e-4 | 1.89e-5 | 6.62e-6 | 5.89e-7 |
| δ/t = 1 (0.2607 p_c) | 6.31e-2 | 2.58e-2 | 5.95e-3 | 1.42e-3 | 8.95e-5 | 3.05e-5 | 2.66e-6 |

Barrier in E t³, Fig. 5 shell (R/t = 100, β0 = 8.83°). Near p_max it falls as (p_max − p)^1.52, ^1.51,
^1.51 and ^1.53, close to the 3/2 of a fold. At 0.7 p_max the transition state sits at a pole
deflection of 1.3, 1.6, 2.1 and 9.8 t for the four amplitudes. The largest amplitude has the flat
branch of Lee's Fig. 5b, so its transition state lies far along it. At 0.8 p_max the transition state
lies 1.07 t and 1.35 t inside the sphere at the pole for δ/t = 0.03 and 0.1, about three times as deep
as the prebuckled state. [Barrier tables](results/barrier_dbar0.3.txt)

## What an axisymmetric model cannot show

This model, like Lee's FEM and shell theory, admits only axisymmetric deformation. It finds the
axisymmetric limit point and the axisymmetric transition state. Lee cite an analysis (their ref. 23)
that found no non-axisymmetric bifurcation before the axisymmetric maximum, both for perfect shells
and for dimpled ones. Non-axisymmetric localized structures were seen only far into the postbuckling
regime of other tests. So the knockdown is within the scope of the axisymmetric model. The barrier is
the barrier along axisymmetric paths. A non-axisymmetric path through a lower saddle is not excluded,
so the computed barrier is an upper bound on the barrier over all paths.

## Checks and what did not work

| Check | Tolerance | Status |
|---|---|---|
| the fold finder of `probing_spherical_shell` reproduces its p_max (Abbasi's case) | 1e-4 | −2.2e-5 (N = 200), −4.3e-6 (N = 400): within |
| new profile shell equals `ClampedDomeShell` with Abbasi's profile | round-off | 1e-15: within (`tests/test_shell_imperfections.py`) |
| mesh: p_max at N = 800 against Richardson | (sets N) | −1.5e-4 and −1.6e-4 relative (two cases), order 2.00 |
| reading accuracy: Eq. 23 drawn in Fig. 6b | (sets r) | rms 0.0023; bias +0.0047 for δ/t < 0.5 |
| Hessian index 0 / 1 at each prebuckled state / saddle | exact | 28 of 28 pressures (four amplitudes): within |
| barrier exponent near the fold | 1.5 ± 0.05 | 1.520, 1.507, 1.505, 1.526: within |
| barrier from the branch integral of V dp | 1 % | within at p ≤ 0.95 p_max in every run; outside nearer the fold (table below); cause not established |
| Lee's descending branches, p at w/t = 2-8 | 1.4 % + 0.003 | 14 of 14 within, largest 1.71 % (`results/comparisons.txt`) |
| the probe route of `probing_spherical_shell` finds the same saddle (δ/t = 0.3) | 1e-5 | not completed: `probe_route_ts` stopped with "failed to resolve the descending zero-force equilibrium" at N = 800; not retried. The direct route gave δ/t = 0.3 at N = 800 at the first attempt |

**Check B1 is outside its 1 % tolerance near the fold; its cause is not established.** The check
compares the barrier with the integral of V dp along the branch from the prebuckled state through the
fold to the transition state. The table gives the difference, integral minus direct barrier, in E t³
and relative, for the two branch steps that were run. The rows for δ/t = 0.3 and 1 (step 0.004 only)
are in `results/b1_table.txt`.

| δ/t | p/p_max | barrier | step 0.004: abs | rel | step 0.001: abs | rel |
|---|---|---|---|---|---|---|
| 0.03 | 0.7 | 2.25e-3 | −4.9e-9 | −2.2e-6 | −9.5e-9 | −4.2e-6 |
| 0.03 | 0.8 | 9.27e-4 | −6.3e-8 | −6.7e-5 | −1.3e-8 | −1.4e-5 |
| 0.03 | 0.9 | 2.41e-4 | −9.3e-8 | −3.9e-4 | −1.5e-8 | −6.2e-5 |
| 0.03 | 0.95 | 7.08e-5 | −9.9e-8 | −1.4e-3 | −1.5e-8 | −2.2e-4 |
| 0.03 | 0.99 | 5.28e-6 | −7.9e-8 | −1.5e-2 | −1.4e-8 | −2.7e-3 |
| 0.03 | 0.995 | 1.82e-6 | −4.4e-8 | −2.4e-2 | −1.3e-8 | −7.2e-3 |
| 0.03 | 0.999 | 1.59e-7 | −5.4e-9 | −3.4e-2 | −5.4e-9 | −3.4e-2 |
| 0.1 | 0.7 | 3.23e-3 | −2.8e-8 | −8.7e-6 | −2.3e-8 | −7.2e-6 |
| 0.1 | 0.8 | 1.43e-3 | −1.2e-7 | −8.6e-5 | −2.9e-8 | −2.1e-5 |
| 0.1 | 0.9 | 4.16e-4 | −1.7e-7 | −4.1e-4 | −3.2e-8 | −7.8e-5 |
| 0.1 | 0.95 | 1.33e-4 | −1.7e-7 | −1.3e-3 | −3.2e-8 | −2.4e-4 |
| 0.1 | 0.99 | 1.10e-5 | −8.7e-8 | −7.9e-3 | −2.7e-8 | −2.5e-3 |
| 0.1 | 0.995 | 3.87e-6 | −4.6e-8 | −1.2e-2 | −2.2e-8 | −5.7e-3 |
| 0.1 | 0.999 | 3.43e-7 | −3.7e-9 | −1.1e-2 | −8.4e-9 | −2.5e-2 |

With the finer step the absolute difference stays between 1.3e-8 and 1.5e-8 E t³ for δ/t = 0.03, and
between 2.2e-8 and 3.2e-8 for 0.1, from 0.8 to 0.995 p_max. Over that range the barrier falls by a
factor of 510 (δ/t = 0.03) and 370 (0.1). At 0.999 p_max the difference is smaller, 5.4e-9 and 8.4e-9,
but the barrier is smaller still. So near the fold a roughly constant absolute difference becomes
large against a vanishing barrier. With the coarser step the difference is three to seven times larger
at 0.8-0.99 p_max. A 500 times tighter branch residual changed nothing (−3.40e-2 at 0.999, δ/t = 0.03).
After two attempts no further one was made. The direct barriers do not depend on the branch: they
agree to 2e-7 relative across the runs.

The perfect clamped hemisphere of this model loses axisymmetric stability at 1.0055 p_c for R/t = 100
(N = 800), but at 0.951 p_c for R/t = 78 (the value of `probing_spherical_shell`, reproduced here). The model's perfect-shell
pressure depends on R/t. At δ/t = 0.01 the path has four maxima (largest 1.028 p_c), which is outside
Lee's range and not compared.

## Reproduce

From the repository root, with `PYTHONPATH=src`:

```sh
python examples/shell_imperfections/run.py            # recompute and compare: 6 min, 4 processes
python examples/shell_imperfections/run.py --stored   # the same table from results/, in seconds
```

`run.py` computes again the 163 knockdown cases, the four branches past the maximum and the barriers
at four depths and seven pressures. It writes them to `runs/` (not in Git) and leaves `results/`
unchanged. It then compares the new values with the stored ones, with Lee's simulation and
experiments under the tolerances of `compare.py`, and with the numbers printed in the companion
review (`expected.toml`). The last run gave 46 passed, 0 failed and one known failure, the check of
the barriers near the fold described above. `--jobs 1` runs it on one process.

The stored files were made by the scripts below, one thread per job:

```sh
python examples/shell_imperfections/reuse_check.py
python examples/shell_imperfections/mesh_check.py
python examples/shell_imperfections/knockdown.py gauss 1.5 2 2.5 3 3.5 4 4.5 5
python examples/shell_imperfections/knockdown.py fig5
python examples/shell_imperfections/knockdown.py molds
python examples/shell_imperfections/barrier.py 0.03 0.1 0.3 1
python examples/shell_imperfections/branches.py
python examples/shell_imperfections/compare.py
python examples/shell_imperfections/figures.py
python -m pytest -q tests/test_shell_imperfections.py
```

The figure reading needs the paper's PDF and PyMuPDF. It is run once with that interpreter and writes
`results/lee_data.npz`:
`python -I examples/shell_imperfections/lee_read.py <paper.pdf> <image folder>`.

## Counts and what is open

The stored results hold the reuse and mesh checks; 104 Gaussian folds at R/t = 100 (8 widths), 13 at
R/t = 200, 5 for the Fig. 5 width (including δ/t = 0.01) and 42 for the experimental shapes at R/t = 108; barrier curves for
δ/t = 0.03, 0.1, 0.3 and 1 at seven pressures each; and the four Fig. 5 branches to w/t = 10.5. Two
refinement runs were made for the branch-integral check. Lee's collapse of the knockdown in λ holds to
1.6 % between R/t = 100 and 200 (λ = 2.5).

Open: the saddles have not been checked by a second route (`probe_route_ts` ended in an error at
δ/t = 0.3, N = 800, and was not retried; N = 400 was not tried). The cause of the difference of the
branch integral near the fold is not established.
