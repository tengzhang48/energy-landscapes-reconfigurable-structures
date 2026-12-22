# Measuring a shell’s energy barrier with a point probe

How much work does it take to push a pressurized shell out of its initial stable shape? At the centre of the dimple, a displacement-controlled probe follows an equilibrium branch. The peak force marks the largest reaction during the push. Farther along, the reaction returns to zero. Releasing the probe there leaves an unstable equilibrium of the shell itself. Its enthalpy above the initial minimum is the barrier along this route. [Abbasi, Yan & Reis (2021)](https://doi.org/10.1016/j.jmps.2021.104545)

![Computed shell meridians at the preload, maximum force, force zero and plate-free inverted minimum](snapshots.png)

At normalized pressure 0.23 the force peaks near three shell thicknesses of travel and vanishes near 6.3 thicknesses. The barrier is about 8.5 × 10⁻⁶ in units of EhR². The last shape passes through the plane of the acrylic base used in the experiment. It is a minimum of the plate-free model. The prototype’s collapse shape and reverse barrier remain open.

## What the force curves reproduce

![Eleven model force–displacement curves on the paper’s Fig. 4 FEM trace cloud](fig4_comparison.png)

The model uses an axisymmetric, Hookean clamped hemisphere with the measured dimple. The paper uses an incompressible neo-Hookean shell in 3D FEM and a physical spherical tip. Travel starts at the preloaded pole. The digitized Fig. 4 FEM traces overlap, so the gray pixels show the family of curves. A point-by-point experimental error for each pressure cannot be inferred from this overlay. [Geometry and inputs](SETUP.md)

| Observable | Paper | Model |
|---|---|---|
| Buckling pressure, p/p_c | FEM 0.43, experiment 0.42 ± 0.01 | 0.4168 at N = 400 |
| First sampled pressure with a force zero within the Fig. 4 travel range | 0.19 | 0.19 (continuous threshold about 0.180) |
| Cubic extrapolation of maximum force to zero | 0.44 in experiment | 0.445, above the model's own fold |
| Perfect-shell force F/(Eh²) at ξ/h = 4.35 | 0.0445 ± 0.0008, Fig. 7 FEM | 0.0417, about 6% lower |

![Peak force against pressure and distance from each fold](fig5b_comparison.png)

Fig. 5b compares interior force peaks. At the two lowest pressures the maximum within the displayed travel occurs at its endpoint. The right panel shows sensitivity to the pressure origin. The text gives 0.43 for the FEM fold and the dashed guide reads 0.42352. Near the fold even that small difference changes the force ratio appreciably. We evaluate a local quadratic at each comparison pressure. [Ratios and pressure conventions](results/fig5b_collapse.txt)

![Perfect-shell force and the Fig. 7 FEM and asymptotic curves](fig7_comparison.png)

Fig. 7 uses the labeled logarithmic axes. The drawn Reissner and Pogorelov lines sit about 15% and 7% above the formulas evaluated at the paper’s dimensions. The gray FEM trace is the force comparator.

![Zero-crossing radius versus shell thickness and indentation regime](fig8_comparison.png)

Fig. 8 compares the first zero of the radial displacement against the color-coded FEM pixels. At R/h = 78 the table gives the paper’s median and 10th–90th percentile of retained pixels, plus three model distances to the same crossing: horizontal reference radius, horizontal deformed radius and reference meridional arc length. At the four compared indentations the model arc lengths differ from the pixel medians by +2.1%, +1.0%, +0.4% and −1.0%. The band describes the digitized pixels. [Fig. 8 distances](results/fig8_rh78.txt)

## What the landscape adds

![Barrier, integrated work and near-fold fit](landscape.png)

The released shell has one negative Hessian eigenvalue at each of eight zero-force states, for p/p_c from 0.19 to 0.41. Along this branch the integrated force agrees with the difference in enthalpy. The refined trapezoidal ratios range from 0.9876 to 0.9995. The coarse curve falls to 0.639 near the fold because its spacing misses much of the narrow force peak. This is a discretization effect in the work estimate. The exponent from the last three barriers is 1.59 using the fold on the same mesh and 1.65 using the finer-mesh fold. These data support a vanishing barrier. They leave room for other paths, including non-axisymmetric ones. [Work and step sizes](results/work_barrier_fine.txt)

![Clamped shell, pressure, pole probe and model nodes](setup.png)

## Reproduce the calculations

From the repository root with the project environment active:

```sh
export PYTHONPATH=src
python examples/probing_spherical_shell/run.py --full
python examples/probing_spherical_shell/fine_work.py
python examples/probing_spherical_shell/run.py --plot
python examples/probing_spherical_shell/benchmark_methods.py
python -m pytest -q tests/test_axisym_shell_clamped.py
```

At p/p_c = 0.34 the probe route found an index-one saddle. Eigenvector following reached the same point from one of six starts across two trust radii. The string climb stopped after 4,000 iterations with four negative modes and a residual of 0.00984. These outcomes apply to the recorded starts and settings. [Method outcomes and evaluation counts](results/methods.json). [Model verification](../../verification/axisym_shell_clamped/README.md)
