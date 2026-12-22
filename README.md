# Energy landscapes of reconfigurable structures

Code, stored results, case pages and coded records for the review

> T. Zhang, J. Panter, H. Kusumaatmaja and X. Wang, *Mapping and Navigating Energy Landscapes of Reconfigurable
> Structures with AI Agents*.

A structure that can hold several shapes has an energy landscape: each stable shape is a minimum, and a route from
one shape to another crosses a barrier at a transition state. This repository computes these landscapes for twenty
published structures. For each study, AI agents directed by the authors rebuilt the model from the paper, compared it
with the published results, and computed quantities that the paper did not report, such as transition states and
barriers.

You will find here

- **`reconfig`**, a Python package with the search methods and the structural models;
- **examples for all twenty studies**, which run the calculations and compare them with the papers (eighteen folders: two
  folders hold two studies each, and two studies have two folders each);
- **case pages**, which tell how each study was rebuilt, what went wrong, and who decided what. Download the
  repository and open [case_studies/index.html](case_studies/index.html) in a browser;
- **the codebook and the coded records** behind the evidence matrix of the review.

## The twenty studies

The order is that of Table 1 of the review. The table there says what was compared and what was added.

| Structure | Study | Example | Case page |
|---|---|---|---|
| **Section 4: which shapes are stable** | | | |
| Spherical capsule | [Knoche and Kierfeld 2011](https://doi.org/10.1103/PhysRevE.84.046608) | [spherical_capsule](examples/spherical_capsule/) | capsule.html |
| Inflated cap and two-cap actuator | [Gorissen et al. 2020](https://doi.org/10.1126/scirobotics.abb1967) | [snapping_jumper](examples/snapping_jumper/) | jumper.html |
| Creased ring | [Huang et al. 2024](https://doi.org/10.1016/j.matt.2024.04.031) | [meta_ribbon](examples/meta_ribbon/) | meta_ribbon.html |
| Curved rod | [Leanza et al. 2026](https://doi.org/10.1126/sciadv.aed1774) | [rodori](examples/rodori/) | rod_origami.html |
| Plate trusses | [Ai et al. 2024](https://doi.org/10.1038/s41467-024-49210-3) | [multicompatible_truss](examples/multicompatible_truss/) | multicompatible_truss.html |
| Rod assembly | [J. Lee, Leanza and Zhao 2026](https://doi.org/10.1002/advs.76120) | [rodori](examples/rodori/) | rod_origami.html |
| **Section 5: how structures move between stable shapes** | | | |
| Straw segment | [Ilssar and Kochmann 2026](https://doi.org/10.1016/j.jmps.2026.106818) | [straw_frustum](examples/straw_frustum/) | beam_and_straw.html |
| Clamped strip and two-bar truss | [Wan et al. 2024](https://doi.org/10.1016/j.jmps.2023.105503) | [buckled_beam](examples/buckled_beam/), [von_mises_truss](examples/von_mises_truss/) | beam_and_straw.html |
| Compressed cylinder and shallow cap | [Panter et al. 2019](https://doi.org/10.1038/s42005-019-0251-4) | [cylinder_buckling](examples/cylinder_buckling/), [spherical_cap](examples/spherical_cap/) | cylinder.html |
| Pressurized hemisphere | [Abbasi, Yan and Reis 2021](https://doi.org/10.1016/j.jmps.2021.104545) | [probing_spherical_shell](examples/probing_spherical_shell/) | probed_shell.html |
| Perforated lattice | [Q. Zhang et al. 2024](https://doi.org/10.1016/j.tws.2024.112222) | [lattice_barrier](examples/lattice_barrier/) | lattice.html |
| Offset strip | [Guo et al. 2024](https://doi.org/10.1002/advs.202404404) | [offset_beam_jumper](examples/offset_beam_jumper/) | offset_strip_jumper.html |
| Three-bit switch | [Wu and Pasini 2026](https://doi.org/10.1016/j.jmps.2026.106544) | [three_bit_toggle](examples/three_bit_toggle/) | three_bit_switch.html |
| Turned ribbon | [Huang et al. 2024](https://doi.org/10.1016/j.jmps.2024.105721) | [ribbon_end_rotation](examples/ribbon_end_rotation/) | turned_ribbon.html |
| Magnetic strip | [Z. Wang et al. 2026](https://doi.org/10.1016/j.device.2025.100986) | [magnetic_ribbon](examples/magnetic_ribbon/) | magnetic_ribbon.html |
| Signal chain | [Raney et al. 2016](https://doi.org/10.1073/pnas.1604838113) | [signal_chain](examples/signal_chain/) | signal_chain.html |
| Swimmer arm | [Qing et al. 2026](https://doi.org/10.1126/sciadv.aeg9211) | [feather_star_swimmer](examples/feather_star_swimmer/) | swimmer.html |
| **Section 6: contact, friction, creep and imperfections** | | | |
| Friction strip | [Sano, Yamaguchi and Wada 2017](https://doi.org/10.1103/PhysRevLett.118.178001) | [friction_and_creep](examples/friction_and_creep/) | friction_strip.html |
| Creeping truss | [Gomez, Moulton and Vella 2019](https://doi.org/10.1016/j.jmps.2018.11.020) | [friction_and_creep](examples/friction_and_creep/) | creeping_truss.html |
| Dimpled shells | [A. Lee et al. 2016](https://doi.org/10.1115/1.4034431) | [shell_imperfections](examples/shell_imperfections/) | dimpled_shell.html |

Three more examples are not studies of Table 1. [methods_side_by_side](examples/methods_side_by_side/) compares search
methods on two small landscapes (Figure S8 of the review), [methods_at_scale](examples/methods_at_scale/) runs five of
them on larger structures, and [inflatable_origami](examples/inflatable_origami/) rebuilds a unit of
[Melancon et al. 2021](https://doi.org/10.1038/s41586-021-03407-4), which the review cites but which is not one of the twenty studies of Table 1.

## Quick start

Python 3.11 or newer.

```bash
python -m pip install -e ".[jax,plot,test]"
python examples/von_mises_truss/run.py --plot     # a few seconds: two states, one transition state, one route
python -m pytest -q                               # the fast checks, a few minutes
```

Start with [von_mises_truss](examples/von_mises_truss/), the smallest structure with two states.
[examples/README.md](examples/README.md) gives the command and the run time of every example. The small models need
only NumPy and SciPy. The larger ones need JAX; `cylinder_buckling` and `spherical_cap` are slow without a GPU build of JAX.
On a GPU, sparse Hessians are factorized by NVIDIA cuDSS when nvmath-python and CuPy are installed, and otherwise by
SciPy's SuperLU on the CPU.

## What agreement to expect

The reconstructions do not match the papers everywhere. Each example prints a line for every comparison, with its
tolerance and the source of the published value. A comparison that fails is kept and explained in the README of the
example, and the script then ends with exit code 1. [examples/README.md](examples/README.md) lists the examples for
which this is expected. A difference from a published value tests our reconstruction, not the published work.

## Methods

| Task | Small models: `reconfig` | Large models: `reconfig.jax` |
|---|---|---|
| Describe the structure | `Landscape(energy, gradient, hessian)` | an energy written in `jax.numpy` |
| Find a stable shape | `find_minimum` | `minimize`, `find_minimum` |
| Count the unstable directions | `classify`, `hessian_index` | `SparseHessian`: `count_below`, `lowest` |
| Find a transition state between two shapes | `bitss`, `refine_saddle` | `reconfig.jax.binary_images`, `newton_refine` |
| Find a transition state from one shape | `reconfig.single_ended` | `climb` |
| Find a minimum-energy path | `neb`, `reconfig.string_method` | `reconfig.jax.elastic_band`, `string_method` |
| Follow equilibria through folds | `reconfig.continuation`, `reconfig.arclength` | `reconfig.jax.continuation` |
| Trace the way down from a transition state | `descent_path` | `descent` |

You write the energy, and the methods need only the energy and its derivatives, which JAX computes. A reported stable
shape has zero net force and no unstable direction; a transition state has exactly one. Methods report a failure
instead of returning a doubtful number.

The structural models in `reconfig.models` are shells (`gingold_shell`, `lattice_shell`, `axisym_shell`,
`axisym_shell_clamped`, `closed_strip`), rods (`discrete_elastic_rod`, `bpm_rod`), solids (`axisym_solid`,
`plane_strain`, `quadratic_plane_strain`, `holey_lattice`, `magnetic_lattice`) and trusses (`pin_truss`).
[verification](verification/README.md) compares them with other codes and with known solutions.

## Layout

```
src/reconfig/     methods and models
examples/         one folder per reconstruction: README, run.py, published values, stored results
case_studies/     the case pages (open index.html)
records/          codebook, coded records of the studies, and the rulings of the lead agent
figures/          script and data of Figure 1 of the review
verification/     checks of the models against other codes and known solutions
tests/            fast checks, run on every change
```

## License

- **Code** (`src/`, `examples/`, `verification/`, `tests/`, and the scripts in `records/` and `figures/`): GNU General
  Public License, version 2 ([LICENSE](LICENSE)). Parts of it follow GPL code of others and keep its terms:
  `reconfig.models.lattice_shell` and the cylinder example follow Fortran and MATLAB code by Jack Panter (GPL version 2
  or later), and `reconfig.models.bpm_rod` follows the bonded-particle rod of LAMMPS (GPL version 2).
- **Case pages, coded records, figures and stored results**: Creative Commons Attribution 4.0 International
  ([LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0)).
- Values read from the figures and data files of the original studies remain under the terms of their sources, which
  each example names.

## Citation

Please cite the review; [CITATION.cff](CITATION.cff) has the details. If you use one of the examples, please cite the
original study as well.
