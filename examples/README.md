# Examples

Each folder rebuilds a published model and compares it with the paper. `run.py` prints one line per comparison, with
the published value, our value and the tolerance. The published values and where they come from are in `expected.toml`
or in the README of the folder.

Run the commands from the top folder of the repository. The times are for one run on a workstation, with one CPU thread
unless a GPU is named.

| Example | Structure and study | Command | Time | Exit code 1 is expected because |
|---|---|---|---|---|
| **Section 4** | | | | |
| [spherical_capsule](spherical_capsule/) | capsule, Knoche and Kierfeld 2011 | `python examples/spherical_capsule/run.py` | 3.5 min | the critical volume and the rim curvature of Fig. 11 differ |
| [snapping_jumper](snapping_jumper/) | inflated cap and two-cap actuator, Gorissen et al. 2020 | `python examples/snapping_jumper/run.py` | 1 min | |
| [meta_ribbon](meta_ribbon/) | creased ring, Huang et al. 2024 (*Matter*) | `python examples/meta_ribbon/run.py` | 10 s | |
| [rodori](rodori/) | curved rod, Leanza et al. 2026; rod assembly, J. Lee et al. 2026 | `python examples/rodori/run.py` | 2 min | |
| [multicompatible_truss](multicompatible_truss/) | plate trusses, Ai et al. 2024 | `python examples/multicompatible_truss/run.py` | 5 min | |
| **Section 5** | | | | |
| [von_mises_truss](von_mises_truss/) | two-bar truss, Wan et al. 2024 | `python examples/von_mises_truss/run.py` | 1 s | |
| [straw_frustum](straw_frustum/) | straw segment, Ilssar and Kochmann 2026 | `python examples/straw_frustum/run.py` | 10 s | |
| | straw of six segments, same study | `python examples/straw_frustum/straw_uniaxial.py` | 2 s | |
| [buckled_beam](buckled_beam/) | clamped strip, Wan et al. 2024 | `python examples/buckled_beam/run.py` | 8 min | |
| [cylinder_buckling](cylinder_buckling/) | compressed cylinder, Panter et al. 2019 | `python examples/cylinder_buckling/run.py` | 1.5 min (GPU) | |
| [spherical_cap](spherical_cap/) | shallow cap, Panter et al. 2019 | `python examples/spherical_cap/run.py` | 4 min (GPU) | |
| [probing_spherical_shell](probing_spherical_shell/) | pressurized hemisphere, Abbasi et al. 2021 | `python examples/probing_spherical_shell/run.py` | 25 s | |
| [lattice_barrier](lattice_barrier/) | perforated lattice, Q. Zhang et al. 2024 | `python examples/lattice_barrier/run.py` | 1 min | |
| [offset_beam_jumper](offset_beam_jumper/) | offset strip, Guo et al. 2024 | `python examples/offset_beam_jumper/run.py` | 1 min | |
| [three_bit_toggle](three_bit_toggle/) | three-bit switch, Wu and Pasini 2026 | `python examples/three_bit_toggle/run.py` | 1.5 min | |
| [ribbon_end_rotation](ribbon_end_rotation/) | turned ribbon, Huang et al. 2024 (*JMPS*) | `python examples/ribbon_end_rotation/run.py` | 5.5 min | random starts miss one stable shape at a rotation of 0.1 rad |
| [magnetic_ribbon](magnetic_ribbon/) | magnetic strip, Z. Wang et al. 2026 | `python examples/magnetic_ribbon/run.py` | 7 min | |
| [signal_chain](signal_chain/) | signal chain, Raney et al. 2016 | `python examples/signal_chain/run.py` | 3.5 min | the front is 12.2 % slower than the published simulation |
| [feather_star_swimmer](feather_star_swimmer/) | swimmer arm, Qing et al. 2026 | `python examples/feather_star_swimmer/run.py` | 3 min | |
| **Section 6** | | | | |
| [friction_and_creep](friction_and_creep/) | friction strip, Sano et al. 2017; creeping truss, Gomez et al. 2019 | `python examples/friction_and_creep/run.py` | 1 min | two snap times differ |
| [shell_imperfections](shell_imperfections/) | dimpled shells, A. Lee et al. 2016 | `python examples/shell_imperfections/run.py` | 6 min | |
| **Not in Table 1** | | | | |
| [methods_side_by_side](methods_side_by_side/) | search methods on the truss and the straw segment (Figure S8) | `python examples/methods_side_by_side/run.py` | 40 s | |
| [methods_at_scale](methods_at_scale/) | five search methods on larger structures | see its README | hours | |
| [inflatable_origami](inflatable_origami/) | one origami unit, Melancon et al. 2021 | `python examples/inflatable_origami/run.py --quick` | 6 min | three values of design II-B differ |

`shell_imperfections` ends normally but prints one failed check that its README explains.

Three folders hold a later check that the review cites: [meta_ribbon/fold_check](meta_ribbon/fold_check/),
[ribbon_end_rotation/damping_check](ribbon_end_rotation/damping_check/) and
[multicompatible_truss/valley_check](multicompatible_truss/valley_check/).

## Adding an example

Make a folder with a `README.md` (the question, the source, what was computed, what differs), a `run.py` with a default
case that reproduces the source, and `expected.toml` (each published value with its tolerance and where it stands in the
paper). Take the structure from `reconfig.models`, or write a small model in the folder, and use the methods in
`reconfig` and `reconfig.jax`. Set the tolerances before the comparison is made.
