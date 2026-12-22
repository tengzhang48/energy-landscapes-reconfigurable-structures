# Snap-through of a spherical cap

A shallow spherical cap pushed at its apex snaps through to an inverted
shape. The inverted shape is a second stable state, and the two are joined
by a transition state. This example finds the rest state A, the transition
state B and the inverted state C, the path between them, and the force a
probe needs to push the cap over, and compares them with the paper's
finite-element results.

Source: J. R. Panter, J. Chen, T. Zhang, H. Kusumaatmaja, *Commun. Phys.*
2, 151 (2019), Supplementary Note 9 and Supplementary Fig. 13 (cap:
R = 151 mm, t = 0.7984 mm, α = 0.2 rad, E = 71000 MPa, ν = −0.3; the rim is
free to rotate with u<sub>z</sub> = 0, the apex is fixed in x–y). The paper
compared its triangular lattice with Abaqus shell elements and chose
ν = −0.3 "so that the spherical cap has an inverted local minimum".

```bash
python -m pip install -e ".[jax,plot]"
python examples/spherical_cap/run.py              # the paper's case, with checks (about 4 min on a GPU)
python examples/spherical_cap/run.py --nu 0.3     # the same cap at nu = +0.3
```

## The structure and its energy

The cap is a triangle mesh (2207 nodes, rings from the apex to the rim) and
its energy is the **Gingold discrete shell** (`reconfig.models.gingold_shell`;
Gingold, Secord, Han, Grinspun and Zorin, NYU, 2004): a constant-strain
membrane plus Koiter's bending energy written with a shape operator per
triangle, built from the hinge angles of its three edges. Unlike the
triangular lattice, it takes the material's Young's modulus, Poisson's ratio
and thickness directly. Its checks against our LAMMPS shell implementation
(not public), patch tests and plate benchmarks are in `verification/gingold_shell/`.

## What it does

1. **Probe.** The apex is lowered in steps of 0.1 mm; at each step the cap
   relaxes with the apex height held (a point probe; the paper used a
   hemispherical indenter). The force on the probe and the energy are
   recorded against the apex position z, measured from the rim plane.
2. **Transition state B.** Where the probe force falls back through zero,
   the probed shape is a stationary state of the free cap. Newton steps on
   the exact sparse Hessian refine it, and its negative eigenvalues are
   counted.
3. **Inverted state C.** The deepest probed shape is released and relaxed.
4. **The path.** Sliding downhill from B, kicked both ways along its
   negative mode, ends in A on one side and in C on the other.

## Result (ν = −0.3), against the paper

![Probe force, energy and shapes](states_nu-0.30_nr26_j0.png)

| | this example | paper (read off Suppl. Fig. 13) |
|---|---|---|
| probe force maximum | 343.8 N at z = 1.31 mm | about 350 N near 1.2 mm |
| transition state B | 900.3 N mm at z = −0.902 mm, one negative eigenvalue | about 870 N mm at −0.89 mm |
| inverted state C | 828.8 N mm at z = −2.234 mm, stable | about 800 N mm at −2.28 mm |

The paper's values are read off its figure (about ±15 N mm and ±0.05 mm).
Positions and force agree; the energies are about 3.5% higher. They depend
on the mesh: on a jittered mesh of the same size they are 1–2% higher still
(the shell's bending error on irregular meshes), and refinement lowers them
slowly (B: 906.3 N mm with 1076 nodes, 900.3 with 2207). As the paper notes,
the probe path meets the minimum-energy path at B but not elsewhere.

`run.py` checks that A and C are minima and B has exactly one negative
eigenvalue, that the descent from B ends in A and C, and that the force
maximum, the energies and the apex positions of B and C are within the
tolerances in `expected.toml` (5% and 0.1 mm, which cover the reading
precision and the difference between the two models).

## Poisson's ratio decides whether the inverted state exists

At ν = +0.3, with everything else the same, the probe force never falls back
to zero, and the cap released from z = −3.99 mm springs back to its rest
shape: there is no inverted state, so there is no snap-through to compare
(`states_nu+0.30_nr26_j0.png`). In a shell, ν sets the ratio of the Gaussian
to the bending rigidity, which matters for a doubly curved cap; this is why
the paper had to choose ν for its FE model to match the lattice, whose
bending behaves like ν = −1/3.

## Results files

`results/panter_cap_<case>.json`: probe curve, the states with their energies,
apex positions, lowest eigenvalues and shapes along y = 0, and the path from B,
for ν = −0.3 on four meshes (1076 or 2207 nodes; jitter 0 or 0.3) and ν = +0.3.
