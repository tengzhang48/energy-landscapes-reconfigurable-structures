# Buckling of a compressed cylindrical shell

A thin cylinder under end shortening can stay unbuckled or snap into
dimpled shapes. The first dimple forms over an energy barrier: the
transition state between the unbuckled state and a single dimple. This
example computes the two states, the transition state and the path between
them, for a shell with 33,000 unknowns.

Source: J. R. Panter, J. Chen, T. Zhang, H. Kusumaatmaja, *Commun. Phys.*
2, 151 (2019), and the authors' code, which is not public
(NewGMIN for minima, NewString for transition states). This example is a
JAX port of that code, checked against its outputs. The code is Copyright (C)
Jack Panter 2026 and licensed under the GNU General Public License, version 2
or later, and the port keeps those terms.

```bash
python -m pip install -e ".[jax,plot]"   # a GPU build of JAX makes this minutes, not hours
python examples/cylinder_buckling/run.py           # the authors' case, with checks
python examples/cylinder_buckling/run.py --plot    # also writes path.png
```

## The structure and its energy

The shell is a triangulated lattice of nodes (`reconfig.models.lattice_shell`). Neighbouring
nodes are joined by stretching springs, and neighbouring triangles by
bending hinges:

E = Σ k<sub>s</sub> (r − r<sub>0</sub>)² + Σ k<sub>b</sub> [1 − cos(θ − θ<sub>0</sub>)]

(the paper's Eq. 2). The mesh is rebuilt exactly as the authors' code
builds it, and the energy is the one that code uses.

- **Case.** The authors' example: aspect ratio A<sub>0</sub> = L<sub>0</sub>/(2R<sub>0</sub>) = 3,
  end shortening λ = L/L<sub>0</sub> = 0.999, control ratio
  k<sub>s</sub>R<sub>0</sub>²/k<sub>b</sub> = 2.5×10⁵ (an aluminium drinks can).
  This is the system of the paper's Fig. 3c.
- **Mesh.** 100 nodes around, 110 rings: 11,000 nodes. The two end rings
  are fixed, which leaves 32,400 unknowns.
- **Units.** Lengths in mesh units with R<sub>0</sub> = 50; energies reduced,
  E<sub>r</sub> = E/k<sub>b</sub>. The authors' code prints 100 E<sub>r</sub>.
- **The energy is all you write.** Gradients and Hessian-vector products
  come from JAX's automatic differentiation; no derivative is written by hand.

## Steps (in `run.py`)

0. **Check the model.** The mesh has the authors' counts and rest
   geometry, the energy is zero at rest, and a finite difference matches the
   automatic gradient.
1. **Unbuckled state.** Scale the axial coordinates by λ and relax
   (L-BFGS).
2. **Single dimple.** Push a paraboloidal dimple into the centre (depth 10,
   the authors' perturbation) and relax.
3. **String.** Ten images between the two states, twenty iterations of the
   simplified string method, with the authors' settings.
4. **Transition state.** From the highest image, climb along the softest
   mode until close to the saddle, then finish with Newton steps on the exact
   sparse Hessian (factorised on the GPU). Verify it: exactly one negative
   eigenvalue.
5. **Path.** Slide downhill from both sides of the saddle. One side must
   reach the unbuckled state; the other reaches a single-dimple state.

Every state is classified by its exact stability index (the number of
negative Hessian eigenvalues, counted by Sylvester's law of inertia), not by
an eigenvalue solver's estimate.

## Results

All energies are E<sub>r</sub>; "authors' code" values are its outputs
divided by 100 (sources in `expected.toml`). One run takes about one minute
on an NVIDIA A100 (the first run on a machine adds about 15 s of
compilation; compiled code is then cached on disk).

| Quantity | This code | Authors' code |
|---|---|---|
| Unbuckled state | 11.0951542238 (index 0) | 11.0951542237 |
| Single dimple (step 2) | 10.9256386940 (index 0) | 10.9256386950 |
| Transition state | 11.1199180987 (index 1) | 11.1199180986 |
| Barrier, transition state − unbuckled | 0.0247638748 | 0.0247638748 |
| Negative eigenvalue at the transition state | −0.00457539 (exact) | −0.0045756 (finite-difference estimate) |
| Dimple side of the path ends at | a single-dimple minimum: usually 10.9256386940 (the state of step 2); repeats also reached 10.9262776746 (the authors' end state) and 10.9220515309 | 10.9262776746 (second descent; its first descent reaches 10.9256386940) |

![Path and radial displacement fields](path.png)

*Left: energy along the path, against the paper's path coordinate
s = Σ<sub>i</sub>|**a**<sub>i</sub> − **a**<sub>i</sub><sup>0</sup>| / R<sub>0</sub>
(its Eq. 1, from the unbuckled state). Right: radial displacement
d/R<sub>0</sub> of the unbuckled state, the transition state and the
single dimple, unrolled (angle × axial position).*

- **Same states, same saddle.** The energies agree to about 10⁻¹⁰, which is
  the convergence precision of both codes. The transition state found here
  lies 4.7×10⁻⁵ (in the 32,400-dimensional distance) from the authors'
  stored one.
- **Both end states come from the authors' own routine.** Its downhill
  routine descends twice from the saddle. The first descent (L-BFGS memory
  10) reaches 10.9256387, the state of step 2. The second (memory 1),
  which records the path, converges at 10.9262777, a neighbouring
  single-dimple minimum (no negative eigenvalue; 6.7 mesh units away); its
  stored path reports that one. Replaying the routine
  unchanged from its stored climbing image reproduces that path to all
  printed digits. Single-dimple minima lie close together here, and which
  one a descent reaches depends on the descent and on rounding: this
  example's descent usually ends in the state of step 2, but repeats also
  reached the authors' end state (to 10⁻¹¹) and a third one, 10.9220515.
  Which minima a transition state connects is therefore not unique here.
- **The paper's figure gives lower energies.** The paper's Fig. 3c (this
  system) shows the unbuckled state at about 11.086 and its junction with
  the rest of the landscape (the lowest barrier out of the unbuckled state
  among the states surveyed) at about 11.096, a barrier of about 0.010.
  Supplementary Table 2 lists E<sub>TS</sub> = 11.09301 for A<sub>0</sub> = 3;
  its caption gives λ = 0.9986, but at λ = 0.9986 the unbuckled energy alone
  is 21.74 (computed here), so the row most likely belongs to λ = 0.999. The
  code example gives 11.0952, 11.1199 and a barrier of 0.025. Its transition
  state has the shape of the paper's (Supplementary Fig. 8a; deepest point
  1.7 % of R<sub>0</sub> here, 1.8 % on the paper's colour bar). The paper
  does not state the mesh or run settings of Fig. 3c, and a finer mesh moves
  the barrier further from the figure's value (table below), so what sets
  the difference is not known yet.

| Mesh (nodes around × rings) | Unbuckled | Transition state | Barrier | Negative eigenvalue |
|---|---|---|---|---|
| 100 × 110 (the authors' example) | 11.0952 | 11.1199 | 0.0248 | −0.00458 |
| 150 × 165 (`run.py --nx 150`) | 11.0366 | 11.0650 | 0.0285 | −0.00160 |
| Paper, Fig. 3c and Suppl. Table 2 | ≈ 11.09 | 11.093 | ≈ 0.01 | |

  The barrier changes by 15 % between the two meshes, while the paper's
  resolution test (its Supplementary Note 6) checks total energies, to 1 %.
  A barrier is 0.2 % of the total energy here, so it needs its own
  resolution test before barriers are compared across systems.

## What to take away

- **A shell has many states close together.** Pushing in dimples of depth 5,
  10 and 15 gives the same single-dimple state, but depths 20 and 25 give
  two others (10.9295 and 10.9352), and the path from the saddle can end in
  yet another. The paper calls such groups clusters of minima.
- **Transition states come in close groups too.** Most runs reach the
  authors' transition state, but in one run on 1 Nov 2026 the climb, starting
  from a string whose highest image differed slightly (GPU rounding), reached
  another one between the same two states, 4.7×10⁻⁶ higher (E<sub>r</sub>
  11.1199227569, one negative eigenvalue). The checks accept such a neighbour
  and say so.
- **A stationary point is not yet a transition state.** Newton steps from the
  highest string image, or from a climb stopped at |g| < 10⁻⁴ (in some runs
  10⁻⁵), converge to a saddle with three negative eigenvalues, only 7×10⁻⁵
  above the transition state. Only the exact index check tells them apart; `run.py` climbs closer
  and tries again until the index is one.
- **Count negative eigenvalues exactly.** The softest modes of a cylinder come
  in nearly equal pairs. Iterative eigenvalue solvers can stop on the wrong
  member of a pair or converge very slowly; the inertia of the sparse
  Hessian (Sylvester's law) gives the count exactly.

## How this port differs from the authors' code

The model (mesh, energy, compression, dimple) is the authors'. The
methods follow their design but differ where the checks showed a reason:

| | Authors' code | This port |
|---|---|---|
| Derivatives | gradient written by hand | automatic (JAX); it agrees with the hand-written one to 10⁻¹³ |
| Minimiser | L-BFGS; a step is accepted unless the energy rises by more than 10 % | L-BFGS with a descent (Armijo) line search; failures are reported |
| String | 10 images, 100 L-BFGS steps per iteration, step cap 0.25 → 0.00025 | the same, with all images relaxed at once on the GPU |
| Climbing | along the fixed string tangent | along the softest mode, refreshed every 100 steps; a climb along the fixed tangent diverged here (we did not test why) |
| Saddle check | curvature estimated along one direction | exact count of negative eigenvalues (sparse factorisation, on the GPU with cuDSS); Newton refinement |
| Units | prints 100 E<sub>r</sub> | E<sub>r</sub> (double precision makes the factor 100 unnecessary) |

Two details of the authors' run matter at the 10⁻⁴ level. Its compression
`squash_factor = 0.999` is a single-precision literal (0.999000013), and its
states are stored with ten significant digits, which moves the fixed end
rings to y = ±149.8500019. The string run used those end positions, so this
example uses λ = 149.8500019/150 to compare with it. At λ = 0.999 exactly the
cylinder is slightly more compressed, and the unbuckled energy is 11.0954351,
2.8×10⁻⁴ higher.
