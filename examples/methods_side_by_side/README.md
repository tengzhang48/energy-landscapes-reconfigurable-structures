# Survey methods side by side: the truss and the straw frustum

Several methods can survey an energy landscape: double-ended searches for the transition state between two
known states, single-ended climbs from one state, searches for every stationary point connected to a high-index
one, and searches for stable states. This example runs them all on the same two small landscapes, counts what
each one costs, and records where and why each one fails.

```bash
python examples/methods_side_by_side/run.py            # every run and check (about 40 s on one core)
python examples/methods_side_by_side/run.py --quick    # two seeds, fewer settings (about 15 s)
python examples/methods_side_by_side/run.py --plot     # also writes methods.png and methods.json
```

The runs use tiny 2 × 2 matrices; `OMP_NUM_THREADS=1` gives the same wall time with a fraction of the CPU.

## The two landscapes

| Problem | Unknowns | Stationary points (reference) | Source |
|---|---|---|---|
| von Mises truss, h = 3.5 | hinge position (x, y) | S1, S2 (minima), T (index-1 saddle) | Wan et al., *JMPS* 2024, Fig. 1; `examples/von_mises_truss` |
| von Mises truss, h = 3.0 | same | same; the barrier out of S2 (0.00177) is 56.4 times smaller than out of S1 (0.0996) | the exercise in `examples/von_mises_truss/README.md` |
| straw frustum, γ = 0.39765 | ζ/ζ̄, rφ/ζ̄ | 4 minima, 4 index-1 saddles, 1 maximum | Ilssar and Kochmann, *JMPS* 2026; `examples/straw_frustum` |

The reference points come from Newton iterations at 300–400 random starts (and, for the frustum, from closed forms);
the truss has exactly 3 stationary points in its valid range, the frustum 9. Which minima each saddle connects comes
from walking downhill on both sides.

**Source of the h = 3.0 case.** Wan et al. (2024) use the truss only at h = 3.5. Their example of very unequal
barriers is a buckled beam (their Fig. 6: barriers 0.0566 and 0.0079 mJ; BITSS with α = 10 fails, α = 20 works).
The truss at h = 3.0 is this repository's own exercise; its numbers are checked here.

## Methods

| Method | What it needs | Function | Primary reference |
|---|---|---|---|
| binary-image transition state search (BITSS) | two states | `reconfig.bitss` | Avis, Panter, Kusumaatmaja, *J. Chem. Phys.* 157, 124107 (2022) |
| nudged elastic band, climbing image, FIRE | two states | `reconfig.neb` | Henkelman, Uberuaga, Jónsson, *J. Chem. Phys.* 113, 9901 (2000) |
| simplified string method | two states | `reconfig.string_method` | E, Ren, Vanden-Eijnden, *J. Chem. Phys.* 126, 164103 (2007) |
| min-mode climb (dimer force, exact softest mode) | one state | `reconfig.min_mode_climb` | Henkelman, Jónsson, *J. Chem. Phys.* 111, 7010 (1999) |
| gentlest ascent dynamics | one state | `reconfig.gentlest_ascent` | E, Zhou, *Nonlinearity* 24, 1831 (2011) |
| high-index saddle dynamics, downward (and upward) search | one high-index point | `reconfig.solution_landscape` | Yin, Zhang, Zhang, *SIAM J. Sci. Comput.* 41, A3576 (2019); Yin et al., *Phys. Rev. Lett.* 124, 090601 (2020) |
| minimisation from random starts | a box | `reconfig.random_start_minima` | |
| basin hopping | one state | `reconfig.basin_hopping` | Wales, Doye, *J. Phys. Chem. A* 101, 5111 (1997) |

## How the runs are judged

- **Same landscape object.** Every method calls the same `CountingLandscape`, which counts each call of the energy,
  the gradient and the Hessian. The frustum supplies an exact Hessian (counted as Hessians); the truss supplies
  none, so its Hessians are finite differences of the gradient and appear as 4 gradient calls each.
- **Same starts.** Each setting runs from the unperturbed start (the two states, the straight line between them, or
  the state itself) and from five seeded random perturbations (Gaussian, 2 % of the distance D between the states for
  BITSS, 5 % for the band interiors; a random direction for the single-ended climbs). Every setting of one method
  sees the same perturbed starts.
- **Same finish.** Each end point is polished by the same Newton iterations (`refine_saddle`, |∇E| ≤ 10⁻¹⁰ G₀,
  with G₀ the largest gradient on the straight line between the states). A run succeeds if the polished point is
  the expected stationary point **by position** (within 10⁻⁶ D) **and by Hessian index**. Stopping tolerances of the
  methods themselves are 10⁻⁶ G₀ or the equivalent.
- **Expected points.** Between two adjacent states, their saddle. Folded → deployed (not adjacent) the highest
  saddle of the easiest route, I-B+ or I-B−; bent+ → bent− (not adjacent), S-B+ or S-B−. A single-ended climb
  succeeds if it reaches a saddle connected to its starting state.
- **Settings were fixed before the runs, with one change.** After the first run, basin hopping (40 hops, step 0.5 D
  and 0.2 D) had found all minima in 0 of 2 runs; it now runs 100 hops with steps 0.5 D and 1.0 D. Both are
  reported. Also after the first run, an energy cap (100 × the largest stationary energy) was added to stop climbs
  that rise without bound; before, the same runs stopped at the step limit, also unconverged. After review, the
  downward search was corrected to search every lower index, as the paper states (it had searched only m − 1); all
  HiSD results here are for the corrected rule.

## Results

Gradient evaluations for the method itself (median and range over the starts); the Newton finish adds 2–21. "raw"
is the distance of the method's own output from the saddle, over D.

**Double-ended searches**

| Task | Method | Settings | Success | Unperturbed | Gradient evaluations | raw |
|---|---|---|---|---|---|---|
| truss h=3.5: S2 → S1 | BITSS | f = 0.5 | 5/6 | 1/1 | 1070 [951–14105] | 1e-09 |
| | BITSS | f = 0.2 | 6/6 | 1/1 | 3325 [3165–3549] | 2e-08 |
| | elastic band | 13 images | 6/6 | 1/1 | 2382 [1639–3311] | 1e-07 |
| | string | 13 images | 6/6 | 1/1 | 333 [333–346] | 5e-03 |
| truss h=3.0: S2 → S1 | BITSS | f = 0.5 | 2/6 | 0/1 | 6401 [0–19383] | 2e-07 |
| | BITSS | f = 0.2 | 5/6 | 1/1 | 3563 [0–3791] | 3e-08 |
| | BITSS | f = 0.5, α = 20 | 2/6 | 0/1 | 8044 [0–17785] | 1e-07 |
| | elastic band | 13 images | 6/6 | 1/1 | 4208 [3817–4499] | 7e-07 |
| | string | 13 images | 6/6 | 1/1 | 294 [281–307] | 2e-02 |
| frustum: stress-free → bent+ | BITSS | f = 0.5 | 3/6 | 1/1 | 4721 [925–9279] | 1e-07 |
| | BITSS | f = 0.2 | 4/6 | 1/1 | 3223 [3003–43599] | 1e-08 |
| | elastic band | 13 images | 6/6 | 1/1 | 2684 [1760–3278] | 6e-08 |
| | string | 13 images | 6/6 | 1/1 | 429 [351–468] | 1e-02 |
| frustum: bent+ → inverted | BITSS | f = 0.5 | 6/6 | 1/1 | 961 [883–1087] | 3e-09 |
| | BITSS | f = 0.2 | 6/6 | 1/1 | 2886 [2801–3117] | 1e-08 |
| | elastic band | 13 images | 6/6 | 1/1 | 2612 [2035–3322] | 9e-08 |
| | string | 13 images | 6/6 | 1/1 | 468 [442–520] | 2e-02 |
| frustum: stress-free → inverted (folded → deployed) | BITSS | f = 0.5 | 5/6 | 0/1 | 952 [703–1087] | 6e-09 |
| | BITSS | f = 0.2 | 5/6 | 0/1 | 2963 [2073–3001] | 3e-08 |
| | elastic band | 13 images | 5/6 | 0/1 | 2420 [1287–2618] | 2e-07 |
| | string | 13 images | 5/6 | 0/1 | 1248 [13–1300] | 6e-03 |
| frustum: bent+ → bent− (left → right) | BITSS | f = 0.5 | 0/6 | 0/1 | 9354 [763–39381] | - |
| | BITSS | f = 0.2 | 3/6 | 0/1 | 3375 [2605–94649] | 4e-08 |
| | elastic band | 13 images | 6/6 | 1/1 | 2282 [2123–2684] | 4e-08 |
| | string | 13 images | 6/6 | 1/1 | 280 [273–299] | 5e-02 |

With 7 images the elastic band needs 820–1370 and the string 140–770 gradient evaluations, with the same successes
(`methods.json`, or the printed table). A count of 0 means the run stopped before its first gradient (see below).

**Single-ended climbs** (7 starts: ± the softest mode and 5 random directions)

| Start | Method | Settings | Success | Gradient evaluations | Hessians |
|---|---|---|---|---|---|
| truss h=3.5: S1 | min-mode climb / gentlest ascent | step 0.01 D / dt 0.1 | 4/7 / 4/7 | 1100 / 5980 | finite differences |
| truss h=3.5: S2 | min-mode climb / gentlest ascent | | 2/7 / 2/7 | 395 / 725 | finite differences |
| truss h=3.0: S1 | min-mode climb / gentlest ascent | | 4/7 / 4/7 | 2240 / 11655 | finite differences |
| truss h=3.0: S2 | min-mode climb / gentlest ascent | | 2/7 / 2/7 | 605 / 2010 | finite differences |
| frustum: stress-free | min-mode climb / gentlest ascent | | 7/7 / 7/7 | 137 / 820 | 137 / 820 |
| frustum: inverted | min-mode climb / gentlest ascent | | 7/7 / 7/7 | 72 / 426 | 72 / 426 |
| frustum: bent+ | min-mode climb / gentlest ascent | | 4/7 / 5/7 | 101 / 520 | 101 / 520 |

A larger step (0.03 D, dt 0.3) gives the same successes at 1.1 to 3 times lower cost.

**Searches for all stationary points or all minima**

| Problem | Method | Settings | Found everything | Gradient evaluations |
|---|---|---|---|---|
| frustum, from the maximum | HiSD, downward (every lower index) | ε = 0.01 D, push "signs" | 0/1 (7 of 9 points) | 2120 (+ 550 Hessians) |
| | | ε = 0.001 / 0.1 D | 0/1 / 0/1 (7 of 9 each) | 2416 / 1836 (+ 644 / 458 Hessians) |
| | | push "axes" / 6 angles / 5 random draws | 0/1 / 0/1 / 0/5 (7 of 9 each) | 2137 / 3465 / 2591–2882 (+ 550–558 Hessians) |
| | | 5 jittered starts | 0/5 (7 of 9 each) | 2066–2183 (+ 555 Hessians) |
| | HiSD, downward + upward | ε = 0.01 D | 1/1 (9 of 9) | 6296 (+ 3744 Hessians) |
| truss h=3.5, from T | HiSD, downward | ε = 0.01 D | 1/1 (3 of 3) | 1325 |
| frustum | random starts | 10 / 40 starts | 4/5 / 5/5 | 331 / 1391 |
| frustum | basin hopping, 100 hops | step 0.5 D / 1.0 D | 1/5 / 5/5 | 4019 / 2928 |
| truss h=3.5 | random starts | 10 / 40 starts | 5/5 / 5/5 | 232 / 841 |
| truss h=3.5 | basin hopping, 100 hops | step 0.5 D / 1.0 D | 0/5 / 5/5 | 1283 / 1271 |

![Methods side by side](methods.png)

## What fails, and why

Each cause below is shown by the run's own numbers (`methods.json`, field `cause`).

1. **A start on a symmetry line stays on it.** The straight line from the folded to the deployed state is the axis
   φ = 0. The energy is symmetric about it, so its gradient has no φ component there and every band and image stays
   on the axis: the elastic band, the string and BITSS all end on the index-2 maximum (figure, panel b). The string
   "converges" after one iteration (13 gradient evaluations): the axis is a stationary string over the maximum. Every
   perturbed start (5 of 5) breaks the symmetry and reaches an I-B saddle. The paper adds "small-magnitude,
   positive-valued random noise" to its starting path for this reason (p. 8).
2. **BITSS and very unequal barriers.** Truss, h = 3.0, from the two states: with f = 0.5 the image that starts at
   S2 is below the energy of S2 after the first round (0.0404 < 0.0979), so it has left its basin, and both images
   end at S1 (panel a). With f = 0.2 the search succeeds. Raising α to 20 (Wan et al.'s remedy for their beam) does
   not help here: it fails from the two states and works from the same 2 of 5 perturbed starts as α = 10. The same
   failure appears in the frustum's own shallow well: stress-free → bent+ (barriers 1.329 and 0.0585) fails from 3
   of 6 starts with f = 0.5 and 2 of 6 with f = 0.2, each time with the bent-side image below the bent energy after
   round 1.
3. **BITSS between states that are not neighbours.** Between bent+ and bent− lies the stress-free basin. Both images
   fall below the bent energy in round 1 or 2 and end at the stress-free state (0/6 with f = 0.5, 3/6 with f = 0.2).
   The elastic band and the string find the route through the stress-free state from every start.
4. **BITSS needs a barrier between its starts.** At h = 3.0 one perturbed start (seed 3) raises an error in all
   three settings: the perturbed S2 image lies at energy 0.1034, above the saddle (0.0996), so the energy does not
   rise between the images. The barrier out of S2 is only 0.0018; a 2 % perturbation can exceed it.
5. **A single-ended climb finds only what lies along the softest mode.** From a truss state, one side of the softest
   mode leads to T; the other climbs to the edge of the model (|y| → 5, the bars vertical). From the frustum's bent
   state, +soft mode leads to the S-B saddle; −soft mode climbs the outer wall without bound, with the lowest curvature
   positive on the whole path (panel c), the case Henkelman and Jónsson describe. The I-B saddle lies 85.8° from the
   soft-mode line: the min-mode climb never reaches it. Gentlest ascent reaches it from one start (60° off the soft
   mode), because its direction relaxes gradually instead of snapping to the softest mode.
6. **What the downward search from the maximum finds, and what it does not.** The rule of Yin et al. (2020) looks
   for every lower index k < m from a point of index m. From the frustum's maximum (m = 2):
   - **k = 1**: the push is along the softer unstable mode v₂ (the φ direction), ±, and the search climbs along
     v₁ (the ζ direction). Near the maximum (ζ/ζ̄ = −0.112) the energy falls towards smaller ζ along v₁ once φ ≠ 0
     (∂U/∂ζ̂ = 12 ζ̂ φ̂² < 0), so both starts climb towards smaller ζ (monotonically, on the computed paths) and end
     at the two I-B saddles (ζ/ζ̄ = −0.47).
   - **k = 0**: descents from pushes along combinations of v₁ and v₂ end at the stress-free and the inverted states.
     From the I-B saddles, descents reach the inverted and both bent states.

   That is 7 of 9 points. The two S-B saddles (ζ/ζ̄ = +0.35) are below the maximum too, but no start of the rule
   leads to them. The index-1 starts are only the two pushes along ±v₂, and a descent ends at a saddle only if it
   starts on that saddle's stable manifold. The result is the same for ε = 0.001 to 0.1 D, for jittered starts and
   for every choice of the push combination tried (the paper leaves its coefficients open; the default here is equal
   weights with every sign pattern). Adding the upward search from the points found reaches the S-B saddles: 9 of 9.
   On a separable test landscape (`tests/test_methods_small.py`) the same rule finds 7 of 9 points with equal-weight
   pushes and 9 of 9 with pushes along single eigenvectors. There a pure push starts exactly on a symmetry axis,
   which is the stable manifold of the two saddles it then reaches. So that count depends on the choice; the
   frustum's does not.
7. **Basin hopping needs steps that can cross the farthest basin boundary.** With trial steps of ±0.5 D the truss S2
   basin is out of reach from S1 (the ridge lies 4.2 below S1 in y, the largest step is 3.2): 0 of 5. With ±1.0 D:
   5 of 5. On the frustum the inverted state is reachable only through a bent state with steps of 0.5 D (1 of 5).
   The temperature (0.3 or 1.0 times the energy scale) changed little.

## What to take away

- **Check where a method ends, not only that it stopped.** Almost every failure above ended without an error:
  on a maximum, on a minimum, or in a run-away that the energy cap or the model's edge stopped. Only one BITSS start
  raised an error. The Hessian index and the position against a reference catch all of them.
- **Cost.** On these problems the string method needs the fewest gradient evaluations for the path (medians
  140–1250), but its highest image is 0.5–12 % of D from the saddle and needs the Newton finish. The elastic band
  with FIRE needs 820–4200 (medians), BITSS 880–3800 in the runs that succeed. Single-ended climbs are cheapest when
  they succeed: 52–137 (min-mode climb) and 124–823 (gentlest ascent) on the frustum, plus one Hessian per step.
- **Every method has a landscape it cannot handle alone:** symmetric starts (all double-ended methods), unequal or
  non-adjacent wells (BITSS), saddles off the softest mode (single-ended), saddles that none of the rule's starts
  leads to (downward search), steps shorter than the basins (basin hopping).

## Limits of this comparison

- Two-dimensional landscapes only. Costs scale differently with size: the Hessian-based methods here use the exact
  Hessian, which large models cannot afford (`reconfig.jax` uses Hessian-vector products instead).
- The cost depends on each method's settings and stopping rule; the numbers are for the settings listed, chosen
  before the runs except for basin hopping (see above).
