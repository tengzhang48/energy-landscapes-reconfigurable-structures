# Turned ribbon: surplus energy, yet no skip

A later check of the parent example, cited in the review (Supplementary Note on the turned ribbon).

When the rotated clamp passes the first fold, the ribbon snaps and releases more energy than the barrier out of the
intermediate shape. In some cases it stays in the intermediate shape all the same. This check asks why: does damping
remove the surplus, or does the motion keep it away from the barrier? It repeats releases of the parent example with
the clamp held just past the first fold (α_c1 + 10⁻³), keeps positions and velocities, and splits the energy.

**Result.**

- At strong damping (ν = 10, compression and shear 0.40) the surplus is gone before the ribbon arrives: the mechanical
  energy falls below the barrier at 1.52 s, before the closest approach to the transition state at 1.64 s, when 0.4 J
  is left.
- At weak damping (ν = 0.1) the first approach (about 0.95 s) still has 1.1 J more than the barrier but turns back.
  At that moment 7 % of the kinetic energy is on the unstable mode of the transition state and 89 % is in one other
  soft mode.
- At ν = 0.1 the later outcome is **not converged**: it changes with the time step, the integration rule and the
  estimated angular inertia. We draw no conclusion about the shape the ribbon finally reaches.

## The releases

Compression ΔL/L and shear ΔW/L = 0.40 unless stated. Implicit Euler with a step of 0.1 ms, as in the paper. "First
pass" is the first closest approach to the transition state (about 0.94 s; 1.64 s for ν = 10). B is the barrier out
of the intermediate shape at the held clamp angle; E − B is the mechanical energy above the transition state.

| ΔL/L, ν | outcome at 0.1 ms | B (J) | lost by first pass (J) | E − B then (J) | kinetic energy on the unstable mode then | in soft modes 1 / 2 then | E below B from (s) |
|---|---|---|---|---|---|---|---|
| 0.40, 10 | stays | 1.69 | 2.46 | −1.30 | 0.1 % | 9 / 91 % | 1.52 |
| 0.40, 0.1 | stays (not converged) | 1.69 | 0.10 | +1.06 | 6.6 % | 0.2 / 89 % | 3.44 |
| 0.38, 0.5 | skips at 0.98 s | 1.01 | 0.41 | +2.10 | 26 % | 10 / 73 % | 1.72 |
| 0.35, 0.3 | skips at 0.92 s | 0.20 | 0.33 | +4.26 | 51 % | 42 / 48 % | 2.06 |

The control passed: with the same scheme and step the releases reproduce `../results/skip.json` (differences below
2e-4).

**The three other releases of this table, and (0.39, 0.5),** end in the same shape with half the time step and with
the implicit midpoint rule.

**(0.40, 0.1) does not.** It skips (crossing at 2.02 to 2.06 s) with implicit Euler at 0.05 or 0.025 ms and with the
implicit midpoint rule at 0.1 or 0.05 ms (also at ν = 0.099 and 0.101 with midpoint, and at ν = 0.05 with Euler at
0.1 ms). It stays in the intermediate shape when the estimated angular inertia is halved or doubled, and with midpoint
at ν = 0.2 to 0.5; without damping it stays for 10 s with 1.17 J above the barrier. The time stepping also removes
energy: by 2.5 s the implicit Euler scheme at 0.1 ms has removed 0.38 J, about as much as the damping itself.

## Where the energy is

In the normal modes of the intermediate well (0.40): mode 1 (20 rad/s, one half-wave) makes up 82 % of the direction
to the transition state; mode 2 (31 rad/s, two half-waves with sway) is almost transverse to it.

| | mode 1 | modes 1 to 3 | modes 1 to 10 | participation ratio | share of kinetic energy toward the transition state |
|---|---|---|---|---|---|
| ν = 0.1, total energy at the kinetic peak, 0.84 s | 58 % | 84 % | 85 % | 2.6 | 44 % |
| ν = 0.1, kinetic energy, first pass | 0.2 % | 92 % | 94 % | 1.3 | 5 % |
| ν = 0.1, kinetic energy, mean over 0.6 to 2.5 s | 38 % | 91 % | 96 % | 2.7 | 31 % |
| ν = 10, kinetic energy, first pass | 9 % | 100 % | 100 % | 1.2 | 0.2 % |

The sum of the modal energies of the well is a good approximation only near the start (1.17 times the true energy at
the kinetic peak, 430 times at the first pass), so later rows split the kinetic energy, which splits exactly. At
compression 0.40 and 0.39, 2 to 5 principal motions hold 90 % of the kinetic energy between 0.6 and 2.5 s; the undamped
run needs 16 over 10 s.

So the energy does not spread over many modes: the motion sits in essentially two soft modes. At strong damping the
surplus is lost before the ribbon arrives. At weak damping only part of the energy pushes toward the barrier on the
first pass.

## Not shown

- The clamp is held; the paper keeps turning it. A check with the clamp turning at 0.01 rad/s from rest at
  α_c1 − 0.002 (ν = 0.1) also depends on the scheme: implicit Euler stays to 6 s at 0.1 ms and skips at 3.2 s at
  0.05 ms; midpoint has not crossed at 6 s with 0.53 J still above the barrier.
- The history from α = 0, and continuous turning during a snap with a converged outcome, were not computed.
- The paper's own code was not run. It uses the same scheme and step, so its case at ν = 0.1 may be affected in the
  same way.
- The transition state used is assumed to be the only way out of the intermediate well.
- The results concern the paper's simulated 1 m ribbon.

## How to run

From this folder: `source env.sh` (puts the repository's `src/` on the Python path; set `PY` to choose the interpreter)
or install the package. The model, the time stepping and the static solver are those of the parent example
(`../ribbon.py`, `../dynamics.py`, `../studies.py`). The scripts overwrite files in `results/`.

| Command | What it does | Time |
|---|---|---|
| `python summarize.py` | control against `../results/skip.json` and one row per run, from `results/analysis.json` and `logs/`; writes `results/summary.json` | 1 s |
| `python states.py`; `python states039.py` | the fold state, intermediate minimum and transition state; writes `results/states_dW040.npz` | 1.5 min; 1 min |
| `python modeshapes.py` | the soft modes (and, for runs present in `data/`, the principal motions); writes `results/modes.json` | 1 s |
| `python run_one.py be_040_nu10 --dL 0.40 --nu 10` | one release; writes `data/` | 1 to 25 min a run |
| `python analyze.py [TAG ...]` | energy budget and partition of the runs in `data/`; writes `results/analysis.json` | about 5 s a run |
| `python conservative.py` | the undamped run (needs `data/im_040_nu0.npz`) | 1 s |
| `python run_turn.py turn_be_040_nu0.1 --dL 0.40 --nu 0.1` | release with the clamp still turning; writes `data_turn/` | 7 to 11 min a run |
| `python turn_energy.py` | energy above the barrier in the turning runs | needs `data_turn/` |

The raw time histories (2.3 GB) are not in the repository; [LARGE_FILES.md](LARGE_FILES.md) lists them with the command
for each. The logs of the runs are in `logs/`.
