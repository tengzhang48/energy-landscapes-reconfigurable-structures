| Structure | Method | Setting | Successes | Gradients to success, median [range] | Failures by class | Points reached |
|---|---|---|---|---|---|---|
| truss (2) | BITSS | 0.2 | 3/3 | 1104 [1084, 1124] | - | T |
| truss (2) | BITSS | 0.5 | 2/3 | 433 [433, 433] | physical 1 | S1; T |
| truss (2) | NEB, climbing image | 13 | 3/3 | 1639 [1276, 2156] | - | T |
| truss (2) | NEB, climbing image | 7 | 3/3 | 625 [515, 680] | - | T |
| truss (2) | string (L-BFGS) | 13 | 3/3 | 456 [419, 539] | - | T |
| truss (2) | string (L-BFGS) | 7 | 3/3 | 115 [115, 125] | - | T |
| truss (2) | string, forward Euler | 13 | 3/3 | 209 [209, 220] | - | T |
| truss (2) | min-mode climb (L-BFGS) | 0.001 | 1/3 | 381 [381, 381] | physical 2 | S2; T; unnamed point of index 0 (E inf) |
| truss (2) | min-mode climb (L-BFGS) | 0.01 | 1/3 | 127 [127, 127] | physical 2 | T; unnamed point of index 0 (E inf) |
| truss (2) | min-mode climb, explicit | 0.01 | 1/3 | 164 [164, 164] | physical 2 | T; unnamed point of index 0 (E inf) |
| truss (2) | gentlest ascent | 0.1 | 1/3 | 957 [957, 957] | physical 2 | T; unnamed point of index 0 (E inf) |
| truss (2) | gentlest ascent | 0.3 | 1/3 | 318 [318, 318] | physical 2 | T; unnamed point of index 0 (E inf) |
| beam (980) | BITSS | 0.2 | 0/3 | - | numerical 3 | T |
| beam (980) | BITSS | 0.5 | 2/3 | 79302 [77739, 80866] | physical 1 | S1; T; T_mirror |
| beam (980) | NEB, climbing image | 13 | 0/3 | - | numerical 3 | nearly straight state (index 3) |
| beam (980) | NEB, climbing image | 7 | 0/3 | - | numerical 3 | nearly straight state (index 3) |
| beam (980) | string (L-BFGS) | 13 | 0/3 | - | numerical 3 | nearly straight state (index 3) |
| beam (980) | string (L-BFGS) | 7 | 0/3 | - | numerical 3 | an index-2 point with Sigma's energy (Sigma's half-turn image); nearly straight state (index 3) |
| beam (980) | string, forward Euler | 13 | 0/3 | - | numerical 3 | an index-2 point with Sigma's energy (Sigma's half-turn image); nearly straight state (index 3) |
| beam (980) | min-mode climb (L-BFGS) | 0.001 | 3/3 | 19709 [16836, 21105] | - | T; T_mirror |
| beam (980) | min-mode climb (L-BFGS) | 0.01 | 3/3 | 17773 [10637, 21397] | - | T; T_mirror |
| beam (980) | min-mode climb, explicit | 0.01 | 0/3 | - | numerical 3 | None |
| beam (980) | gentlest ascent | 0.1 | 0/3 | - | numerical 3 | S1 |
| beam (980) | gentlest ascent | 0.3 | 0/3 | - | numerical 3 | S1 |
| strip (3160) | BITSS | 0.2 | 0/3 | - | physical 3 | C |
| strip (3160) | BITSS | 0.5 | 0/3 | - | physical 3 | C |
| strip (3160) | NEB, climbing image | 13 | 0/3 | - | numerical 3 | None |
| strip (3160) | NEB, climbing image | 7 | 0/3 | - | numerical 3 | None |
| strip (3160) | string (L-BFGS) | 13 | 0/3 | - | numerical 3 | None |
| strip (3160) | string (L-BFGS) | 7 | 0/3 | - | numerical 3 | None |
| strip (3160) | string, forward Euler | 13 | 0/3 | - | numerical 3 | None |
| strip (3160) | min-mode climb (L-BFGS) | 0.001 | 0/3 | - | numerical 3 | C |
| strip (3160) | min-mode climb (L-BFGS) | 0.01 | 0/3 | - | numerical 3 | C; None |
| strip (3160) | min-mode climb, explicit | 0.01 | 0/3 | - | numerical 1, physical 2 | None |
| strip (3160) | gentlest ascent | 0.1 | 0/3 | - | numerical 3 | C |
| strip (3160) | gentlest ascent | 0.3 | 0/3 | - | numerical 3 | C |
| cylinder (32,400) | BITSS | 0.2 | 0/3 | - | numerical 3 | TS |
| cylinder (32,400) | BITSS | 0.5 | 0/3 | - | physical 3 | dimple |
| cylinder (32,400) | NEB, climbing image | 13 | 0/3 | - | numerical 3 | None; dimple |
| cylinder (32,400) | NEB, climbing image | 7 | 0/3 | - | numerical 3 | None; unbuckled |
| cylinder (32,400) | string (L-BFGS) | 13 | 0/3 | - | numerical 3 | unbuckled |
| cylinder (32,400) | string (L-BFGS) | 7 | 0/3 | - | numerical 3 | unbuckled |
| cylinder (32,400) | string, forward Euler | 13 | 0/3 | - | numerical 3 | None |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.001 | 2/3 | 13126 [12887, 13365] | physical 1 | a copy of the TS elsewhere on the cylinder (same energy); unnamed point of index 1 (E 10.95021426); unnamed point of index 1 (E 11.11992276) |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.01 | 0/3 | - | numerical 3 | None; unbuckled |
| cylinder (32,400) | min-mode climb, explicit | 0.01 | 0/3 | - | numerical 3 | None; unbuckled |
| cylinder (32,400) | gentlest ascent | 0.1 | 0/3 | - | numerical 3 | unbuckled |
| cylinder (32,400) | gentlest ascent | 0.3 | 0/3 | - | numerical 3 | unbuckled |

| Structure | Method | Setting | Start | Outcome | Gradients | HVP-equivalents (Hessians) | Point reached after the finish | Its two sides slide to | Cause (failures) | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| truss (2) | BITSS | 0.2 | 0 | success | 1084 | 0 | T | S2, S1 |  | 2 |
| truss (2) | BITSS | 0.2 | 1 | success | 1104 | 0 | T | S2, S1 |  | 4 |
| truss (2) | BITSS | 0.2 | 2 | success | 1124 | 0 | T | S2, S1 |  | 4 |
| truss (2) | BITSS | 0.5 | 0 | success | 433 | 0 | T | S2, S1 |  | 2 |
| truss (2) | BITSS | 0.5 | 1 | success | 433 | 0 | T | S2, S1 |  | 3 |
| truss (2) | BITSS | 0.5 | 2 | fail: physical | 56340 | 0 | S1 |  | the image started at A fell below E(A) in round 1 (0.09237809333 < 0.1478033352): it left its basin (barrier ratio 6.8); target distance below 1e-6 d0 before the midpoint gradient met eps; the finish from its last point reaches S1 | 4 |
| truss (2) | NEB, climbing image | 13 | 0 | success | 1276 | 0 | T | S2, S1 |  | 0 |
| truss (2) | NEB, climbing image | 13 | 1 | success | 2156 | 0 | T | S2, S1 |  | 1 |
| truss (2) | NEB, climbing image | 13 | 2 | success | 1639 | 0 | T | S2, S1 |  | 1 |
| truss (2) | NEB, climbing image | 7 | 0 | success | 515 | 0 | T | S2, S1 |  | 0 |
| truss (2) | NEB, climbing image | 7 | 1 | success | 625 | 0 | T | S2, S1 |  | 1 |
| truss (2) | NEB, climbing image | 7 | 2 | success | 680 | 0 | T | S2, S1 |  | 1 |
| truss (2) | string (L-BFGS) | 13 | 0 | success | 419 | 0 | T | S2, S1 |  | 1 |
| truss (2) | string (L-BFGS) | 13 | 1 | success | 539 | 0 | T | S2, S1 |  | 3 |
| truss (2) | string (L-BFGS) | 13 | 2 | success | 456 | 0 | T | S2, S1 |  | 3 |
| truss (2) | string (L-BFGS) | 7 | 0 | success | 115 | 0 | T | S2, S1 |  | 1 |
| truss (2) | string (L-BFGS) | 7 | 1 | success | 115 | 0 | T | S2, S1 |  | 2 |
| truss (2) | string (L-BFGS) | 7 | 2 | success | 125 | 0 | T | S2, S1 |  | 2 |
| truss (2) | string, forward Euler | 13 | 0 | success | 209 | 0 | T | S2, S1 |  | 1 |
| truss (2) | string, forward Euler | 13 | 1 | success | 220 | 0 | T | S2, S1 |  | 1 |
| truss (2) | string, forward Euler | 13 | 2 | success | 209 | 0 | T | S2, S1 |  | 1 |
| truss (2) | min-mode climb (L-BFGS) | 0.001 | +soft | fail: physical | 865 | 158 (79) | S2 |  | climbed to the model's edge (infinite energy) after 786 steps, from 49 barriers above A | 2 |
| truss (2) | min-mode climb (L-BFGS) | 0.001 | -soft | success | 381 | 72 (36) | T | S2, S1 |  | 2 |
| truss (2) | min-mode climb (L-BFGS) | 0.001 | rand1 | fail: physical | 952 | 174 (87) | unnamed point of index 0 (E inf) |  | climbed to the model's edge (infinite energy) after 865 steps, from 50 barriers above A | 2 |
| truss (2) | min-mode climb (L-BFGS) | 0.01 | +soft | fail: physical | 140 | 26 (13) | T | S2, S1 | climbed to the model's edge (infinite energy) after 127 steps, from 48 barriers above A | 2 |
| truss (2) | min-mode climb (L-BFGS) | 0.01 | -soft | success | 127 | 26 (13) | T | S2, S1 |  | 2 |
| truss (2) | min-mode climb (L-BFGS) | 0.01 | rand1 | fail: physical | 99 | 18 (9) | unnamed point of index 0 (E inf) |  | climbed to the model's edge (infinite energy) after 90 steps, from 51 barriers above A | 2 |
| truss (2) | min-mode climb, explicit | 0.01 | +soft | fail: physical | 80 | 158 (79) | unnamed point of index 0 (E inf) |  | climbed to infinite energy (the model's edge) after 79 steps, 0.75 D from A; curvature along the mode positive at every refresh | 0 |
| truss (2) | min-mode climb, explicit | 0.01 | -soft | success | 164 | 328 (164) | T | S2, S1 |  | 0 |
| truss (2) | min-mode climb, explicit | 0.01 | rand1 | fail: physical | 80 | 158 (79) | unnamed point of index 0 (E inf) |  | climbed to infinite energy (the model's edge) after 79 steps, 0.75 D from A; curvature along the mode positive at every refresh | 0 |
| truss (2) | gentlest ascent | 0.1 | +soft | fail: physical | 171 | 171 | unnamed point of index 0 (E inf) |  | climbed to infinite energy (the model's edge) after 170 steps, 0.77 D from A; curvature along the mode negative at some refresh | 0 |
| truss (2) | gentlest ascent | 0.1 | -soft | success | 957 | 957 | T | S2, S1 |  | 0 |
| truss (2) | gentlest ascent | 0.1 | rand1 | fail: physical | 131 | 131 | unnamed point of index 0 (E inf) |  | climbed to infinite energy (the model's edge) after 130 steps, 0.78 D from A; curvature along the mode negative at some refresh | 0 |
| truss (2) | gentlest ascent | 0.3 | +soft | fail: physical | 70 | 70 | unnamed point of index 0 (E inf) |  | climbed to infinite energy (the model's edge) after 69 steps, 0.77 D from A; curvature along the mode negative at some refresh | 0 |
| truss (2) | gentlest ascent | 0.3 | -soft | success | 318 | 318 | T | S2, S1 |  | 0 |
| truss (2) | gentlest ascent | 0.3 | rand1 | fail: physical | 56 | 56 | unnamed point of index 0 (E inf) |  | climbed to infinite energy (the model's edge) after 55 steps, 0.77 D from A; curvature along the mode negative at some refresh | 0 |
| beam (980) | BITSS | 0.2 | 0 | fail: numerical | 200002 | 0 | T | S2, S1 | budget cap reached; after 22 rounds the images are 1.24 apart (d0 155.4); the finish from its last point reaches T | 24 |
| beam (980) | BITSS | 0.2 | 1 | fail: numerical | 200003 | 0 | T | S2, S1 | budget cap reached; after 23 rounds the images are 0.987 apart (d0 156); the finish from its last point reaches T | 22 |
| beam (980) | BITSS | 0.2 | 2 | fail: numerical | 200002 | 0 | T | S2, S1 | budget cap reached; after 22 rounds the images are 1.23 apart (d0 155.2); the finish from its last point reaches T | 22 |
| beam (980) | BITSS | 0.5 | 0 | success | 77739 | 0 | T | S2, S1 |  | 11 |
| beam (980) | BITSS | 0.5 | 1 | fail: physical | 187156 | 0 | S1 |  | no barrier left between the images from round 4 (E_B 1.1e-14) while they were 9.74 apart (0.063 D): both images in one basin; image energies 0.0114642 and 0.0114642; target distance below 1e-6 d0 before the midpoint gradient met eps; the finish from its last point reaches S1 | 28 |
| beam (980) | BITSS | 0.5 | 2 | success | 80866 | 0 | T_mirror | S1, S2 |  | 13 |
| beam (980) | NEB, climbing image | 13 | 0 | fail: numerical | 199991 | 0 | nearly straight state (index 3) |  | budget cap reached; largest force 3.66e-05 (eps 5.88e-08); the climb never started; the finish from its last point reaches nearly straight state (index 3) | 13 |
| beam (980) | NEB, climbing image | 13 | 1 | fail: numerical | 199991 | 0 | nearly straight state (index 3) |  | budget cap reached; largest force 3.32e-04 (eps 5.88e-08); the climb never started; the finish from its last point reaches nearly straight state (index 3) | 9 |
| beam (980) | NEB, climbing image | 13 | 2 | fail: numerical | 199991 | 0 | nearly straight state (index 3) |  | budget cap reached; largest force 2.75e-04 (eps 5.88e-08); the climb never started; the finish from its last point reaches nearly straight state (index 3) | 9 |
| beam (980) | NEB, climbing image | 7 | 0 | fail: numerical | 200000 | 0 | nearly straight state (index 3) |  | budget cap reached; largest force 3.26e-05 (eps 5.88e-08); the climb never started; the finish from its last point reaches nearly straight state (index 3) | 9 |
| beam (980) | NEB, climbing image | 7 | 1 | fail: numerical | 200000 | 0 | nearly straight state (index 3) |  | budget cap reached; largest force 1.19e-04 (eps 5.88e-08); the climb never started; the finish from its last point reaches nearly straight state (index 3) | 10 |
| beam (980) | NEB, climbing image | 7 | 2 | fail: numerical | 200000 | 0 | nearly straight state (index 3) |  | budget cap reached; largest force 9.40e-05 (eps 5.88e-08); the climb never started; the finish from its last point reaches nearly straight state (index 3) | 10 |
| beam (980) | string (L-BFGS) | 13 | 0 | fail: numerical | 199994 | 0 | nearly straight state (index 3) |  | budget cap reached; perpendicular gradient 1.74e-04 (eps 5.88e-08); the finish from its last point reaches nearly straight state (index 3) | 39 |
| beam (980) | string (L-BFGS) | 13 | 1 | fail: numerical | 199996 | 0 | nearly straight state (index 3) |  | budget cap reached; perpendicular gradient 3.83e-04 (eps 5.88e-08); the finish from its last point reaches nearly straight state (index 3) | 23 |
| beam (980) | string (L-BFGS) | 13 | 2 | fail: numerical | 199990 | 0 | nearly straight state (index 3) |  | budget cap reached; perpendicular gradient 2.77e-04 (eps 5.88e-08); the finish from its last point reaches nearly straight state (index 3) | 23 |
| beam (980) | string (L-BFGS) | 7 | 0 | fail: numerical | 199997 | 0 | nearly straight state (index 3) |  | budget cap reached; perpendicular gradient 9.10e-05 (eps 5.88e-08); the finish from its last point reaches nearly straight state (index 3) | 36 |
| beam (980) | string (L-BFGS) | 7 | 1 | fail: numerical | 199998 | 0 | nearly straight state (index 3) |  | budget cap reached; perpendicular gradient 3.09e-04 (eps 5.88e-08); the finish from its last point reaches nearly straight state (index 3) | 24 |
| beam (980) | string (L-BFGS) | 7 | 2 | fail: numerical | 199999 | 0 | an index-2 point with Sigma's energy (Sigma's half-turn image) |  | budget cap reached; perpendicular gradient 2.11e-04 (eps 5.88e-08); the finish from its last point reaches an index-2 point with Sigma's energy (Sigma's half-turn image) | 24 |
| beam (980) | string, forward Euler | 13 | 0 | fail: numerical | 199991 | 0 | nearly straight state (index 3) |  | budget cap reached; the finish from its last point reaches nearly straight state (index 3) | 12 |
| beam (980) | string, forward Euler | 13 | 1 | fail: numerical | 199991 | 0 | nearly straight state (index 3) |  | budget cap reached; the finish from its last point reaches nearly straight state (index 3) | 8 |
| beam (980) | string, forward Euler | 13 | 2 | fail: numerical | 199991 | 0 | an index-2 point with Sigma's energy (Sigma's half-turn image) |  | budget cap reached; the finish from its last point reaches an index-2 point with Sigma's energy (Sigma's half-turn image) | 8 |
| beam (980) | min-mode climb (L-BFGS) | 0.001 | +soft | success | 19709 | 32274 (1793) | T_mirror | S2, S1 |  | 16 |
| beam (980) | min-mode climb (L-BFGS) | 0.001 | -soft | success | 16836 | 27576 (1532) | T | S1, S2 |  | 13 |
| beam (980) | min-mode climb (L-BFGS) | 0.001 | rand1 | success | 21105 | 34560 (1920) | T_mirror | S2, S1 |  | 15 |
| beam (980) | min-mode climb (L-BFGS) | 0.01 | +soft | success | 10637 | 17424 (968) | T_mirror | S1, S2 |  | 10 |
| beam (980) | min-mode climb (L-BFGS) | 0.01 | -soft | success | 17773 | 29106 (1617) | T | S1, S2 |  | 14 |
| beam (980) | min-mode climb (L-BFGS) | 0.01 | rand1 | success | 21397 | 35046 (1947) | T_mirror | S2, S1 |  | 16 |
| beam (980) | min-mode climb, explicit | 0.01 | +soft | fail: numerical | 11112 | 200016 (11112) | None |  | budget cap reached; gradient 3.92e-05 at E - E_A = 0.00775; the finish from its last point does not converge | 60 |
| beam (980) | min-mode climb, explicit | 0.01 | -soft | fail: numerical | 11112 | 200016 (11112) | None |  | budget cap reached; gradient 3.80e-05 at E - E_A = 0.0075; the finish from its last point does not converge | 60 |
| beam (980) | min-mode climb, explicit | 0.01 | rand1 | fail: numerical | 11112 | 200016 (11112) | None |  | budget cap reached; gradient 4.73e-05 at E - E_A = 0.00814; the finish from its last point does not converge | 60 |
| beam (980) | gentlest ascent | 0.1 | +soft | fail: numerical | 200000 | 200000 | S1 |  | budget cap reached; gradient 6.78e-07 at E - E_A = 3.79e-06; the finish from its last point reaches S1 | 14 |
| beam (980) | gentlest ascent | 0.1 | -soft | fail: numerical | 200000 | 200000 | S1 |  | budget cap reached; gradient 6.56e-07 at E - E_A = 3.78e-06; the finish from its last point reaches S1 | 15 |
| beam (980) | gentlest ascent | 0.1 | rand1 | fail: numerical | 200000 | 200000 | S1 |  | budget cap reached; gradient 3.59e-05 at E - E_A = 0.000129; the finish from its last point reaches S1 | 15 |
| beam (980) | gentlest ascent | 0.3 | +soft | fail: numerical | 200000 | 200000 | S1 |  | budget cap reached; gradient 6.86e-07 at E - E_A = 3.87e-06; the finish from its last point reaches S1 | 14 |
| beam (980) | gentlest ascent | 0.3 | -soft | fail: numerical | 200000 | 200000 | S1 |  | budget cap reached; gradient 6.63e-07 at E - E_A = 3.86e-06; the finish from its last point reaches S1 | 15 |
| beam (980) | gentlest ascent | 0.3 | rand1 | fail: numerical | 200000 | 200000 | S1 |  | budget cap reached; gradient 2.32e-05 at E - E_A = 0.000112; the finish from its last point reaches S1 | 15 |
| strip (3160) | BITSS | 0.2 | 0 | fail: physical | 200002 | 0 | C |  | the image started at B fell below E(B) in round 2 (10623438.31 < 10623456.83): it left its basin (barrier ratio 11.3); budget cap reached; the finish from its last point reaches C | 419 |
| strip (3160) | BITSS | 0.2 | 1 | fail: physical | 200002 | 0 | C |  | the image started at B fell below E(B) in round 2 (10623437.08 < 10623456.83): it left its basin (barrier ratio 11.3); budget cap reached; the finish from its last point reaches C | 357 |
| strip (3160) | BITSS | 0.2 | 2 | fail: physical | 200000 | 0 | C |  | the image started at B fell below E(B) in round 2 (10623448.48 < 10623456.83): it left its basin (barrier ratio 11.3); budget cap reached; the finish from its last point reaches C | 355 |
| strip (3160) | BITSS | 0.5 | 0 | fail: physical | 200003 | 0 | C |  | the image started at B fell below E(B) in round 1 (10623362.17 < 10623456.83): it left its basin (barrier ratio 11.3); budget cap reached; the finish from its last point reaches C | 405 |
| strip (3160) | BITSS | 0.5 | 1 | fail: physical | 200003 | 0 | C |  | the image started at B fell below E(B) in round 1 (10623346.87 < 10623456.83): it left its basin (barrier ratio 11.3); budget cap reached; the finish from its last point reaches C | 355 |
| strip (3160) | BITSS | 0.5 | 2 | fail: physical | 200001 | 0 | C |  | the image started at B fell below E(B) in round 1 (10623358.02 < 10623456.83): it left its basin (barrier ratio 11.3); budget cap reached; the finish from its last point reaches C | 355 |
| strip (3160) | NEB, climbing image | 13 | 0 | fail: numerical | 199991 | 0 | None |  | budget cap reached; largest force 1.27e+02 (eps 3.30e-04); the climb never started; the finish from its last point does not converge | 389 |
| strip (3160) | NEB, climbing image | 13 | 1 | fail: numerical | 199991 | 0 | None |  | budget cap reached; largest force 5.17e+01 (eps 3.30e-04); the climb never started; the finish from its last point does not converge | 342 |
| strip (3160) | NEB, climbing image | 13 | 2 | fail: numerical | 199991 | 0 | None |  | budget cap reached; largest force 3.03e+02 (eps 3.30e-04); the climb never started; the finish from its last point does not converge | 339 |
| strip (3160) | NEB, climbing image | 7 | 0 | fail: numerical | 200000 | 0 | None |  | budget cap reached; largest force 3.90e+01 (eps 3.30e-04); the climb never started; the finish from its last point does not converge | 322 |
| strip (3160) | NEB, climbing image | 7 | 1 | fail: numerical | 200000 | 0 | None |  | budget cap reached; largest force 2.61e+01 (eps 3.30e-04); the climb never started; the finish from its last point does not converge | 317 |
| strip (3160) | NEB, climbing image | 7 | 2 | fail: numerical | 200000 | 0 | None |  | budget cap reached; largest force 3.71e+01 (eps 3.30e-04); the climb never started; the finish from its last point does not converge | 315 |
| strip (3160) | string (L-BFGS) | 13 | 0 | fail: numerical | 199998 | 0 | None |  | budget cap reached; perpendicular gradient 1.01e+02 (eps 3.30e-04); the finish from its last point does not converge | 542 |
| strip (3160) | string (L-BFGS) | 13 | 1 | fail: numerical | 199991 | 0 | None |  | budget cap reached; perpendicular gradient 2.04e+02 (eps 3.30e-04); the finish from its last point does not converge | 474 |
| strip (3160) | string (L-BFGS) | 13 | 2 | fail: numerical | 199994 | 0 | None |  | budget cap reached; perpendicular gradient 2.53e+02 (eps 3.30e-04); the finish from its last point does not converge | 542 |
| strip (3160) | string (L-BFGS) | 7 | 0 | fail: numerical | 199996 | 0 | None |  | budget cap reached; perpendicular gradient 5.23e+01 (eps 3.30e-04); the finish from its last point does not converge | 407 |
| strip (3160) | string (L-BFGS) | 7 | 1 | fail: numerical | 199997 | 0 | None |  | budget cap reached; perpendicular gradient 4.23e+01 (eps 3.30e-04); the finish from its last point does not converge | 386 |
| strip (3160) | string (L-BFGS) | 7 | 2 | fail: numerical | 199998 | 0 | None |  | budget cap reached; perpendicular gradient 1.03e+02 (eps 3.30e-04); the finish from its last point does not converge | 390 |
| strip (3160) | string, forward Euler | 13 | 0 | fail: numerical | 199991 | 0 | None |  | budget cap reached; the finish from its last point does not converge | 351 |
| strip (3160) | string, forward Euler | 13 | 1 | fail: numerical | 199991 | 0 | None |  | budget cap reached; the finish from its last point does not converge | 337 |
| strip (3160) | string, forward Euler | 13 | 2 | fail: numerical | 199991 | 0 | None |  | budget cap reached; the finish from its last point does not converge | 409 |
| strip (3160) | min-mode climb (L-BFGS) | 0.001 | +soft | fail: numerical | 99990 | 200002 (9091) | C |  | budget cap reached; gradient 2.89e+01 at E - E_A = 9.08; the finish from its last point reaches C | 1328 |
| strip (3160) | min-mode climb (L-BFGS) | 0.001 | -soft | fail: numerical | 99990 | 200002 (9091) | C |  | budget cap reached; gradient 2.41e+01 at E - E_A = 10.1; the finish from its last point reaches C | 1216 |
| strip (3160) | min-mode climb (L-BFGS) | 0.001 | rand1 | fail: numerical | 99990 | 200002 (9091) | C |  | budget cap reached; gradient 1.99e+01 at E - E_A = 8.66; the finish from its last point reaches C | 1600 |
| strip (3160) | min-mode climb (L-BFGS) | 0.01 | +soft | fail: numerical | 2 | 22 (1) | None |  | unchecked steps raised the energy by 11051 barriers within 1 step (from E - E_A = 0.00 barriers at step 0 to 11051 at step 1; largest gradient nan -> 1.6e+06), 0.01 D from A | 7 |
| strip (3160) | min-mode climb (L-BFGS) | 0.01 | -soft | fail: numerical | 2 | 22 (1) | None |  | unchecked steps raised the energy by 11051 barriers within 1 step (from E - E_A = 0.00 barriers at step 0 to 11051 at step 1; largest gradient nan -> 1.6e+06), 0.01 D from A | 6 |
| strip (3160) | min-mode climb (L-BFGS) | 0.01 | rand1 | fail: numerical | 2 | 22 (1) | C |  | an unchecked step reached infinite energy (an inverted element or the model's edge) from 0.012 barriers above A, after 1 steps | 7 |
| strip (3160) | min-mode climb, explicit | 0.01 | +soft | fail: physical | 170 | 3718 (169) | None |  | climbed to the energy cap (E_A + 100 barriers) after 169 steps, 1.50 D from A; curvature along the mode positive at every refresh | 25 |
| strip (3160) | min-mode climb, explicit | 0.01 | -soft | fail: physical | 170 | 3718 (169) | None |  | climbed to the energy cap (E_A + 100 barriers) after 169 steps, 1.50 D from A; curvature along the mode positive at every refresh | 23 |
| strip (3160) | min-mode climb, explicit | 0.01 | rand1 | fail: numerical | 9091 | 200002 (9091) | None |  | budget cap reached; gradient 5.13e+01 at E - E_A = 3.73e+04; the finish from its last point does not converge | 1290 |
| strip (3160) | gentlest ascent | 0.1 | +soft | fail: numerical | 200000 | 200000 | C |  | budget cap reached; gradient 6.11e-03 at E - E_A = 0.0661; the finish from its last point reaches C | 728 |
| strip (3160) | gentlest ascent | 0.1 | -soft | fail: numerical | 200000 | 200000 | C |  | budget cap reached; gradient 6.11e-03 at E - E_A = 0.0661; the finish from its last point reaches C | 724 |
| strip (3160) | gentlest ascent | 0.1 | rand1 | fail: numerical | 200000 | 200000 | C |  | budget cap reached; gradient 1.23e+00 at E - E_A = 16.7; the finish from its last point reaches C | 728 |
| strip (3160) | gentlest ascent | 0.3 | +soft | fail: numerical | 200000 | 200000 | C |  | budget cap reached; gradient 3.41e-03 at E - E_A = 0.0661; the finish from its last point reaches C | 734 |
| strip (3160) | gentlest ascent | 0.3 | -soft | fail: numerical | 200000 | 200000 | C |  | budget cap reached; gradient 3.41e-03 at E - E_A = 0.0661; the finish from its last point reaches C | 727 |
| strip (3160) | gentlest ascent | 0.3 | rand1 | fail: numerical | 200000 | 200000 | C |  | budget cap reached; gradient 9.88e-01 at E - E_A = 14.3; the finish from its last point reaches C | 747 |
| cylinder (32,400) | BITSS | 0.2 | 0 | fail: numerical | 200002 | 0 | TS | unbuckled, dimple | budget cap reached; after 18 rounds the images are 0.641 apart (d0 33.31); the finish from its last point reaches TS | 37 |
| cylinder (32,400) | BITSS | 0.2 | 1 | fail: numerical | 200002 | 0 | TS | unbuckled, dimple | budget cap reached; after 18 rounds the images are 0.652 apart (d0 33.35); the finish from its last point reaches TS | 37 |
| cylinder (32,400) | BITSS | 0.2 | 2 | fail: numerical | 200001 | 0 | TS | unbuckled, dimple | budget cap reached; after 17 rounds the images are 0.816 apart (d0 33.03); the finish from its last point reaches TS | 36 |
| cylinder (32,400) | BITSS | 0.5 | 0 | fail: physical | 200001 | 0 | dimple |  | the image started at A fell below E(A) in round 2 (10.94651008 < 11.09515422): it left its basin (barrier ratio 7.8); budget cap reached; the finish from its last point reaches dimple | 44 |
| cylinder (32,400) | BITSS | 0.5 | 1 | fail: physical | 200001 | 0 | dimple |  | the image started at A fell below E(A) in round 2 (10.94068501 < 11.09515422): it left its basin (barrier ratio 7.8); budget cap reached; the finish from its last point reaches dimple | 37 |
| cylinder (32,400) | BITSS | 0.5 | 2 | fail: physical | 200003 | 0 | dimple |  | the image started at A fell below E(A) in round 2 (10.94618461 < 11.09515422): it left its basin (barrier ratio 7.8); budget cap reached; the finish from its last point reaches dimple | 36 |
| cylinder (32,400) | NEB, climbing image | 13 | 0 | fail: numerical | 199991 | 0 | None |  | budget cap reached; largest force 3.23e-02 (eps 7.43e-07); the climb never started; the finish from its last point does not converge | 19 |
| cylinder (32,400) | NEB, climbing image | 13 | 1 | fail: numerical | 199991 | 0 | dimple |  | budget cap reached; largest force 1.38e-02 (eps 7.43e-07); the climb never started; the finish from its last point reaches dimple | 17 |
| cylinder (32,400) | NEB, climbing image | 13 | 2 | fail: numerical | 199991 | 0 | None |  | budget cap reached; largest force 1.71e-02 (eps 7.43e-07); the climb never started; the finish from its last point does not converge | 16 |
| cylinder (32,400) | NEB, climbing image | 7 | 0 | fail: numerical | 200000 | 0 | unbuckled |  | budget cap reached; largest force 3.38e-02 (eps 7.43e-07); the climb never started; the finish from its last point reaches unbuckled | 20 |
| cylinder (32,400) | NEB, climbing image | 7 | 1 | fail: numerical | 200000 | 0 | unbuckled |  | budget cap reached; largest force 3.23e-03 (eps 7.43e-07); the climb never started; the finish from its last point reaches unbuckled | 18 |
| cylinder (32,400) | NEB, climbing image | 7 | 2 | fail: numerical | 200000 | 0 | None |  | budget cap reached; largest force 6.34e-03 (eps 7.43e-07); the climb never started; the finish from its last point does not converge | 18 |
| cylinder (32,400) | string (L-BFGS) | 13 | 0 | fail: numerical | 199994 | 0 | unbuckled |  | budget cap reached; perpendicular gradient 2.93e-03 (eps 7.43e-07); the finish from its last point reaches unbuckled | 38 |
| cylinder (32,400) | string (L-BFGS) | 13 | 1 | fail: numerical | 199993 | 0 | unbuckled |  | budget cap reached; perpendicular gradient 8.58e-03 (eps 7.43e-07); the finish from its last point reaches unbuckled | 38 |
| cylinder (32,400) | string (L-BFGS) | 13 | 2 | fail: numerical | 199990 | 0 | unbuckled |  | budget cap reached; perpendicular gradient 4.77e-03 (eps 7.43e-07); the finish from its last point reaches unbuckled | 34 |
| cylinder (32,400) | string (L-BFGS) | 7 | 0 | fail: numerical | 199996 | 0 | unbuckled |  | budget cap reached; perpendicular gradient 4.07e-04 (eps 7.43e-07); the finish from its last point reaches unbuckled | 46 |
| cylinder (32,400) | string (L-BFGS) | 7 | 1 | fail: numerical | 199997 | 0 | unbuckled |  | budget cap reached; perpendicular gradient 4.62e-04 (eps 7.43e-07); the finish from its last point reaches unbuckled | 43 |
| cylinder (32,400) | string (L-BFGS) | 7 | 2 | fail: numerical | 200000 | 0 | unbuckled |  | budget cap reached; perpendicular gradient 1.26e-03 (eps 7.43e-07); the finish from its last point reaches unbuckled | 37 |
| cylinder (32,400) | string, forward Euler | 13 | 0 | fail: numerical | 199991 | 0 | None |  | budget cap reached; the finish from its last point does not converge | 19 |
| cylinder (32,400) | string, forward Euler | 13 | 1 | fail: numerical | 199991 | 0 | None |  | budget cap reached; the finish from its last point does not converge | 18 |
| cylinder (32,400) | string, forward Euler | 13 | 2 | fail: numerical | 199991 | 0 | None |  | budget cap reached; the finish from its last point does not converge | 18 |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.001 | +soft | fail: physical | 20192 | 88224 (1838) | unnamed point of index 1 (E 10.95021426) | minimum at E 10.93904505, minimum at E 10.94350895 | an index-1 saddle (unnamed point of index 1 (E 10.95021426)) whose sides reach ['minimum at E 10.93904505', 'minimum at E 10.94350895'] | 109 |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.001 | -soft | success | 12887 | 56304 (1173) | unnamed point of index 1 (E 11.11992276) | a copy of the dimple elsewhere on the cylinder (same energy), unbuckled |  | 55 |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.001 | rand1 | success | 13365 | 58368 (1216) | a copy of the TS elsewhere on the cylinder (same energy) | a copy of the dimple elsewhere on the cylinder (same energy), unbuckled |  | 58 |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.01 | +soft | fail: numerical | 79 | 384 (8) | None |  | unchecked steps raised the energy by 738 barriers within 1 step (from E - E_A = 0.45 barriers at step 70 to 738 at step 71; largest gradient 0.011 -> 6.1), 0.11 D from A | 3 |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.01 | -soft | fail: numerical | 79 | 384 (8) | unbuckled |  | unchecked steps raised the energy by 847 barriers within 1 step (from E - E_A = 0.45 barriers at step 70 to 848 at step 71; largest gradient 0.011 -> 6.3), 0.11 D from A | 3 |
| cylinder (32,400) | min-mode climb (L-BFGS) | 0.01 | rand1 | fail: numerical | 508 | 2256 (47) | None |  | unchecked steps raised the energy by 202 barriers within 1 step (from E - E_A = 0.83 barriers at step 460 to 202 at step 461; largest gradient 0.0059 -> 3.7), 0.18 D from A | 5 |
| cylinder (32,400) | min-mode climb, explicit | 0.01 | +soft | fail: numerical | 4166 | 200016 (4167) | unbuckled |  | budget cap reached; gradient 8.24e-04 at E - E_A = 0.802; the finish from its last point reaches unbuckled | 157 |
| cylinder (32,400) | min-mode climb, explicit | 0.01 | -soft | fail: numerical | 4166 | 200016 (4167) | None |  | budget cap reached; gradient 3.30e-03 at E - E_A = 0.805; the finish from its last point does not converge | 161 |
| cylinder (32,400) | min-mode climb, explicit | 0.01 | rand1 | fail: numerical | 4166 | 200016 (4167) | None |  | budget cap reached; gradient 3.33e-03 at E - E_A = 0.797; the finish from its last point does not converge | 158 |
| cylinder (32,400) | gentlest ascent | 0.1 | +soft | fail: numerical | 200000 | 200000 | unbuckled |  | budget cap reached; gradient 2.89e-06 at E - E_A = 1.16e-05; the finish from its last point reaches unbuckled | 37 |
| cylinder (32,400) | gentlest ascent | 0.1 | -soft | fail: numerical | 200000 | 200000 | unbuckled |  | budget cap reached; gradient 2.89e-06 at E - E_A = 1.16e-05; the finish from its last point reaches unbuckled | 35 |
| cylinder (32,400) | gentlest ascent | 0.1 | rand1 | fail: numerical | 200000 | 200000 | unbuckled |  | budget cap reached; gradient 5.77e-06 at E - E_A = 1.76e-05; the finish from its last point reaches unbuckled | 35 |
| cylinder (32,400) | gentlest ascent | 0.3 | +soft | fail: numerical | 200000 | 200000 | unbuckled |  | budget cap reached; gradient 2.97e-06 at E - E_A = 1.23e-05; the finish from its last point reaches unbuckled | 35 |
| cylinder (32,400) | gentlest ascent | 0.3 | -soft | fail: numerical | 200000 | 200000 | unbuckled |  | budget cap reached; gradient 2.97e-06 at E - E_A = 1.23e-05; the finish from its last point reaches unbuckled | 35 |
| cylinder (32,400) | gentlest ascent | 0.3 | rand1 | fail: numerical | 200000 | 200000 | unbuckled |  | budget cap reached; gradient 5.94e-06 at E - E_A = 1.89e-05; the finish from its last point reaches unbuckled | 35 |
