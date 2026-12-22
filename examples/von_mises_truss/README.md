# von Mises truss: two states, one saddle, one path

The smallest structure with everything an energy landscape has: two stable
states, the saddle between them, and a minimum-energy path that is not the
straight line between the states.

Source: G. Wan et al., *J. Mech. Phys. Solids* 183, 105503 (2024), Section 2
and Fig. 1.

```bash
python examples/von_mises_truss/run.py            # paper's parameters, with checks (≈3 s)
python examples/von_mises_truss/run.py --plot     # also writes landscape.png
python examples/von_mises_truss/run.py --h 3.0    # the exercise below
```

## The structure and its energy

Two rigid bars (lengths *l*₁ = 5, *l*₂ = 7) meet at a hinge A = (*x*, *y*).
Their outer ends slide along the *x* axis against linear springs (*k*₁ = 0.1,
*k*₂ = 0.08) and rotate against torsional springs (*k*θ,₁ = 0.1,
*k*θ,₂ = 0.08). With A at (0, *h* = 3.5) every spring is at rest.

- **Energy.** The sum of the four spring energies; `model.py` writes it and
  its gradient in about 20 lines. The two coordinates of A are the unknowns.
- **Valid range.** The bar angles exist only for |*y*| < *l*₁. Outside that
  range the model returns infinite energy, so the methods never step there.

**Units.** The paper prints *k* in N/mm and *k*θ in J/rad, but its energies
are the plain sum of both kinds of term. That is consistent if *k*θ is in
N·mm/rad, which makes energies N·mm (mJ). We leave energies unitless.

## Steps (in `run.py`)

0. **Check the gradient.** The hand-written gradient must match finite
   differences. A wrong gradient is the most common silent error.
1. **Stable states.** Relax from A = (0, *h*) and A = (0, −*h*). This gives
   S1 (stress-free) and S2 (inverted, self-stressed). If both relax to the
   same point, the truss has only one stable state and the script says so.
2. **Saddle.** Two images start at S1 and S2 and climb together. They are
   kept at equal energy and a shrinking distance until they meet (binary-image
   transition state search, with the paper's settings: shrink factor
   *f* = 0.5, α = 10, β = 0.1). A few Newton steps then land exactly on the
   saddle T.
   - **The result is verified.** T must be an index-1 saddle, with exactly
     one downhill direction.
   - **If it fails, the script retries.** If an image slid over the ridge,
     the script says so and retries with a slower shrink (*f* = 0.2, then
     0.05).
3. **Starting path.** Walk downhill from each image to its state and join the
   two walks. This gives the elastic band a starting guess that already
   passes near the saddle.
4. **Minimum-energy path.** Relax a band of 12 images, spring constant 0.1
   (the paper's settings). The highest image climbs to the saddle and agrees
   with step 2.
5. **Compare with a straight path.** Moving A straight from S2 to S1, as an
   indentation would, peaks higher than the saddle.

The paper solved the band with MATLAB's `fsolve`; this code uses FIRE
relaxation. The results agree; the solvers differ.

## Results

| Quantity | This code | Paper |
|---|---|---|
| Energy of S2 | 0.1478 | 0.148 |
| Energy of saddle T | 0.1733 | 0.173 |
| Barrier out of S2, over T | 0.0255 | 0.025 |
| Barrier out of S2, straight path | 0.0317 | 0.032 |

The paper's barrier 0.025 is the difference of its printed energies
(0.173 − 0.148); the unrounded value is 0.0255. `expected.toml` states each
tolerance and why.

![Landscape, minimum-energy path and straight path](landscape.png)

## What to take away

- **States and transitions.** The force-free states are minima, and the
  transition passes over a saddle with exactly one downhill direction.
- **The straight path is legitimate.** Its barrier is exact for that path.
  The minimum-energy path finds a lower route by moving the hinge sideways
  (in *x*) as well as down.
- **Always verify a saddle.** A saddle search can end in the wrong place
  without complaint; classifying the result catches it.

## Exercise: lower the height *h*

Run with `--h 3.0`, then `--h 2.8`.

- **At *h* = 3.0** the inverted state S2 is very shallow: its barrier
  (0.00177) is about 56 times smaller than the barrier out of S1. With
  *f* = 0.5 the image starting in S2 slides over the ridge into S1. The check
  in step 2 catches this, and the retry with *f* = 0.2 finds the saddle.
  Wan et al. (2024) meet the same difficulty in their Fig. 6. There they
  raise α; here shrinking the distance more slowly is what helps.
- **At *h* = 2.8** S2 has met its saddle and vanished. Relaxing from (0, −*h*)
  returns S1, and the truss is no longer bistable. The loss happens between
  *h* = 3.0 and 2.8.
