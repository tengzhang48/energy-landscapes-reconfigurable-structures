# A thin ball that is emptied slowly and dents suddenly

**The phenomenon.** A capsule is a thin elastic skin around a liquid: a red blood cell, a virus shell, a polymer
microcapsule, a ping-pong ball. Knoche and Kierfeld (Physical Review E, 2011) computed every round-about-the-axis
shape such a ball can take when liquid is drawn out of it. At first it simply shrinks and stays round. Later a
shape with a dent at one pole has less elastic energy than the round one. Yet the round ball does not dent at that
point; it stays round for a while longer. They argued why, but did not compute it.

![what is simulated](setup.png)

What is simulated: the skin of a ball of radius R0, described by its outline from pole to pole (200 short pieces),
with the paper's elastic energy for stretching and bending. The amount of liquid inside is fixed (or, in a second
setting, the pressure). The drawing is to scale.

![computed shapes](snapshots.png)

Computed shapes for a thin skin (thickness about a tenth of the radius): the ball at rest (1); with 5.6 % of its
liquid removed, the round ball (2) and the dented ball (4) have the same energy; between them lies the shape the ball
must pass through to dent (3, a small dent); with more liquid removed the dent deepens (5) until the two poles almost
touch (6, the last computed shape before they do).

**The picture.** On the left of the figure below, the energy along the easiest route from the round ball to the
dented ball, at a fixed amount of liquid. A valley is a shape the ball can rest in; the hill between two valleys is
the extra energy needed to change shape (the barrier); its top is the *transition state*, here a ball with a small
dent. At the volume where both valleys are equally deep, the hill is 3.4 x 10^-4 in units of E H0 R0^2 (E H0 is the
stretching stiffness of the skin), 3.7 % of the energy stored in the shrunken round ball. The middle panel shows how
the hill changes as liquid is removed: the hill out of the round ball shrinks and vanishes only when 8.7 % of the
liquid is gone, where the round shape itself becomes unstable. Over that whole range the ball is stuck in the round
shape unless something pushes it over the hill: this is why it dents later than the energy alone would say. The
right panel holds the pressure instead of the volume: at half the classical buckling pressure the hill is
6.7 x 10^-4 E H0 R0^2, 11 % of the energy in the ball. It falls to zero not at the classical buckling pressure but
where the closed ball first loses stability, 0.7 % beyond it for this skin (3 % beyond it for the thicker skin of
the paper); the classical formula is a thin-shell estimate.

![energy at a fixed amount of liquid](landscape.png)

This example computes only static energies, and only for shapes that stay round about the axis, as the paper does.
A dent that is not centred on the axis could offer a lower hill; that is not tested here.

**Things to try** (from the repository root, `PYTHONPATH=src`; on one core the first two take a few minutes, the
third about 25 minutes):

- `python examples/spherical_capsule/run.py --EB 0.003 --plot`: the same calculation for a skin of intermediate
  thickness (the paper uses 0.001 and 0.01), with the checks of the model but no comparison with the paper; the
  pictures go to `examples/spherical_capsule/results/figures_EB0.003_N200/`. A thicker skin dents at a smaller volume
  (equal energies at V/V0 = 0.944, 0.891 and 0.790 for 0.001, 0.003 and 0.01), and its hill there is a smaller part
  of the stored energy (3.7 %, 2.3 % and 0.47 %). The path panel stays empty, since no path is stored for this
  stiffness. Near the round shape the followed one-dimple branch does not end on it: the run prints its closest approach
  (v = 0.85950, p/p_cb = 0.9919, asphericity 2.2e-02) and that the point where it meets the round shape is not
  determined. The printed index of the two-dimple branch changes over short stretches there; that part is not
  examined here.
- `python examples/spherical_capsule/run.py --volume 0.93 --plot`: also prints the energies of the three shapes and
  the two hills at V/V0 = 0.93 (for the thicker skin only the round shape exists at this volume) and marks the hill
  in the middle panel of the landscape picture (pictures in
  `examples/spherical_capsule/results/figures_paper_N200_v0.93/`); no new path is computed for it, and the left panel
  shows the stored paths. Closer to 0.913 the hill out of the round ball gets smaller, closer to 0.948 the hill out
  of the dented ball does.
- `python examples/spherical_capsule/run.py --N 400 --plot`: a finer outline (400 pieces); the hills change by about
  0.2 % and the volumes in the fifth digit; the pictures go to `examples/spherical_capsule/results/figures_paper_N400/`,
  where the path panel stays empty (paths are stored for 200 pieces only).
