# A dome that is filled slowly and jumps suddenly

**The device.** Gorissen and co-workers (Science Robotics, 2020) built a small rubber toy from two domes: a soft
outer balloon and a stiffer inner dome, joined at the rim. Liquid or air is pumped slowly into the space between
them. For a while nothing dramatic happens: the inner dome is pressed down a little more with every millilitre.
Then, at one particular amount of liquid, the inner dome flips inside out and, in their experiments, the toy
jumps (their Fig. 2C, p. 3), like a toy popper.

![what is simulated](setup.png)

What is simulated: one inner dome as a rubber shell with a ring at its rim, resting on a roller at its edge, with
liquid pumped onto its outer side at a controlled volume (the drawing is to scale).

![computed shapes](snapshots.png)

The computed shapes while the dome is filled slowly: pressed down (1, 2), the last upright shape (3), the shape it
must pass through to flip at a fixed amount of liquid (4), and the flipped dome (5, 6).

**The picture.** We follow one inner dome (a spherical cap whose thickness is its radius divided by 8.5, free to
turn at its rim). For a fixed amount of liquid, the curve on the left shows the elastic energy of the dome against
how far its top region (the part within 20 degrees of the top) has been pushed down, on average. A valley is a shape
the dome can rest in; a hill between two valleys is the extra energy needed to change shape (the barrier); its top
is the *transition state*. We first held only the very top point. That is too weak a handle on a solid: with finer
meshes the curve then folds over near the transition state, and its highest point lies about 7 % above the true
barrier (`studies/probe_mesh.py`). Holding the whole top region does not have this problem. This example computes only these
static energies, and only among shapes that stay round about the axis: the paper's 3D simulations show some designs
deforming unevenly (their Figs. S12 and S16), and an uneven route, if one exists, could have a lower hill.

![energy at a fixed amount of liquid](landscape.png)

- With little liquid (lightest curve) there are two valleys: the dome pressed down but still upright (right), and
  the dome flipped (left). The dome stays upright: a hill lies in between.
- Adding liquid tilts the picture. The upright valley becomes shallower and its hill lower (right panel: the
  barrier out of the upright shape falls to zero).
- At the *limit volume* the upright valley disappears (darkest curve). Among round shapes the dome then has none
  left near where it is, and the only valley is the flipped one. The paper takes the energy drop at that moment as
  the energy available for the jump (its mass-spring model, p. 4).

**Why slow filling gives a fast jump.** The paper's explanation (p. 5): "Because the instability occurs at constant
volume and does not involve transfer of fluid, the release of energy is extremely fast". What this example shows is
the static part of that statement: both shapes exist at the same amount of liquid, so the flip needs no liquid to
enter or leave. How fast the flip is, it does not compute. How high the toy jumps is estimated only with the paper's own
mass-spring model, fed with the paper's printed energy and pole travel and with masses and a starting height worked
out from the paper's drawings: about 39 mm (between 37 and 44) for the design that jumps 42.9 mm in the experiment, and
about 300 mm (between 250 and 350) for the best design, which jumped 283 mm. It also shows that under a fixed *pressure* (a gas
bottle) instead of a fixed amount of liquid, the dome would lose its footing much earlier, at the highest pressure:
the orange stretch of the pressure curve in `pressure_volume.png` is stable only when the amount of liquid is held.

**Try it** (each run takes between a few seconds and about a minute):

- `python run.py --eta 6 --plot` makes the dome thicker (radius six times the thickness). The figure then shows a
  single valley at each amount of liquid drawn: the dome is pushed through smoothly and nothing snaps.
- `python run.py --eta 10 --plot` makes it thinner: the snap releases about 60 % more energy than at the default
  thickness (8.5).
- `python run.py --base clamped --plot` clamps the rim instead of letting it turn: the snap becomes tiny, a few
  hundred times less energy (1/290 with the default mesh of 4 elements through the thickness; between 1/220 and
  1/190 on the finest meshes run).
- `python run.py --volume 0.75 --plot` draws the shapes at another amount of liquid (in units of the radius cubed).

Words used: *barrier*, the extra energy needed to get from one shape to another; *transition state*, the shape at
the top of that barrier; *limit volume*, the amount of liquid at which the upright shape stops existing.
