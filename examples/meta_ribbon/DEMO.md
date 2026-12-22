# A ring that folds smoothly or snaps

**The structure.** Huang and co-workers (Matter, 2024) folded closed loops of thin elastic ribbon in two ways.
Corners cut into the ribbon's own plane (kinks) make the loop fold gradually as the corners sharpen. Folds across
the ribbon (creases) make it snap: past a certain crease angle the open loop suddenly collapses into a compact,
three-layer star. With both kinds of fold at each corner, the order in which the two angles are changed decides
whether the loop folds smoothly or snaps.

![how the ring is modelled](setup.png)

*How the ring is modelled: a flat strip (with corners for kinks, or a flat ring with eight crease lines) whose ends
are joined; the strip, 1/100 of its length wide, is a mesh of small triangles; a crease is a fold line given a fixed
angle.*

![computed shapes](snapshots.png)

*The computed shapes, each with its fold angle, its elastic energy and whether it is stable (index 0) or balanced
on a hill (index 1, grey), and where it lies on the energy curves.*

**The picture.** We computed a ring with eight creases as a thin shell, at every crease angle, and looked for all
the shapes in which it can rest, not only the one it happens to reach.

![the creased ring and its energy](demo.png)

- Each solid line is a family of resting shapes followed as the crease angle grows: blue, the open loop; red, the
  folded star. The ring rests at the bottom of a valley of the energy, and each point of a solid line is one valley.
- The dashed line is the top of the hill between the two valleys, the shape the ring must pass through to change
  from one to the other (the *transition state*). Its height above a valley is the *barrier*: the extra energy
  needed to change shape.
- For this strip (1/100 of its length wide), both shapes can rest between 23 and 116 degrees (grey band); for a strip
  half as wide the interval is 28 to 114 degrees, closer to the paper's rod. The barrier out of the open loop shrinks
  as the angle grows and
  vanishes at the upper end, where the open loop's valley disappears: the ring snaps into the star. The paper raised
  the angle and saw this snap (near 110 degrees in its rod model). Lowering the angle again, the star stays until its
  own valley disappears at the lower end and only then snaps back open; the paper's runs only raise the angle, but
  its diagram in the supplement shows the star stable down to about 30 degrees.
- With kinks instead of creases there is one family of resting shapes at every angle: the loop bends into a dome,
  flattens into an octagon at 45 degrees, and then a saddle (a shape like a riding saddle, two edges up and two down)
  deepens without a jump towards the star at 135 degrees. The saddle can rest in several orientations round the
  ring, separated by small hills; the paper switched between them by pushing two sides. How high these hills are is
  not settled in this model: it depends on a numerical detail of the strip's edges. With six creases instead of eight
  the family that was followed has no end: no snap, as the paper found.

**Try it** (from the stored results; each takes a few seconds):

- `python run.py --phi 70` prints the two valleys and the hill at a crease angle of 70 degrees. Near 76 degrees the
  two valleys are equally deep; below it the open loop is the deeper one, above it the star.
- `python run.py --phi 112` shows the barrier out of the open loop almost gone, just before the snap.
- `python run.py --creases 6` shows the ring with six creases: one family of shapes, no hill, no snap.
- `python run.py --cut psi60` and `python run.py --cut psi120` show the ring with both kinks and creases (the
  paper's meta-ribbon) as the crease angle is raised: with kinks of 60 degrees it snaps (near 99 degrees), with
  kinks of 120 degrees it folds smoothly. It is the size of the kinks set first that decides.

Words used: *stable* (resting at the bottom of a valley); *unstable* (balanced on a hill); *transition state*, the
top of the lowest hill between two valleys; *barrier*, its height above a valley.
