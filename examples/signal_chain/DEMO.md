# A signal that runs through rubber, and a one-way valve for it

Think of a row of dominoes that can be set up again. Each "domino" is a pair of thin rubber beams holding a small
metal mass, with two resting shapes; one stores a little extra elastic energy, like a domino on end. Neighbours are
joined by soft springs. Push the first unit over and each pulls the next over in turn: a switching front runs along
the chain at a steady speed, although rubber smothers ordinary vibrations within a few units. Raney and colleagues 3D
printed such chains (*PNAS* 2016). A soft part joined to a stiff part makes a one-way valve: a front from the soft
side stops at the junction, a front from the stiff side passes.

![setup](setup.png)

**The problem.** One unit (a) is two rubber beams, 7 mm long and 0.39 mm thick, clamped to the frame and to a
0.42 g mass between them. Pushing the frame 1.5 mm closer (to d = 17.5 mm) gives the unit two resting positions, at
x = 0 and x = 6.1 mm (b). Units are joined by springs (c); the valve joins 25 units with soft springs to 25 with stiff
ones (d).

![snapshots](snapshots.png)

**What the simulation shows.** Top: the computed shapes of one unit in its two resting positions and at the tipping
point between them. Middle: the front running along a chain of soft springs (1 to 6, 60 ms apart). Bottom: the
valve: a front from the soft side stops at the junction (b), one from the stiff side passes (d); the curves at the
right mark the same moments.

![demo](demo.png)

**What the picture shows.** An *energy landscape* is the stored elastic energy of the chain as a function of its
shape. Valleys are shapes that stay put; a hill between valleys is a barrier, and its lowest crossing point is the
*transition state*. One millijoule (mJ) is about the energy needed to lift a paper clip (1 g) by 10 cm. The left
panel, from the paper's own model, follows the stored energy as the front moves; read each curve left to right, in
the direction of travel: going down means energy is released.

- Far from the junction the energy only goes down, by the energy one unit releases (0.085 mJ) per unit: once a front
  exists there is nothing to climb. Each unit loses that energy to the rubber's friction while it switches, so the
  front neither speeds up nor dies out.
- Starting a front needs a push over a small hill (0.42 mJ). Moving the first unit over and letting it go is not
  enough; it has to be held there while its neighbours follow.
- From soft to stiff (blue), the front meets a hill of 1.44 mJ just past the junction: a front in the stiff part
  stores more energy than one in the soft part. With the rubber's friction, the front arrives with only about 0.16 mJ
  to spare (stored plus motion, two units before the valley), so it stops in the valley before the hill (middle
  panel). From stiff to soft (orange), the energy only goes down, and the front passes (right panel). The valve works
  because the hill exists in one direction only.
- With far less friction (a sixteenth of the rubber's, or less) the front brings more than enough energy and still
  stops: crossing needs about 20 stiff units to move together, while the front's energy stays in the soft part
  behind it.

**Try it** (in `examples/signal_chain/`, a few seconds each):

1. `python run.py --set k=10` — springs of 10 N/m instead of 80: the front never starts. Below about 15 N/m each
   unit's own barrier holds it; the landscape has a valley at every front position.
2. `python run.py --set k=500` — stiffer springs: a faster front (326 units per second instead of 125) spread over
   more units (8.2 instead of 3.2).
3. `python run.py --set gamma=0.02` — four times less friction: a faster front (296 units per second) that reaches
   the junction with 0.50 mJ to spare, still less than the 1.44 mJ hill, so the valve still blocks it.

Speeds come from the model, which at the paper's settings runs 12 % slower than the authors' simulation. Details,
checks against the paper and the methods used: [README.md](README.md).
