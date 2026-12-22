"""Why the stiff-spring fronts are run in 300 units: in 50 units a front at k = 2100 N/m never becomes steady.

    python examples/signal_chain/chain_length.py      # the paper's V, d = 17.5 mm (about 20 s)

A front started at the held first unit needs room to settle: at k = 2100 N/m it is about 17 units wide and the
start-up transient runs over tens of units. For chains of 50, 100, 200 and 300 units this prints the front speed (a
straight-line fit of the crossing times over the units from 50 % to 83 % of the chain), the rms residual of that
fit, the pulse width (mean, smallest and largest count between 10 % and 90 %), and E/v against DeltaV/(2 gamma),
which holds only for a steady front. The paper's maps use 50 units (Figs. 2, S4, S6, S8); the chain length behind its
simulated maps of speed and width (Fig. 3B, 3C) is not stated.
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import potential as P  # noqa: E402
from chain import K_STIFF  # noqa: E402
from run import front  # noqa: E402


def main():
    pot = P.from_fig3a(17.5)
    rows = {}
    for n in (50, 100, 200, 300):
        units = np.arange(int(0.5 * n), int(0.83 * n))
        f = front(pot, K_STIFF, n, units, 450.0)
        rows[n] = f
        print(f"{n} units (fit over units {units[0] + 1}-{units[-1] + 1}): speed {f['speed']:.1f} units/s, rms residual "
              f"{f['speed_fit_rms_ms']:.3f} ms; width {f['width']:.2f} (count {f['width_min']}-{f['width_max']}); "
              f"E/v / [DeltaV/(2 gamma)] - 1 = {f['E_over_v'] / f['dV_over_2gamma'] - 1:+.2e}", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "chain_length.json").write_text(json.dumps(
        {str(n): {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in f.items()}
         for n, f in rows.items()}, indent=1))


if __name__ == "__main__":
    main()
