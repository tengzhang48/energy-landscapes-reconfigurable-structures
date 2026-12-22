"""Reuse check of the fold finder of examples/probing_spherical_shell before building on it: p_max/p_c of Abbasi's dimpled shell
(R/h = 78, delta/h = 0.4, beta0 = 11.7 deg) at N = 200 and 400, against its stored 0.4163 and
0.41684 (examples/probing_spherical_shell/results/pmax_N400.txt), with wall times. Run from the
repository root:

    PYTHONPATH=src python examples/shell_imperfections/reuse_check.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBING_DIR = HERE.parent / "probing_spherical_shell"
sys.path.insert(0, str(PROBING_DIR))

import probing  # noqa: E402  (that example, read-only use)
import run as probing_run  # noqa: E402

lines = []
for N, ref in [(200, 0.4163), (400, 0.41684)]:
    t0 = time.time()
    pm = probing_run.buckling_pressure(probing.make_shell(N))
    dt = time.time() - t0
    line = f"N={N} p_max/p_c={pm:.6f} stored={ref} diff={pm - ref:+.2e} wall={dt:.1f}s"
    print(line, flush=True)
    lines.append(line)
(HERE / "results" / "reuse_check.txt").write_text(
    "# buckling_pressure of probing_spherical_shell rerun on Abbasi's case (reuse check)\n" + "\n".join(lines) + "\n")
