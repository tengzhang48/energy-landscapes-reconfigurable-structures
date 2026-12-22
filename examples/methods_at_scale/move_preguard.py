"""Move the climb and explicit-climb results made before the lowest_mode guard (their counts lack "mode_fallbacks")
to results/runs_before_guard/ and remove their lock files, so that the matrix runs them again.

    python examples/methods_at_scale/move_preguard.py cylinder [beam ...]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src, dst = HERE / "results" / "runs", HERE / "results" / "runs_before_guard"
dst.mkdir(exist_ok=True)
for name in sys.argv[1:]:
    for p in sorted(src.glob(f"{name}__climb*__*.json")):
        r = json.loads(p.read_text())
        if "mode_fallbacks" in r["counts"]:
            continue
        p.rename(dst / p.name)
        lock = p.with_suffix(".lock")
        if lock.exists():
            lock.unlink()
        print("moved", p.name)
