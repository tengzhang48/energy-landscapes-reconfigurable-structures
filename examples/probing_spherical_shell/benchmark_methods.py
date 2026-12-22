"""Compare searches at the same pressure, mesh and preloaded minimum."""
import json
from pathlib import Path

import numpy as np

import dome
import landscape
import probing


def benchmark():
    shell = probing.make_shell(200)
    pressure = 0.34 * dome.p_classic(shell.EB)
    pre = dome.equilibrate(shell, pressure, steps=40)
    tol = dome.gtol_of(shell, pressure)
    counted = dome.Counted(shell)
    saddle, _ = landscape.probe_route_ts(counted, pre, pressure)
    result = {"pressure_ratio": 0.34, "mesh": 200, "probe": {
        "index": dome.stability(shell, saddle["q"], pressure)[0], "calls": counted.counts}}
    ef = []
    for trust in (0.02, 0.003):
        for seed in (1, 2, 3):
            start = dome.random_smooth_start(shell, pre, 0.1 * 3 * np.sqrt(shell.EB), seed)
            search = dome.stationary(shell, start, pressure, "saddle", 10 * tol, trust=trust)
            ef.append({k:search[k] for k in ("converged", "index", "residual", "n_energy",
                                             "n_grad", "n_hess")} | {"seed":seed, "trust":trust,
                      "distance_to_probe":float(np.linalg.norm(search["q"] - saddle["q"]))})
    result["eigenvector_following"] = ef
    past, _, _ = dome.newton_probed(shell, saddle["q"], pressure, shell.pole_z(saddle["q"])-0.02,
                                    gtol=tol)
    inverted = dome.stationary(shell, past, pressure, "min", 30*tol, trust=0.01, max_iter=800)
    if not inverted["converged"] or inverted["index"] != 0:
        raise RuntimeError("Inverted endpoint did not relax to a minimum")
    string = landscape.string_ts(shell, pre, inverted["q"], pressure, diagnostics=True)
    result["string_climb"] = {k:v for k,v in string.items() if k != "q"}
    return result


if __name__ == "__main__":
    report = json.dumps(benchmark(), indent=2)
    (Path(__file__).parent / "results/methods.json").write_text(report + "\n")
    print(report)
