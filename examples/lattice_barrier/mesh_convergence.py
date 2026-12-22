"""Report topology and ligament-edge sizes of the mirror-symmetric mesh family."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from reconfig.models.holey_lattice import A, R, HoleyLattice

HERE = Path(__file__).resolve().parent


def ligament_midpoints():
    points = []
    for y in (-A, 0.0, A):
        points += [[-1.5 * A, y], [-0.5 * A, y], [0.5 * A, y], [1.5 * A, y]]
    for x in (-2 * A, -A, 0.0, A, 2 * A):
        points += [[x, -0.5 * A], [x, 0.5 * A]]
    return np.unique(np.asarray(points), axis=0)


def inspect(local_size, coarse_size=2.0):
    t0 = time.time()
    model = HoleyLattice(coarse_size, symmetric_mesh=True, local_size=local_size)
    mesh = model.mesh
    tree = cKDTree(mesh.X0)
    reflected = mesh.X0 * np.array([-1.0, 1.0])
    reflection_error = float(tree.query(reflected)[0].max())
    edge_maxima, edge_medians, nearest_distance = [], [], []
    for point in ligament_midpoints():
        distance, node = tree.query(point)
        triangles = mesh.triangles[np.any(mesh.triangles == node, axis=1)]
        pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        lengths = np.linalg.norm(mesh.X0[pairs[:, 0]] - mesh.X0[pairs[:, 1]], axis=1)
        edge_maxima.append(float(lengths.max()))
        edge_medians.append(float(np.median(lengths)))
        nearest_distance.append(float(distance))
    full_area = (4 * A) ** 2
    exact_area = full_area - 12 * np.pi * R ** 2
    return dict(local_size=local_size, coarse_size=coarse_size, n_nodes=mesh.n_nodes,
                n_free=model.n_free, n_triangles=len(mesh.triangles), area_mm2=float(mesh.area.sum()),
                area_excess_mm2=float(mesh.area.sum() - exact_area),
                max_reflection_error_mm=reflection_error,
                ligament_points=len(edge_maxima),
                ligament_nearest_node_max_distance_mm=max(nearest_distance),
                ligament_incident_edge_max_mm=max(edge_maxima),
                ligament_incident_edge_max_range_mm=[min(edge_maxima), max(edge_maxima)],
                ligament_incident_edge_median_range_mm=[min(edge_medians), max(edge_medians)],
                positive_min_reference_area_mm2=float(mesh.area.min()), seconds=time.time() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-sizes", nargs="+", type=float, default=(0.8, 0.5, 0.3))
    parser.add_argument("--coarse-size", type=float, default=2.0)
    parser.add_argument("--tag", default="family")
    args = parser.parse_args()
    rows = []
    for size in args.local_sizes:
        row = inspect(size, args.coarse_size)
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    output = HERE / "results" / f"mesh_{args.tag}.json"
    output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
