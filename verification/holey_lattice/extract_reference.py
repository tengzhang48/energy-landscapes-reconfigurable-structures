"""Extract numeric line data from the authors' MATLAB .fig files.

The .fig files are MATLAB MAT files.  This utility deliberately preserves every
plotted line: names, colours, axis titles and NaN-separated segments are often
needed to distinguish finite-element, experiment, and shear-mode branches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def _scalar(value):
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.reshape(-1)[0]
    return value


def _walk(obj, path="", inherited=None, lines=None, axes=None):
    inherited = {} if inherited is None else inherited
    lines = [] if lines is None else lines
    axes = [] if axes is None else axes
    if isinstance(obj, dict):
        obj = {k: _scalar(v) for k, v in obj.items()}
        kind = str(obj.get("type", ""))
        if isinstance(obj.get("properties"), dict):
            # HG1 .fig files store line coordinates and names one level down,
            # with type == "graph2d.lineseries" rather than HG2's "line".
            obj = {**obj, **obj["properties"]}
        context = dict(inherited)
        for key in ("Title", "XLabel", "YLabel", "Tag"):
            value = obj.get(key)
            if isinstance(value, str) and value:
                context[key] = value
            elif isinstance(value, dict) and isinstance(value.get("String"), str):
                context[key] = value["String"]
        if kind == "axes":
            axes.append({"path": path, **context})
        if kind == "line" or kind.endswith("lineseries"):
            x = np.asarray(obj.get("XData", []), float).reshape(-1)
            y = np.asarray(obj.get("YData", []), float).reshape(-1)
            lines.append({
                "path": path,
                "name": str(obj.get("DisplayName", "")),
                "x": x,
                "y": y,
                "context": context,
                "color": obj.get("Color"),
                "linestyle": obj.get("LineStyle"),
                "marker": obj.get("Marker"),
            })
        for key, value in obj.items():
            if key not in ("XData", "YData", "ZData", "CData"):
                values = value if isinstance(value, list) else [value]
                for item in values:
                    _walk(item, f"{path}/{key}", context, lines, axes)
    elif isinstance(obj, (list, tuple, np.ndarray)) and getattr(obj, "dtype", None) != np.dtype(float):
        values = obj.reshape(-1) if isinstance(obj, np.ndarray) else obj
        for i, value in enumerate(values):
            _walk(value, f"{path}[{i}]", inherited, lines, axes)
    return lines, axes


def _inventory(obj, path="", out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        kind = obj.get("type")
        out.append({"path": path, "keys": list(obj), "type": str(kind) if kind is not None else None})
        for key, value in obj.items():
            if key not in ("XData", "YData", "ZData", "CData", "String"):
                _inventory(value, f"{path}/{key}", out)
    elif isinstance(obj, np.ndarray):
        out.append({"path": path, "array_shape": list(obj.shape), "array_dtype": str(obj.dtype)})
        if obj.dtype != np.dtype(float):
            for i, value in enumerate(obj.reshape(-1)):
                _inventory(value, f"{path}[{i}]", out)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _inventory(value, f"{path}[{i}]", out)
    return out


def extract(path: Path):
    raw = loadmat(path, simplify_cells=True)
    lines, axes = _walk(raw)
    lines = [line for line in lines if line["x"].size == line["y"].size]
    return raw, lines, axes, _inventory(raw)


def save(path: Path, output: Path):
    raw, lines, axes, inventory = extract(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    metadata = []
    for i, line in enumerate(lines):
        arrays[f"x{i}"] = line.pop("x")
        arrays[f"y{i}"] = line.pop("y")
        for key in ("color", "linestyle", "marker"):
            value = line.get(key)
            if isinstance(value, np.ndarray):
                line[key] = value.tolist()
        metadata.append(line)
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    output.with_suffix(".json").write_text(json.dumps({
        "source": path.name,
        "matlab_keys": list(raw),
        "axes": axes,
        "lines": metadata,
        "inventory": inventory,
    }, indent=2, default=str) + "\n")
    print(f"{path.name}: {len(lines)} retained lines")
    for i, line in enumerate(metadata):
        n = arrays[f"x{i}"].size
        finite = np.isfinite(arrays[f"x{i}"]) & np.isfinite(arrays[f"y{i}"])
        if not finite.any():
            continue
        print(f"  {i:02d} n={n:4d} finite={finite.sum():4d} name={line['name']!r} "
              f"x=[{arrays[f'x{i}'][finite].min():.8g},{arrays[f'x{i}'][finite].max():.8g}] "
              f"y=[{arrays[f'y{i}'][finite].min():.8g},{arrays[f'y{i}'][finite].max():.8g}] "
              f"axes={line['context']}")


def fig3_force_displacement(path):
    """Read Fig. 3's shared FE displacement/force vectors, avoiding the shear axes.

    The subplots reuse data vectors: x0=x2 is displacement, y0=y4 is force.
    The saved extractor does not retain axis-label text for this HG2 figure,
    so assert both identities before designating this pair for slope and work.
    """
    data = np.load(path)
    for key in ("x0", "y0", "x2", "y4"):
        if not np.all(np.isfinite(data[key])):
            raise ValueError(f"{path}: nonfinite {key}")
    if not (np.array_equal(data["x2"], data["x0"]) and
            np.array_equal(data["y4"], data["y0"])):
        raise ValueError(f"{path}: unexpected Fig. 3 shared-vector layout")
    return data["x2"], data["y4"]


def fig3_report(path):
    """Report slopes and work to the identified first FE force-limit marker."""
    x, y = fig3_force_displacement(path)
    peaks = [k for k in range(1, len(x) - 1)
             if y[k] > 0 and y[k] >= y[k - 1] and y[k] >= y[k + 1]]
    if not peaks:
        raise ValueError(f"{path}: no positive interior force maximum")
    # Published Fig.4 explicitly marks these first peaks. Other curve portions
    # can have larger forces and must not redefine the reported barrier.
    peak = peaks[0]
    marker_evidence = "first positive interior force maximum"
    marker_path = path.parent / "Fig4_EnergyBarrier.npz"
    if marker_path.is_file():
        markers = np.load(marker_path)
        for xkey, ykey in (("x1", "y1"), ("x5", "y5")):
            if (np.allclose(x[peak], markers[xkey][0], rtol=0, atol=1e-10) and
                    np.allclose(y[peak], markers[ykey][0], rtol=0, atol=1e-10)):
                marker_evidence = f"matches {marker_path.name}: {xkey}/{ykey}"
                break
        else:
            raise ValueError(f"{path}: first FE maximum does not match a published Fig.4 limiting marker")
    fits = {}
    for limit in (0.1, 0.2):
        mask = (x >= 0.0) & (x <= limit)
        coefficients = np.polyfit(x[mask], y[mask], 1)
        fits[str(limit)] = dict(
            points=int(np.sum(mask)), affine_fit_N_per_mm=coefficients.tolist(),
            through_origin_N_per_mm=float(x[mask] @ y[mask] / (x[mask] @ x[mask])))
    single_bar_area = float(np.trapezoid(y[:peak + 1], x[:peak + 1]))
    whole_file_area = float(np.trapezoid(y, x))
    global_peak = int(np.argmax(y))
    return dict(file=path.name, coordinates=dict(x="x2", y="y4", same_F_vs_displacement_as=["x0", "y0"]),
                fits_mm=fits,
                reported_force_limit=dict(index=peak, u_n_mm=float(x[peak]), F_n_N=float(y[peak]),
                                          marker_evidence=marker_evidence,
                                          single_bar_area_Nmm=single_bar_area,
                                          pair_work_if_F_is_each_of_the_opposite_bar_forces_Nmm=2 * single_bar_area),
                whole_file_not_Table2=dict(points=len(x), ordered_area_Nmm=whole_file_area,
                    global_highest_force=dict(index=global_peak, u_n_mm=float(x[global_peak]),
                                              F_n_N=float(y[global_peak]))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figures", nargs="+", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    for path in args.figures:
        save(path, args.out_dir / path.stem)


if __name__ == "__main__":
    main()
