"""Mask geometry for a single image. Input masks are two dimensional, with positive foreground."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize


def main_stem(skeleton: np.ndarray) -> float:
    """Longest geodesic between endpoints, with a single-count edge sum for a loop."""
    ys, xs = np.nonzero(skeleton)
    n = len(ys)
    if n <= 1:
        return 0.0
    node = np.full(skeleton.shape, -1, dtype=np.int32)
    node[ys, xs] = np.arange(n, dtype=np.int32)
    rows, cols, weights = [], [], []
    h, w = skeleton.shape
    for dy, dx, weight in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
        ny, nx = ys + dy, xs + dx
        src = np.flatnonzero((ny >= 0) & (ny < h) & (nx >= 0) & (nx < w))
        dst = node[ny[src], nx[src]]
        src, dst = src[dst >= 0], dst[dst >= 0]
        rows.extend(src.tolist() + dst.tolist())
        cols.extend(dst.tolist() + src.tolist())
        weights.extend([weight] * (2 * len(src)))
    if not rows:
        return 0.0
    graph = coo_matrix((np.array(weights, dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    ends = np.flatnonzero(np.diff(graph.indptr) == 1)
    if len(ends) < 2:
        return float(graph.data.sum() / 2.0)
    maximum = 0.0
    for i in range(0, len(ends), 32):
        distance = dijkstra(graph, directed=False, indices=ends[i : i + 32])[:, ends]
        maximum = max(maximum, float(distance[np.isfinite(distance)].max(initial=0)))
    return maximum


def validate_scale(scale: float | None) -> None:
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("Scale must be a finite positive value in mm per pixel.")


def measure(mask: np.ndarray, scale: float | None = None) -> dict:
    """Measure 8-connected components of area >=10 px. Wp90 is specific to each component."""
    validate_scale(scale)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Expected a nonempty single-channel mask.")
    binary = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    rows = []
    for label in range(1, n):
        x, y, w, h, area = map(int, stats[label])
        if area < 10:
            continue
        component = labels[y : y + h, x : x + w] == label
        skeleton = skeletonize(component, method="zhang")
        if not skeleton.any():
            continue
        # Padding treats the exterior as background at the crop boundary.
        distance = distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1]
        widths = 2.0 * distance[skeleton]
        row = {
            "component": label,
            "bbox_xywh": [x, y, w, h],
            "area_px": area,
            "skeleton_pixels": int(widths.size),
            "length_px": main_stem(skeleton),
            "mean_width_px": float(widths.mean()),
            "wp90_px": float(np.percentile(widths, 90, method="linear")),
        }
        if scale is not None:
            for key in ("length", "mean_width", "wp90"):
                row[key + "_mm"] = row[key + "_px"] * scale
        rows.append(row)

    means = [row["mean_width_px"] for row in rows]
    result = {
        "components": len(rows),
        "length_px": sum((row["length_px"] for row in rows), 0.0),
        "mean_width_px": float(np.mean(means)) if means else None,
        "measurements": rows,
    }
    if scale is not None:
        result["mm_per_px"] = scale
        result["length_mm"] = result["length_px"] * scale
        result["mean_width_mm"] = result["mean_width_px"] * scale if means else None
    return result


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def write_report(report: dict, path: Path | None) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure a binary mask without ONNX inference.")
    parser.add_argument("--mask", type=Path, required=True, help="Single-channel mask with positive foreground")
    parser.add_argument("--scale-mm-per-px", type=float, help="Coplanar scale for the region of interest")
    parser.add_argument("--json", type=Path, help="Optional JSON output file")
    args = parser.parse_args()
    if args.json and (args.json.suffix.lower() != ".json" or args.mask.resolve() == args.json.resolve()):
        parser.error("Choose a separate .json output file.")
    write_report(measure(read_image(args.mask, cv2.IMREAD_UNCHANGED), args.scale_mm_per_px), args.json)
