"""Generate simple numerical test fixtures for exercising both stages without any inspection data."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_subset import run_evaluation
from verify_assets import ROOT, verify


def make_pair(size: int):
    rng = np.random.default_rng(51 + size)
    mask = np.zeros((size, size), dtype=np.uint8)
    y = np.arange(10, size - 10, 5)
    x = size // 2 + np.rint(0.15 * y + 9 * np.sin(y / 28) + rng.normal(0, 1.8, len(y))).astype(int)
    points = np.column_stack((x, y)).astype(np.int32)
    cv2.polylines(mask, [points], False, 255, 2)
    base = rng.normal(160.0, 8.0, mask.shape)
    image = base - 0.33 * cv2.GaussianBlur(mask, (5, 5), 0.9)
    return np.clip(image, 0, 255).astype(np.uint8), mask


def output_folder(base: Path) -> Path:
    """Keep prior runs separate and prevent old user images from entering this test."""
    path = base
    index = 1
    while path.exists():
        index += 1
        path = base.with_name(f"{base.name}_{index}")
    path.mkdir(parents=True)
    return path


def save_png(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    ok, buf = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError("PNG encoding failed.")
    buf.tofile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    verify(args.assets)
    out = output_folder(args.out)
    data = out / "synthetic"
    for group, size in (("segmentation_256", 256), ("uav_roi_640", 640)):
        for part, arr in zip(("images", "masks"), make_pair(size)):
            save_png(data / group / part / "test.png", arr)

    def save_prediction(name: str, mask: np.ndarray, report: dict) -> None:
        save_png(out / "mask.png", mask.astype(np.uint8) * 255)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        (out / "measurements.json").write_text(text, encoding="utf-8")
        for row in report["measurements"]:
            print(
                f"{name} component {row['component']} | main stem {row['length_px']:.2f} px | "
                f"mean width {row['mean_width_px']:.2f} px | Wp90 {row['wp90_px']:.2f} px"
            )

    print("Synthetic software check only. No study photographs or masks are loaded.")
    run_evaluation(args.assets, data, out, save_prediction)
    print(f"Results saved in {out.resolve()}")


if __name__ == "__main__":
    main()
