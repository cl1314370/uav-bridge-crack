"""Evaluate user-supplied PNG image and mask pairs on CPU."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from geometry import measure, read_image
from pipeline_infer import create_session, run_pipeline, segment_patch_prob
from verify_assets import DET, ROOT, SEG, verify


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol: int = 2) -> float:
    k = np.ones((3, 3), np.uint8)
    pb = pred & (cv2.erode(pred.astype(np.uint8), k) == 0)
    gb = gt & (cv2.erode(gt.astype(np.uint8), k) == 0)
    if not pb.any() or not gb.any():
        return 0.0
    p = float((distance_transform_edt(~gb)[pb] <= tol).mean())
    r = float((distance_transform_edt(~pb)[gb] <= tol).mean())
    return 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0


def ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def cldice(pred: np.ndarray, gt: np.ndarray) -> float:
    sp, sg = skeletonize(pred), skeletonize(gt)
    precision = ratio(int((sp & gt).sum()), int(sp.sum()))
    recall = ratio(int((sg & pred).sum()), int(sg.sum()))
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def paired_files(folder: Path, size: int):
    images = {p.stem: p for p in (folder / "images").glob("*.png")}
    masks = {p.stem: p for p in (folder / "masks").glob("*.png")}
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Provide matching PNG files under {folder}/images and {folder}/masks.")
    for name in sorted(images):
        image = read_image(images[name])
        mask = read_image(masks[name], cv2.IMREAD_UNCHANGED)
        if image.shape[:2] != (size, size) or mask.shape != (size, size):
            raise ValueError(f"Expected {size} x {size} image and single-channel mask for {name}")
        if not np.isin(mask, (0, 1, 255)).all():
            raise ValueError(f"Use binary mask values 0 and 1 or 0 and 255 for {name}")
        yield name, image, mask > 0


def evaluate(root: Path, group: str, size: int, det, seg, save_prediction=None) -> tuple[dict, list]:
    rows = []
    for name, image, gt in paired_files(root / group, size):
        length_error = width_error = None
        if size == 256:
            pred = segment_patch_prob(image, seg) >= 0.50
        else:
            pred, measurements = run_pipeline(image, det, seg)
            if save_prediction is not None:
                save_prediction(name, pred, measurements)
            ref = measure(gt)
            length_error = abs(measurements["length_px"] - ref["length_px"])
            if measurements["mean_width_px"] is not None and ref["mean_width_px"] is not None:
                width_error = abs(measurements["mean_width_px"] - ref["mean_width_px"])
        rows.append(
            {
                "subset": group,
                "id": name,
                "tp": int((pred & gt).sum()),
                "fp": int((pred & ~gt).sum()),
                "fn": int((~pred & gt).sum()),
                "bf1": boundary_f1(pred, gt),
                "cldice": cldice(pred, gt),
                "length_abs_error_px": length_error,
                "mean_width_abs_error_px": width_error,
            }
        )
    tp, fp, fn = (sum(row[key] for row in rows) for key in ("tp", "fp", "fn"))
    metrics = {
        "samples": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "crack_iou": ratio(tp, tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "bf1": float(np.mean([row["bf1"] for row in rows])),
        "cldice": float(np.mean([row["cldice"] for row in rows])),
    }
    if size == 640:
        for key in ("length", "mean_width"):
            valid = [r[key + "_abs_error_px"] for r in rows if r[key + "_abs_error_px"] is not None]
            metrics[key + "_valid"] = len(valid)
            metrics[key + "_mae_px"] = float(np.mean(valid)) if valid else None
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, required=True, help="Folder of image-mask data")
    args = parser.parse_args()
    run_evaluation(args.assets, args.data, args.out)


def run_evaluation(assets: Path, data: Path, out: Path, save_prediction=None) -> dict:
    verify(assets)
    det = create_session(assets / DET)
    seg = create_session(assets / SEG)
    summary, rows = {}, []
    for group, size in (("segmentation_256", 256), ("uav_roi_640", 640)):
        if (data / group).is_dir():
            summary[group], results = evaluate(data, group, size, det, seg, save_prediction)
            rows.extend(results)
    if not rows:
        raise ValueError("Expected segmentation_256 or uav_roi_640 under --data.")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (out / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return summary


if __name__ == "__main__":
    main()
