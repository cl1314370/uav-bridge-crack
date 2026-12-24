"""CPU reference implementation for YOLOv11n and SegFormer-HRDD ONNX exports."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from geometry import measure, read_image, validate_scale, write_report
from verify_assets import DET, ROOT, SEG, verify

# Default inference settings (Table 2 of the manuscript)
YOLO_TILE_SIZE = 640
YOLO_TILE_STRIDE = 160
YOLO_CONF = 0.30
YOLO_NMS_IOU = 0.45
GLOBAL_NMS_IOU = 0.45

ROI_MIN_PADDING = 32
ROI_PADDING_RATIO = 0.05
ROI_MIN_SIZE = 256

SEG_PATCH_SIZE = 256
SEG_PATCH_STRIDE = 64
SEG_THRESHOLD = 0.40
HANN_MIN_WEIGHT = 0.10

VERIFY_MIN_CORE_PX = 10
VERIFY_MIN_AREA_PX = 10
POST_MIN_AREA_PX = 10

SEG_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
SEG_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def create_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def generate_starts(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def build_hann_weight(size: int = SEG_PATCH_SIZE, beta: float = HANN_MIN_WEIGHT) -> np.ndarray:
    h = np.hanning(size).astype(np.float32)
    w = np.outer(h, h)
    if w.max() > 0:
        w /= float(w.max())
    return (beta + (1.0 - beta) * w).astype(np.float32)


HANN_2D = build_hann_weight()


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-12)
        order = rest[iou <= iou_thresh]
    return keep


def detect_candidates(image_bgr: np.ndarray, det_sess: ort.InferenceSession) -> list[tuple[int, int, int, int, float]]:
    h, w = image_bgr.shape[:2]
    inp_name = det_sess.get_inputs()[0].name
    global_boxes, global_scores = [], []
    for y0 in generate_starts(h, YOLO_TILE_SIZE, YOLO_TILE_STRIDE):
        for x0 in generate_starts(w, YOLO_TILE_SIZE, YOLO_TILE_STRIDE):
            tile = image_bgr[y0 : min(y0 + YOLO_TILE_SIZE, h), x0 : min(x0 + YOLO_TILE_SIZE, w)]
            th, tw = tile.shape[:2]
            canvas = np.zeros((YOLO_TILE_SIZE, YOLO_TILE_SIZE, 3), dtype=np.uint8)
            canvas[:th, :tw] = tile
            tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
            raw = det_sess.run(None, {inp_name: tensor})[0][0]
            if raw.ndim != 2 or raw.shape[0] != 5:
                raise ValueError("Expected a single-class detector with output [1, 5, N].")
            raw = raw.T
            scores = raw[:, 4]
            mask = scores >= YOLO_CONF
            if not np.any(mask):
                continue
            sub = raw[mask]
            scores = scores[mask]
            cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
            boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
            local_keep = nms_boxes(boxes, scores, YOLO_NMS_IOU)
            for idx in local_keep:
                bx1 = float(np.clip(boxes[idx, 0], 0, tw))
                by1 = float(np.clip(boxes[idx, 1], 0, th))
                bx2 = float(np.clip(boxes[idx, 2], 0, tw))
                by2 = float(np.clip(boxes[idx, 3], 0, th))
                if bx2 > bx1 and by2 > by1:
                    global_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
                    global_scores.append(float(scores[idx]))
    if not global_boxes:
        return []
    gb = np.asarray(global_boxes, dtype=np.float32)
    gs = np.asarray(global_scores, dtype=np.float32)
    keep = nms_boxes(gb, gs, GLOBAL_NMS_IOU)
    result = []
    for i in keep:
        x1, y1, x2, y2 = (int(round(val)) for val in gb[i])
        if x1 < x2 and y1 < y2:
            result.append((x1, y1, x2, y2, float(gs[i])))
    return result


def expand_roi(box: tuple[int, int, int, int], image_w: int, image_h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(float, box)
    pad = int(round(max(ROI_MIN_PADDING, max(x2 - x1, y2 - y1) * ROI_PADDING_RATIO)))
    rx1, ry1, rx2, ry2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    cx, cy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
    if rx2 - rx1 < ROI_MIN_SIZE:
        rx1, rx2 = cx - ROI_MIN_SIZE / 2.0, cx + ROI_MIN_SIZE / 2.0
    if ry2 - ry1 < ROI_MIN_SIZE:
        ry1, ry2 = cy - ROI_MIN_SIZE / 2.0, cy + ROI_MIN_SIZE / 2.0
    rx1, ry1, rx2, ry2 = math.floor(rx1), math.floor(ry1), math.ceil(rx2), math.ceil(ry2)
    if rx1 < 0:
        rx2 -= rx1
        rx1 = 0
    if ry1 < 0:
        ry2 -= ry1
        ry1 = 0
    if rx2 > image_w:
        rx1 -= rx2 - image_w
        rx2 = image_w
    if ry2 > image_h:
        ry1 -= ry2 - image_h
        ry2 = image_h
    return max(0, int(rx1)), max(0, int(ry1)), min(image_w, int(rx2)), min(image_h, int(ry2))


def segment_patch_prob(patch_bgr: np.ndarray, seg_sess: ort.InferenceSession) -> np.ndarray:
    inp_name = seg_sess.get_inputs()[0].name
    rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    norm = ((rgb - SEG_MEAN) / SEG_STD).transpose(2, 0, 1)[None]
    logits = seg_sess.run(None, {inp_name: np.ascontiguousarray(norm, dtype=np.float32)})[0]
    if logits.shape != (1, 2, SEG_PATCH_SIZE, SEG_PATCH_SIZE):
        raise ValueError("Expected two logits per pixel in [1, 2, 256, 256].")
    out = logits[0].astype(np.float32)
    ex = np.exp(out - out.max(axis=0, keepdims=True))
    return ex[1] / ex.sum(axis=0)


def segment_roi_hann(roi_bgr: np.ndarray, seg_sess: ort.InferenceSession) -> np.ndarray:
    rh, rw = roi_bgr.shape[:2]
    p_sum = np.zeros((rh, rw), dtype=np.float32)
    w_sum = np.zeros((rh, rw), dtype=np.float32)
    for y0 in generate_starts(rh, SEG_PATCH_SIZE, SEG_PATCH_STRIDE):
        for x0 in generate_starts(rw, SEG_PATCH_SIZE, SEG_PATCH_STRIDE):
            sub = roi_bgr[y0 : min(y0 + SEG_PATCH_SIZE, rh), x0 : min(x0 + SEG_PATCH_SIZE, rw)]
            sh, sw = sub.shape[:2]
            canvas = np.zeros((SEG_PATCH_SIZE, SEG_PATCH_SIZE, 3), dtype=np.uint8)
            canvas[:sh, :sw] = sub
            prob = segment_patch_prob(canvas, seg_sess)[:sh, :sw]
            w = HANN_2D[:sh, :sw]
            p_sum[y0 : y0 + sh, x0 : x0 + sw] += prob * w
            w_sum[y0 : y0 + sh, x0 : x0 + sw] += w
    return np.divide(p_sum, w_sum, out=np.zeros_like(p_sum), where=w_sum > 0)


def verify_roi(prob: np.ndarray, orig_box: tuple[int, int, int, int], exp_box: tuple[int, int, int, int]):
    ox1, oy1, ox2, oy2 = orig_box
    rx1, ry1, rx2, ry2 = exp_box
    rh, rw = prob.shape
    core = np.s_[max(0, oy1 - ry1) : min(rh, oy2 - ry1), max(0, ox1 - rx1) : min(rw, ox2 - rx1)]
    init = prob >= SEG_THRESHOLD
    if int(init[core].sum()) < VERIFY_MIN_CORE_PX:
        return False, np.zeros_like(prob, dtype=np.float32)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(init.astype(np.uint8), connectivity=8)
    valid = np.zeros(n, dtype=bool)
    valid[np.unique(labels[core])] = True
    valid[0] = False
    valid &= stats[:, cv2.CC_STAT_AREA] >= VERIFY_MIN_AREA_PX
    keep_mask = valid[labels]
    if not keep_mask.any():
        return False, np.zeros_like(prob, dtype=np.float32)
    return True, np.where(keep_mask, prob, 0.0).astype(np.float32)


def run_pipeline(image_bgr: np.ndarray, det_sess, seg_sess, scale: float | None = None, verify_rois: bool = True):
    """Fuse only positive ROI responses on the native grid and measure once after global filtering."""
    validate_scale(scale)
    h, w = image_bgr.shape[:2]
    cands = detect_candidates(image_bgr, det_sess)
    prob_sum = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.uint16)
    kept = 0
    for x1, y1, x2, y2, _ in cands:
        box = x1, y1, x2, y2
        expanded = expand_roi(box, w, h)
        rx1, ry1, rx2, ry2 = expanded
        roi = np.s_[ry1:ry2, rx1:rx2]
        prob = segment_roi_hann(image_bgr[roi], seg_sess)
        if verify_rois:
            ok, filt = verify_roi(prob, box, expanded)
            if not ok:
                continue
        else:
            filt = np.where(prob >= SEG_THRESHOLD, prob, 0.0)
            if not np.any(filt):
                continue
        kept += 1
        prob_sum[roi] += filt
        count[roi] += filt > 0
    np.divide(prob_sum, count, out=prob_sum, where=count > 0)
    raw_mask = (prob_sum >= SEG_THRESHOLD).astype(np.uint8)
    del count, prob_sum
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    valid = stats[:, cv2.CC_STAT_AREA] >= POST_MIN_AREA_PX
    valid[0] = False
    clean_mask = valid[labels]
    del labels, raw_mask
    report = measure(clean_mask, scale)
    report.update(candidates=len(cands), retained=kept, semantic_verification=verify_rois)
    return clean_mask, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ROOT, help="Root containing the models directory")
    parser.add_argument("--scale-mm-per-px", type=float, help="Optional scale for this input only")
    parser.add_argument("--out-mask", type=Path, default=Path("outputs/mask.png"))
    parser.add_argument("--json", type=Path, default=Path("outputs/measurements.json"))
    parser.add_argument("--without-verification", action="store_true", help="Skip ROI component checks")
    args = parser.parse_args()
    if args.out_mask.suffix.lower() != ".png" or args.json.suffix.lower() != ".json":
        parser.error("Outputs must use .png and .json extensions.")
    if args.image.resolve() in (args.out_mask.resolve(), args.json.resolve()):
        parser.error("Choose an output path different from the input.")
    validate_scale(args.scale_mm_per_px)
    verify(args.assets)
    image = read_image(args.image)
    det = create_session(args.assets / DET)
    seg = create_session(args.assets / SEG)
    mask, report = run_pipeline(image, det, seg, args.scale_mm_per_px, not args.without_verification)
    args.out_mask.parent.mkdir(exist_ok=True, parents=True)
    ok, data = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise OSError("Unable to encode the output mask.")
    data.tofile(args.out_mask)
    write_report(report, args.json)


if __name__ == "__main__":
    main()
