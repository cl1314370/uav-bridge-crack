# Model notices

The model archive is separate from the software license. Its two ONNX files contain the trained models used by this inference workflow. The distribution copies omit exporter stack traces that identified local paths. The graph computations, weight values and top-level model metadata have been preserved. SHA-256 values refer to these distribution copies.

| File | Model | SHA-256 |
| --- | --- | --- |
| `models/yolo_best.onnx` | YOLOv11n candidate detector | `db017e3a5a26e7d95f560bd3d191cfe49becec6680db0452c2fdc5ea1a430c3d` |
| `models/seg_hrdd_dy.onnx` | SegFormer-HRDD segmenter | `c0b558cdabb60f308a5aee0d849fe1c5e513ee402d6ba50bb34ade1bc8c315bf` |

## Detector

The detector export identifies Ultralytics, version 8.3.9, and retains its original AGPL-3.0 notice. See the included `LICENSES/AGPL-3.0.txt`, the [Ultralytics licensing information](https://www.ultralytics.com/license) and the [upstream source at v8.3.9](https://github.com/ultralytics/ultralytics/tree/v8.3.9). An upstream link identifies provenance. It does not describe any local modifications or replace applicable corresponding-source obligations.

## Segmenter

The segmentation export implements a SegFormer model with a high-resolution detail decoder for two-class crack segmentation. It has no embedded model-license field. The MIT license in this repository covers the accompanying original scripts only. No additional permission to redistribute third-party models or training data is granted by that license. Consult the authors regarding terms for reuse of the trained segmentation weights.
