# Method and evaluation

[Return to the quick start](../README.md)

## Output conventions

For the reference CPU demonstration, the 640 × 640 prediction is saved at `outputs/demo/mask.png`. The image-level results and individual component records are in `outputs/demo/measurements.json`.

| JSON field | Interpretation |
| --- | --- |
| `candidates`, `retained` | Detection boxes after NMS and the subset contributing to reconstruction |
| `length_px` | Sum of the main-stem lengths of all retained components |
| `mean_width_px` | Mean of component means, with equal component weights |
| `measurements[].bbox_xywh` | Component position and extent on the input grid |
| `measurements[].wp90_px` | 90th percentile of local widths for this component, including branches |

For an image containing multiple cracks, identify each component by its zero-based `bbox_xywh`. The last two values are width and height. Coordinates refer to the decoded image.

- Leave out `--scale-mm-per-px` for pixel results. Use a positive scale applicable to the chosen region to request millimetres. For a coplanar ruler divide its known length in mm by the corresponding length in pixels. Do not apply one nominal UAV scale to images at different distances or angles.
- To measure a specific physical segment, select the same extent as the reference and isolate that component in a single-channel mask. Use the component's `length_mm` and `wp90_mm`. The software does not infer reference endpoints, manually trace a line or read a gauge card.
- To bypass semantic verification use `--without-verification` with the inference command. Set separate `--out-mask` and `--json` paths. This bypasses both original-box checks and the ROI-level area test. It retains the final area filter.
- `--assets /path/to/root` selects a directory containing `models/`. The supported detector produces one class with output [1, 5, N]. The segmenter produces logits of shape [1, 2, 256, 256].

## Evaluate your own image–mask pairs

Supply either or both folders below under an arbitrary data root. Use matching lowercase `.png` filenames, RGB images, and single-channel masks with zero background and foreground labelled 1 or 255. Provide already aligned pairs with the stated dimensions. A missing companion or an unsupported mask raises an error.

```text
my_data/
  segmentation_256/
    images/one.png
    masks/one.png
  uav_roi_640/
    images/two.png
    masks/two.png
```

For Linux or macOS use the following command. The [quick start](../README.md) includes the equivalent Windows command.

```bash
.venv/bin/python src/evaluate_subset.py --data my_data --out outputs/evaluation
```

The 256-pixel check evaluates the segmenter alone at probability 0.50. Each 640-pixel crop goes through the complete pipeline independently at 0.40. The latter evaluation is sensitive to crop boundaries and differs from processing an entire source image and scoring annotated windows afterward.

- Precision, recall, crack IoU and F1 pool pixel counts within each group. The CSV records TP, FP and FN per image.
- BF1 uses a 3 × 3 erosion to extract inner boundaries and a Euclidean matching tolerance of 2 px. clDice measures mutual skeleton coverage. Both metrics are averaged over pairs. Empty boundaries and zero denominators receive zero.
- Length and mean-width absolute errors compare the two masks in pixels for each 640-pixel pair. Total length is zero for an empty prediction. Missing component means are reported as null and excluded from width MAE. The report includes the valid counts.

## Implementation details

| Stage | Reference settings |
| --- | --- |
| YOLOv11n | RGB divided by 255, 640 px tiles, 160 px stride, confidence ≥ 0.30, local and global NMS at IoU 0.45 |
| ROI expansion | Padding of max(32 px, 5% of the longer side), minimum side 256 px where the image permits |
| SegFormer-HRDD | RGB means [123.675, 116.28, 103.53] and SDs [58.395, 57.12, 57.375], 256 px tiles, 64 px stride, two-class softmax |
| Local fusion | Normalize the outer product of Hann windows, scale by 0.90 and add 0.10. Average probabilities with these weights before thresholding at 0.40 |
| Semantic verification | Require ≥ 10 foreground pixels inside the original box. Keep only 8-connected components of area ≥ 10 pixels intersecting that box |
| Global reconstruction | Average positive verified contributions at the original coordinates, threshold at 0.40 and exclude components smaller than 10 pixels |

At this threshold the final binary support is the union of verified ROI masks. All length and width calculations take place after global reconstruction. The image-level length sums main stems. A main stem is the longest shortest path between skeleton endpoints on the 8-neighbour graph, with edge costs 1 and √2. If fewer than two endpoints exist, each undirected edge is counted once.

Local width is twice the Euclidean distance to the nearest background pixel. Each component is padded by one background pixel at its boundary. All Zhang–Suen skeleton pixels, including branches, contribute to the mean and the linearly interpolated 90th percentile. The image-level mean equally weights component means. Each component has its own `wp90_px` and optional `wp90_mm`. The latter is distinct from both the mean and the maximum gauge reading used as a physical reference.

## Scope and provenance

The tested Windows environment used Python 3.10.14, NumPy 2.1.2, OpenCV 5.0.0.93, SciPy 1.15.3, scikit-image 0.25.2 and ONNX Runtime 1.23.2 with CPUExecutionProvider. The local test used the GPU-enabled distribution with the CPU provider selected explicitly. The requirements file selects CPU Runtime and headless OpenCV for new installations. The paper's GPU timings cannot be inferred from the CPU example.
