# UAV Crack HRDD

**Multi-ROI segmentation and geometric measurement of cracks in high-resolution UAV images**

Inference software for the manuscript *High-Resolution UAV Bridge Crack Segmentation and Geometric Quantification via Multi-ROI Reconstruction*.

The pipeline uses YOLOv11n to locate candidate regions and SegFormer-HRDD to segment each one. It blends overlapping patch probabilities, checks crack components against the original boxes and measures the reconstructed mask on the original image grid.

| Task | Script | Output |
| --- | --- | --- |
| Verify and install the local ONNX archive | `src/verify_assets.py` | Two checked models under `models/` |
| Try the workflow without bridge photographs | `src/demo.py` | Synthetic inputs, predicted mask, geometry and metrics |
| Process an image | `src/pipeline_infer.py` | Binary PNG mask and JSON measurements |
| Measure a mask without model inference | `src/geometry.py` | Length, mean width and component Wp90 |
| Evaluate paired images and masks | `src/evaluate_subset.py` | Per-image CSV and summary JSON |

## Run v1.0.0 locally

1. Open **Releases** in this repository. Download **Source code (zip)** and **models-v1.0.0.zip** from the same release.
2. Extract the source archive. Put the unopened model ZIP beside this README, in the directory containing `src` and `requirements.txt`.
3. Open a terminal in that directory. Choose one command block below. Use Python 3.10 or 3.11. The installation step needs access to a Python package index. The scripts themselves make no network requests.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\verify_assets.py --archive models-v1.0.0.zip
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\demo.py
```

If you use Python 3.11, replace `py -3.10` with `py -3.11`.

### Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/verify_assets.py --archive models-v1.0.0.zip
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/demo.py
```

The verifier checks the archive SHA-256 before unpacking and both weight digests before installation. An existing `models/` folder is verified in place. The expected paths are `models/yolo_best.onnx` and `models/seg_hrdd_dy.onnx`. The archive SHA-256 is

```text
be71162c05c9423d8488da6b58b442c1383aff6815fe772c49b7feb5a262d67b
```

## Inspect the result

The first demo run creates `outputs/demo/`. Later runs use numbered directories to keep previous results intact.

- `mask.png` and `measurements.json` contain the prediction and measurements for the synthetic 640 × 640 input.
- `summary.json` and `per_image.csv` report the two synthetic checks. The generated pairs appear under `synthetic/`.
- The reference CPU run yielded one component with a main-stem length of 685.49 px, mean width of 5.36 px and Wp90 of 6.00 px. Small differences can occur with different numerical libraries.

These artificial patterns test software operation only. They do not estimate accuracy on bridge imagery.

## Process your data

Use the virtual environment created above. On Linux or macOS replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. Replace the input filename with your own. Choose different output paths when you need to keep previous runs.

```powershell
.\.venv\Scripts\python.exe src/pipeline_infer.py --image "my_image.jpg" --out-mask outputs/mask.png --json outputs/result.json
.\.venv\Scripts\python.exe src/geometry.py --mask outputs/mask.png --json outputs/geometry.json
.\.venv\Scripts\python.exe src/evaluate_subset.py --data my_data --out outputs/evaluation
```

For measurements in millimetres, pass `--scale-mm-per-px` and a positive calibration value to the inference or geometry script. Use a known coplanar distance in mm divided by the corresponding distance in pixels. Without a scale, results are in pixels. The geometry script and unit tests do not require model files.

See [Method and evaluation](docs/METHOD.md) for the folder layout, parameter settings, verification switch, geometric definitions and metric conventions.

## Scope and licensing

This repository covers inference and measurement. The authors' original scripts use the [MIT License](LICENSE). The trained models have separate [model notices](MODEL_NOTICES.md). The repository contains no training data, inspection photographs, study annotations or training scripts. The original [Bridge Crack Library](https://doi.org/10.7910/DVN/RURXSH) is available separately from its provider.

The release supports tests on user-supplied data. Reproducing the paper's full training and experimental results requires additional study data and procedures.
