"""Run from the repository root with python -m unittest discover -s tests -v."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pipeline_infer as pipeline
from evaluate_subset import boundary_f1, cldice
from geometry import main_stem, measure
from verify_assets import verify


class GeometryTests(unittest.TestCase):
    def test_empty_mask_and_invalid_scale(self):
        empty = np.zeros((20, 40), dtype=bool)
        result = measure(empty, 0.2)
        self.assertIsNone(result["mean_width_px"])
        self.assertEqual(result["length_mm"], 0)
        self.assertEqual(result["measurements"], [])
        json.dumps(result, allow_nan=False)
        for scale in (-1, 0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                measure(empty, scale)
        with self.assertRaises(ValueError):
            measure(np.zeros((20, 20, 3)))

    def test_diagonal_and_threshold(self):
        line = np.eye(10, dtype=np.uint8)
        item = measure(line, 0.2)["measurements"][0]
        self.assertAlmostEqual(item["length_px"], 9 * math.sqrt(2), places=5)
        self.assertAlmostEqual(item["wp90_mm"], 0.4)
        self.assertEqual(measure(line[:9])["components"], 0)

    def test_loop_and_branch(self):
        ring = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
        self.assertAlmostEqual(main_stem(ring), 4 * math.sqrt(2), places=5)
        fork = np.zeros((20, 26), dtype=bool)
        fork[12, 1:24] = True
        fork[8:12, 12] = True
        self.assertEqual(main_stem(fork), 22)

    def test_image_mean_is_not_skeleton_weighted(self):
        mask = np.zeros((26, 40), dtype=bool)
        mask[0, 0:10] = True
        mask[10:15, 0:33] = True
        result = measure(mask)
        self.assertNotIn("length_mm", result)
        a, b = result["measurements"]
        self.assertEqual(a["wp90_px"], 2)
        self.assertGreater(b["wp90_px"], a["wp90_px"])
        self.assertAlmostEqual(result["mean_width_px"], (a["mean_width_px"] + b["mean_width_px"]) / 2)

    def test_padded_edge_and_linear_percentile(self):
        mask = np.ones((6, 14), dtype=bool)
        skeleton = np.zeros_like(mask)
        skeleton[1, :10] = True
        skeleton[2, 4] = True
        skeleton[1, 9] = False
        with patch("geometry.skeletonize", return_value=skeleton):
            result = measure(mask)["measurements"][0]
        # Sorted local widths are 2, eight 4s, and 6. The fractional index is 8.1.
        self.assertAlmostEqual(result["wp90_px"], 4.2)


class ReconstructionTests(unittest.TestCase):
    def test_windows_and_edges(self):
        self.assertEqual(pipeline.generate_starts(255, 256, 64), [0])
        self.assertEqual(pipeline.generate_starts(345, 256, 64), [0, 64, 89])
        self.assertEqual(pipeline.expand_roi((0, 0, 20, 20), 640, 640), (0, 0, 256, 256))
        self.assertEqual(pipeline.expand_roi((5, 6, 9, 12), 60, 80), (0, 0, 60, 80))
        self.assertAlmostEqual(float(pipeline.HANN_2D.min()), 0.1)
        self.assertAlmostEqual(float(pipeline.HANN_2D.max()), 1.0)

    def test_hann_fusion_precedes_threshold(self):
        a = np.full((256, 256), 0.2, dtype=np.float32)
        b = np.full_like(a, 0.8)
        image = np.zeros((256, 320, 3), dtype=np.uint8)
        with patch.object(pipeline, "segment_patch_prob", side_effect=[a, b]):
            prob = pipeline.segment_roi_hann(image, None)
        self.assertGreater(prob[128, 240], 0.5)
        self.assertLess(prob[128, 70], 0.4)
        self.assertAlmostEqual(float(prob[128, 310]), 0.8, places=5)

    def test_verification_uses_original_box_and_both_conditions(self):
        prob = np.zeros((40, 40), dtype=np.float32)
        prob[10, 2:32] = 0.4
        prob[30, 4:28] = 0.9
        prob[15, 11:19] = 0.8
        ok, out = pipeline.verify_roi(prob, (110, 110, 120, 120), (100, 100, 140, 140))
        self.assertTrue(ok)
        np.testing.assert_array_equal(out[10], prob[10])
        self.assertEqual(int(np.count_nonzero(out)), 30)
        ok, _ = pipeline.verify_roi(prob, (110, 110, 119, 111), (100, 100, 140, 140))
        self.assertFalse(ok)

    def test_positive_overlap_counted_once(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        a = np.zeros((256, 256), dtype=np.float32)
        b = np.zeros_like(a)
        a[15, 0:40] = 0.5
        b[15, 10:50] = 0.6
        boxes = [(0, 0, 40, 40, 0.8), (10, 0, 50, 40, 0.9)]
        with (
            patch.object(pipeline, "detect_candidates", return_value=boxes),
            patch.object(pipeline, "segment_roi_hann", side_effect=[a, b]),
        ):
            mask, result = pipeline.run_pipeline(image, None, None)
        self.assertEqual(mask.sum(), 50)
        self.assertEqual(result["length_px"], 49)
        self.assertEqual(result["retained"], 2)

    def test_boundary_and_skeleton_metrics(self):
        mask = np.eye(20, dtype=bool)
        self.assertEqual(boundary_f1(mask, mask), 1.0)
        self.assertEqual(cldice(mask, mask), 1.0)
        self.assertEqual(cldice(mask, ~mask), 0.0)

    def test_reject_bad_digest_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            (root / pipeline.DET).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify(root)
