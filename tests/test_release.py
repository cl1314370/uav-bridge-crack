"""Regression tests for offline setup and repeated synthetic checks."""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import verify_assets
from demo import make_pair, output_folder


class ReleaseTests(unittest.TestCase):
    def test_reject_wrong_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "bad.zip"
            archive.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Archive SHA-256 mismatch"):
                verify_assets.install(archive, root)
            self.assertFalse((root / "models").exists())

    def test_archive_allowlist(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "test.zip"
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("models/other.txt", "unexpected")
            with patch.object(verify_assets, "ARCHIVE_HASH", verify_assets.sha256(archive)):
                with self.assertRaisesRegex(ValueError, "Unexpected files"):
                    verify_assets.install(archive, root)
            self.assertFalse((root / "models").exists())

    def test_demo_keeps_previous_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "demo"
            first = output_folder(base)
            second = output_folder(base)
            self.assertEqual(first.name, "demo")
            self.assertEqual(second.name, "demo_2")
            self.assertTrue(first.is_dir())

    def test_deterministic_inputs(self):
        for size in (256, 640):
            image, mask = make_pair(size)
            self.assertEqual(image.shape, (size, size))
            self.assertEqual(set(mask.ravel()), {0, 255})
            self.assertTrue((image == make_pair(size)[0]).all())
