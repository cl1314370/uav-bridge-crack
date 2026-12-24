"""Verify a local release archive and install its two ONNX models without any network access."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DET = "models/yolo_best.onnx"
SEG = "models/seg_hrdd_dy.onnx"
ARCHIVE_HASH = "be71162c05c9423d8488da6b58b442c1383aff6815fe772c49b7feb5a262d67b"
CONTENTS = {DET, SEG, "models/LICENSES/AGPL-3.0.txt", "models/MODEL_NOTICES.md", "models/model_sha256.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path) -> int:
    manifest = json.loads((ROOT / "model_sha256.json").read_text(encoding="utf-8"))
    if set(manifest) != {DET, SEG}:
        raise ValueError("Unexpected model manifest.")
    for name in (DET, SEG):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. Use src/verify_assets.py --archive models-v1.0.0.zip")
        if sha256(path) != manifest[name]:
            raise ValueError(f"SHA-256 mismatch for {name}. Use the model archive from the same release.")
    return len(manifest)


def install(archive: Path, root: Path) -> None:
    if sha256(archive) != ARCHIVE_HASH:
        raise ValueError("Archive SHA-256 mismatch. Download models-v1.0.0.zip again from the matching release.")
    dest = root / "models"
    if dest.exists():
        verify(root)
        return
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        temp = Path(folder)
        with zipfile.ZipFile(archive) as z:
            if set(z.namelist()) != CONTENTS or len(z.namelist()) != len(CONTENTS):
                raise ValueError("Unexpected files in the model archive.")
            for name in sorted(CONTENTS):
                output = temp / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, output.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        verify(temp)
        (temp / "models").rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional path to models-v1.0.0.zip")
    parser.add_argument("--assets", type=Path, default=ROOT, help="Parent of the models directory")
    args = parser.parse_args()
    if args.archive:
        install(args.archive, args.assets)
        print("Archive checksum OK.")
    print(f"Verified {verify(args.assets)} model files.")
