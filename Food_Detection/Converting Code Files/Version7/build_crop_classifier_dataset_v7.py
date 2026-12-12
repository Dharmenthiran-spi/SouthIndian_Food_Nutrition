"""Build Version 7 Balanced 224x224 Stage-2 Crop Classifier Dataset (258 classes)."""

from __future__ import annotations

from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[2]
V6_CODE_DIR = ROOT_DIR / "Food_Detection" / "Converting Code Files" / "Version6"
if str(V6_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(V6_CODE_DIR))

import build_crop_classifier_dataset_v6 as bcc6  # noqa: E402


def main() -> int:
    v7_yolo = ROOT_DIR / "Food_Detection" / "DataSet" / "Version7 Used Data"
    v7_crop = ROOT_DIR / "Food_Detection" / "DataSet" / "Version7 Crop Classifier Data"
    return bcc6.main(["--dataset-dir", str(v7_yolo), "--output-dir", str(v7_crop)])


if __name__ == "__main__":
    raise SystemExit(main())

