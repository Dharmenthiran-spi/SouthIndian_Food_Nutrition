"""One-time local uploader for Version 7 Final datasets -> Private Hugging Face repos.

Creates/updates:
  - Private Dataset Repo: Dharmenthiran/southindian-food-v7-dataset
  - Private Model Repo  : Dharmenthiran/southindian-food-v7-models

Usage:
  set HF_TOKEN=hf_xxx
  python "Food_Detection/Converting Code Files/Version7/upload_v7_to_hf.py"
"""

from __future__ import annotations

import getpass
import os
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi

HF_DATASET_REPO = "Dharmenthiran/southindian-food-v7-dataset"
HF_MODEL_REPO = "Dharmenthiran/southindian-food-v7-models"

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_ROOT = ROOT_DIR / "Food_Detection" / "DataSet"
YOLO_DIR = DATASET_ROOT / "Version7_Final_Training_Data"
CROP_DIR = DATASET_ROOT / "Version7_Final_Crop_Classifier_Data"
AUDIT_DIR = ROOT_DIR / "audit_v7_final"
ARCHIVE_DIR = DATASET_ROOT / "_hf_archives"


def resolve_token() -> str:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = os.environ.get(key, "").strip()
        if tok:
            return tok
    tok = getpass.getpass("Enter your Hugging Face Write Token (HF_TOKEN): ").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN is required.")
    return tok


def make_tar_gz(src_dir: Path, archive_path: Path) -> Path:
    if not src_dir.exists():
        raise FileNotFoundError(f"Missing source dataset folder: {src_dir}")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Archiving {src_dir.name} -> {archive_path} ...")
    with tarfile.open(archive_path, "w:gz", compresslevel=1) as tf:
        tf.add(src_dir, arcname=src_dir.name)
    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"  Created {archive_path.name} ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")
    return archive_path


def main() -> None:
    token = resolve_token()
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}")

    api.create_repo(repo_id=HF_DATASET_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.create_repo(repo_id=HF_MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"Private repos ready: {HF_DATASET_REPO} | {HF_MODEL_REPO}")

    yolo_arc = make_tar_gz(YOLO_DIR, ARCHIVE_DIR / "Version7_Final_Training_Data.tar.gz")
    crop_arc = make_tar_gz(CROP_DIR, ARCHIVE_DIR / "Version7_Final_Crop_Classifier_Data.tar.gz")

    uploads = [
        (yolo_arc, "Version7_Final_Training_Data.tar.gz"),
        (crop_arc, "Version7_Final_Crop_Classifier_Data.tar.gz"),
        (AUDIT_DIR / "final_dataset_audit_report.md", "audit/final_dataset_audit_report.md"),
        (AUDIT_DIR / "class_distribution.csv", "audit/class_distribution.csv"),
    ]

    for local_path, remote_path in uploads:
        if not local_path.exists():
            print(f"Skipping missing optional file: {local_path}")
            continue
        t0 = time.time()
        print(f"Uploading {local_path.name} -> {HF_DATASET_REPO}/{remote_path} ...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            commit_message=f"Upload {remote_path}",
        )
        print(f"  Uploaded {remote_path} in {time.time() - t0:.1f}s")

    print("\nAll Version 7 Final datasets & audit info uploaded to private Hugging Face repo!")


if __name__ == "__main__":
    main()

