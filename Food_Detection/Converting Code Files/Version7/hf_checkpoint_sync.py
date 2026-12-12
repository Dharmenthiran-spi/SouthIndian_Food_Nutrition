"""Centralized Private Hugging Face Hub Sync & Auto-Resume for V7 Colab Notebooks.

Stores:
  - Private Dataset Repo: Dharmenthiran/southindian-food-v7-dataset
  - Private Model Repo  : Dharmenthiran/southindian-food-v7-models

Any Google Colab account with HF_TOKEN can download the private dataset and
resume / back up per-epoch checkpoints (last.pt, best.pt, logs) seamlessly.
"""

from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path
from typing import Dict

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

DEFAULT_HF_DATASET_REPO = "Dharmenthiran/southindian-food-v7-dataset"
DEFAULT_HF_MODEL_REPO = "Dharmenthiran/southindian-food-v7-models"


def atomic_copy(src: str, dst: str) -> None:
    """Copy `src` to `dst` via a temporary file so interrupted copies never corrupt."""
    if not src or not os.path.exists(src):
        return
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def get_hf_token() -> str:
    """Resolve HF_TOKEN from env or Google Colab Secrets (userdata)."""
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = os.environ.get(env_key, "").strip()
        if tok:
            os.environ["HF_TOKEN"] = tok
            return tok
    try:
        from google.colab import userdata  # type: ignore

        tok = (userdata.get("HF_TOKEN") or "").strip()
        if tok:
            os.environ["HF_TOKEN"] = tok
            return tok
    except Exception:
        pass
    return ""


def verify_hf_access(
    repo_id: str = DEFAULT_HF_MODEL_REPO,
    repo_type: str = "model",
    token: str = "",
    create_if_missing: bool = True,
) -> bool:
    """Verify HF_TOKEN validity and ensure the private HF repo exists."""
    tok = token or get_hf_token()
    if not tok:
        print("⚠️ [HF Sync] No HF_TOKEN found — private dataset/checkpoint sync is disabled!")
        return False
    api = HfApi(token=tok)
    try:
        who = api.whoami()
        user = who.get("name", "unknown")
    except Exception as exc:
        print(f"❌ [HF Sync] Invalid HF_TOKEN: {exc}")
        return False

    try:
        if create_if_missing:
            api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        else:
            api.repo_info(repo_id=repo_id, repo_type=repo_type)
        print(f"✅ [HF Sync] Authenticated as '{user}' | {repo_type} repo ready: {repo_id} (private)")
        return True
    except Exception as exc:
        print(f"❌ [HF Sync] Failed accessing {repo_type} repo {repo_id}: {exc}")
        return False


def download_and_extract_hf_dataset(
    archive_filename: str,
    extract_parent_dir: str,
    expected_dir: str,
    repo_id: str = DEFAULT_HF_DATASET_REPO,
    token: str = "",
) -> bool:
    """Download a .tar.gz dataset archive from private HF dataset repo and extract it."""
    if os.path.exists(expected_dir) and os.listdir(expected_dir):
        print(f"✅ Dataset already present locally: {expected_dir}")
        return True

    tok = token or get_hf_token()
    if not tok:
        raise RuntimeError("HF_TOKEN is required to download the private Version 7 dataset from Hugging Face.")

    os.makedirs(extract_parent_dir, exist_ok=True)
    print(f"⬇️ [HF Dataset] Downloading {archive_filename} from {repo_id}...")
    cached_path = hf_hub_download(
        repo_id=repo_id,
        filename=archive_filename,
        repo_type="dataset",
        token=tok,
    )
    print(f"📦 [HF Dataset] Extracting {archive_filename} -> {extract_parent_dir}...")
    with tarfile.open(cached_path, "r:gz") as tf:
        tf.extractall(path=extract_parent_dir)

    if not os.path.exists(expected_dir):
        raise FileNotFoundError(f"Expected extracted folder not found: {expected_dir}")
    print(f"✅ [HF Dataset] Ready at {expected_dir}")
    return True


def sync_files_to_hf(
    file_map: Dict[str, str],
    repo_id: str = DEFAULT_HF_MODEL_REPO,
    repo_type: str = "model",
    token: str = "",
    commit_message: str = "Sync V7 training checkpoint",
) -> list[str]:
    """Commit and upload all existing local files in `file_map` (`remote_path -> local_path`) in one atomic HF commit."""
    tok = token or get_hf_token()
    if not tok:
        return []

    ops = []
    uploaded_names = []
    for remote_path, local_path in file_map.items():
        if local_path and os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            ops.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=local_path))
            uploaded_names.append(remote_path)

    if not ops:
        return []

    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
    api.create_commit(
        repo_id=repo_id,
        repo_type=repo_type,
        operations=ops,
        commit_message=commit_message,
    )
    return uploaded_names


def download_from_hf(
    remote_path: str,
    local_path: str,
    repo_id: str = DEFAULT_HF_MODEL_REPO,
    repo_type: str = "model",
    token: str = "",
) -> bool:
    """Download a checkpoint or log file from the private HF repo to `local_path`."""
    tok = token or get_hf_token()
    if not tok:
        return False
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=remote_path,
            repo_type=repo_type,
            token=tok,
            force_download=True,
        )
        atomic_copy(cached, local_path)
        return os.path.exists(local_path) and os.path.getsize(local_path) > 0
    except Exception:
        return False

