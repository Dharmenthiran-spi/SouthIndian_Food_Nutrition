"""
Black-box acceptance and regression test suite for Milestone M4:
  1. Syntax & import checks (py_compile + nbformat 4 notebook AST check)
  2. Crop dataset verification (Version4 Crop Classifier Data + outlier/safety checks)
  3. train_crop_classifier.py smoke test & production weight protection
  4. Food_Detection.stage2_crop_classifier unit tests, app.py end-to-end 2-stage
     + Model 2 pipeline on the 4 sample test images, & diagnose_v4_confusion.py
  5. Option 2 rebalance verification (Version5 Used Data + audit report + safety)
  6. Version 3 immutability & Version 4 read-only baseline checks

Strictly read-only with respect to product code, Version3, Version4 Used Data,
and Incredient_Identification/. All temporary artifacts are created inside
tempfile.TemporaryDirectory() and cleaned up automatically.
"""

from __future__ import annotations

import ast
import gc
import importlib
import inspect
import json
import logging
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


V4_DATASET_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version4 Used Data"
V4_CROP_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version4 Crop Classifier Data"
V5_DATASET_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version5 Used Data"

V4_YOLO_WEIGHTS = REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version4" / "food_detection_v4_best.pt"
V4_STAGE2_WEIGHTS = REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version4" / "food_crop_classifier_v4_best.pt"
V4_ING_WEIGHTS = REPO_ROOT / "Incredient_Identification" / "Models" / "Ingredient Identification" / "Version4" / "ingredient_identification_v4_best.pt"

BUILD_CROPS_SCRIPT = REPO_ROOT / "Food_Detection" / "Converting Code Files" / "Version4" / "build_crop_classifier_dataset.py"
TRAIN_CROPS_SCRIPT = REPO_ROOT / "Food_Detection" / "Converting Code Files" / "Version4" / "train_crop_classifier.py"
DIAGNOSE_SCRIPT = REPO_ROOT / "Food_Detection" / "Converting Code Files" / "Version4" / "diagnose_v4_confusion.py"
REBALANCE_SCRIPT = REPO_ROOT / "Food_Detection" / "Converting Code Files" / "Version4" / "rebalance_and_clean_v4.py"
STAGE2_MODULE_PATH = REPO_ROOT / "Food_Detection" / "stage2_crop_classifier.py"
APP_PATH = REPO_ROOT / "app.py"
COLAB_NOTEBOOK_PATH = REPO_ROOT / "Food_Detection" / "NoteBooks" / "Food Detection" / "Version4" / "food_crop_classifier_v4_training.ipynb"

SAMPLE_TEST_IMAGES = [
    ("test", "v3_bananaleaf_0219.jpg"),
    ("val", "v3_bananaleaf_0230.jpg"),
    ("test", "v3_platter_0001.jpg"),
    ("val", "v3_platter_0003.jpg"),
]

TOP_13_CONFUSED_PAIRS = [
    ("Vegetable curry", "Poriyal"),
    ("Sambar", "Dal"),
    ("Sambar", "Rasam"),
    ("Vegetable curry", "Sambar"),
    ("Onion", "Mixed vegetable salad"),
    ("Sambar rice", "Rice"),
    ("Poriyal", "Kootu"),
    ("Avial", "Poriyal"),
    ("Appalam", "Poori"),
    ("Chapati", "Appalam"),
    ("Tomato chutney", "Chutney"),
    ("Paneer butter masala", "Vegetable curry"),
    ("Payasam", "Sambar"),
]

V3_BASELINE = [
    (REPO_ROOT / "Food_Detection" / "DataSet" / "Version3 Used Data", 24913, 2525458814, 1795782823.684),
    (REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version3", 1, 22692202, 1795852076.810),
    (REPO_ROOT / "Incredient_Identification" / "DataSet" / "Version3 Used Data", 8, 1348238, 1795855526.527),
    (REPO_ROOT / "Incredient_Identification" / "Models" / "Ingredient Identification" / "Version3", 1, 1159429, 1795856099.929),
]

REQUIRED_CKPT_KEYS = {
    "format_version",
    "backend",
    "arch",
    "state_dict",
    "num_classes",
    "class_names",
    "idx_to_yolo_cls",
    "img_size",
    "norm_mean",
    "norm_std",
    "temperature",
    "val_acc",
    "epoch",
}


def _load_v4_names() -> dict[int, str]:
    with open(V4_DATASET_DIR / "dataset.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {int(k): str(v) for k, v in data["names"].items()}


def _strip_ipython_magics(cell_source: str) -> str:
    """Convert IPython shell/magic lines into harmless comments before AST parsing."""
    cleaned_lines = []
    for line in cell_source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            cleaned_lines.append("# " + line)
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _create_temp_stage2_checkpoint(
    ckpt_path: Path,
    class_names: list[str],
    arch: str = "mobilenet_v3_large",
    backend: str = "torchvision",
    forced_class_idx: int | None = None,
    val_acc: float = 0.72,
) -> dict:
    """Build a valid Stage-2 checkpoint on disk without touching production Models/."""
    from Food_Detection.stage2_crop_classifier import build_classifier_model

    num_classes = len(class_names)
    if backend == "torchvision":
        model = build_classifier_model("torchvision", arch, num_classes=num_classes, pretrained=False)
        if forced_class_idx is not None:
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                # Set the final linear layer bias for forced_class_idx high so softmax > 0.99
                last_linear = None
                for mod in model.modules():
                    if isinstance(mod, torch.nn.Linear) and mod.out_features == num_classes:
                        last_linear = mod
                if last_linear is not None and last_linear.bias is not None:
                    last_linear.bias[forced_class_idx] = 12.0
        state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    else:
        state_dict = {"dummy.weight": torch.zeros(1)}

    ckpt = {
        "format_version": 1,
        "backend": backend,
        "arch": arch,
        "state_dict": state_dict,
        "num_classes": num_classes,
        "class_names": list(class_names),
        "idx_to_yolo_cls": {i: i for i in range(num_classes)},
        "img_size": 224,
        "norm_mean": [0.485, 0.456, 0.406],
        "norm_std": [0.229, 0.224, 0.225],
        "temperature": 1.0,
        "val_acc": float(val_acc),
        "epoch": 1,
    }
    torch.save(ckpt, ckpt_path)
    return ckpt


def _import_app_quietly():
    """Import app.py cleanly while suppressing Streamlit bare-mode ScriptRunContext warnings."""
    st_logger = logging.getLogger("streamlit")
    prev_level = st_logger.level
    st_logger.setLevel(logging.ERROR)
    try:
        if "app" in sys.modules:
            return sys.modules["app"]
        return importlib.import_module("app")
    finally:
        st_logger.setLevel(prev_level)


# ==============================================================================
# 1. SYNTAX & IMPORT CHECKS
# ==============================================================================
class Test01SyntaxAndNotebook(unittest.TestCase):
    def test_py_compile_all_deliverable_scripts(self):
        targets = [
            APP_PATH,
            STAGE2_MODULE_PATH,
            BUILD_CROPS_SCRIPT,
            TRAIN_CROPS_SCRIPT,
            DIAGNOSE_SCRIPT,
            REBALANCE_SCRIPT,
        ]
        for path in targets:
            with self.subTest(file=str(path)):
                self.assertTrue(path.is_file(), f"Missing deliverable file: {path}")
                with tempfile.TemporaryDirectory() as tmpdir:
                    cfile = Path(tmpdir) / f"{path.stem}.pyc"
                    py_compile.compile(str(path), cfile=str(cfile), doraise=True)

    def test_stage2_module_imports_without_streamlit_side_effects(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import Food_Detection.stage2_crop_classifier as s2; "
            "assert 'streamlit' not in sys.modules, 'streamlit imported unexpectedly'; "
            "assert hasattr(s2, 'build_classifier_model')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")

    def test_colab_notebook_nbformat4_and_cell_ast_valid(self):
        self.assertTrue(COLAB_NOTEBOOK_PATH.is_file(), f"Missing notebook: {COLAB_NOTEBOOK_PATH}")
        with open(COLAB_NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)

        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreater(len(cells), 0, "Notebook has no cells")

        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreater(len(code_cells), 0, "Notebook has no code cells")

        full_code_text = []
        for idx, cell in enumerate(code_cells):
            src = cell.get("source", "")
            if isinstance(src, list):
                src = "".join(src)
            full_code_text.append(src)
            cleaned = _strip_ipython_magics(src)
            try:
                ast.parse(cleaned)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in notebook code cell #{idx}: {exc}\n--- Cell ---\n{src}")

        joined = "\n".join(full_code_text)
        self.assertIn("torchvision", joined)
        self.assertIn("WeightedRandomSampler", joined)
        self.assertIn("food_crop_classifier_v4_best.pt", joined)
        self.assertIn("build_crop_classifier_dataset.py", joined)
        self.assertIn("stage2_crop_classifier", joined)


# ==============================================================================
# 2. CROP DATASET VERIFICATION
# ==============================================================================
class Test02CropDataset(unittest.TestCase):
    def test_crop_dataset_metadata_parity_and_balance(self):
        self.assertTrue(V4_CROP_DIR.is_dir(), f"Missing crop dataset dir: {V4_CROP_DIR}")
        stats_path = V4_CROP_DIR / "stats.json"
        class_map_path = V4_CROP_DIR / "class_map.json"
        self.assertTrue(stats_path.is_file(), f"Missing stats.json: {stats_path}")
        self.assertTrue(class_map_path.is_file(), f"Missing class_map.json: {class_map_path}")

        with open(class_map_path, "r", encoding="utf-8") as f:
            cmap = json.load(f)
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        v4_names = _load_v4_names()
        self.assertEqual(cmap.get("nc"), 203)
        for req_key in ("yolo_id_to_name", "name_to_yolo_id", "yolo_id_to_folder", "folder_to_yolo_id"):
            self.assertIn(req_key, cmap)

        yolo_id_to_name = {int(k): v for k, v in cmap["yolo_id_to_name"].items()}
        self.assertEqual(yolo_id_to_name, v4_names)
        self.assertEqual(len(cmap["folder_to_yolo_id"]), 203)

        # Verify alphabetical folder order matches 0..202 1-to-1
        train_dir = V4_CROP_DIR / "train"
        self.assertTrue(train_dir.is_dir())
        train_folders = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
        self.assertEqual(len(train_folders), 203, "train must contain all 203 class folders")
        for idx, folder in enumerate(train_folders):
            self.assertTrue(folder.startswith(f"{idx:03d}_"), f"Folder {folder} does not start with {idx:03d}_")
            self.assertEqual(int(cmap["folder_to_yolo_id"][folder]), idx)

        # Verify stats.json schema and outlier/balance constraints
        self.assertIn("splits", stats, "stats.json must contain top-level 'splits' key")
        splits_stats = stats["splits"]
        for split in ("train", "val", "test"):
            self.assertIn(split, splits_stats)
            s = splits_stats[split]
            for k in ("raw_boxes", "dropped_tiny", "dropped_huge", "dropped_invalid", "kept_crops", "min_per_class", "max_per_class", "imbalance_ratio", "per_class_counts"):
                self.assertIn(k, s, f"stats['splits']['{split}'] missing key '{k}'")

        self.assertEqual(splits_stats["train"]["dropped_tiny"], 50)
        self.assertEqual(splits_stats["train"]["dropped_huge"], 263)
        self.assertEqual(splits_stats["val"]["dropped_tiny"], 1)
        self.assertEqual(splits_stats["val"]["dropped_huge"], 34)
        self.assertEqual(splits_stats["test"]["dropped_tiny"], 0)
        self.assertEqual(splits_stats["test"]["dropped_huge"], 32)
        self.assertLessEqual(splits_stats["train"]["max_per_class"], 250)
        self.assertGreaterEqual(splits_stats["train"]["min_per_class"], 1)

        # Verify actual filesystem counts & sample 224x224 RGB images across splits
        sampled_paths = []
        for split in ("train", "val", "test"):
            split_dir = V4_CROP_DIR / split
            self.assertTrue(split_dir.is_dir())
            folders = [p for p in split_dir.iterdir() if p.is_dir()]
            for folder in folders:
                imgs = list(folder.glob("*.jpg"))
                self.assertGreaterEqual(len(imgs), 1, f"Empty class folder in {split}: {folder.name}")
                if split == "train":
                    self.assertLessEqual(len(imgs), 250, f"Class {folder.name} exceeds 250 train crops")
                if len(sampled_paths) < 30 and imgs:
                    sampled_paths.append(imgs[0])

        self.assertGreaterEqual(len(sampled_paths), 10)
        for img_path in sampled_paths:
            with Image.open(img_path) as im:
                self.assertEqual(im.mode, "RGB", f"{img_path} is not RGB")
                self.assertEqual(im.size, (224, 224), f"{img_path} size {im.size} != (224, 224)")

    def test_build_crop_script_filters_outliers_and_blocks_protected_output(self):
        # 1. Safety guard: refuse to write inside Version4 Used Data or Version3 Used Data
        for unsafe_dir in (
            V4_DATASET_DIR,
            REPO_ROOT / "Food_Detection" / "DataSet" / "Version3 Used Data" / "sub",
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(BUILD_CROPS_SCRIPT),
                    "--input-dir",
                    str(V4_DATASET_DIR),
                    "--output-dir",
                    str(unsafe_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0, f"Safety guard failed to block {unsafe_dir}")

        # 2. Functional outlier-filter test on tiny temporary dataset
        v4_names = _load_v4_names()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_dir = tmp / "in_ds"
            out_dir = tmp / "out_crops"
            for split in ("train", "val", "test"):
                (in_dir / "images" / split).mkdir(parents=True, exist_ok=True)
                (in_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            with open(in_dir / "dataset.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump({"path": in_dir.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "nc": 203, "names": v4_names}, f)

            img = Image.new("RGB", (400, 400), (180, 100, 50))
            for split in ("train", "val", "test"):
                img.save(in_dir / "images" / split / "sample_01.jpg")
                # 4 invalid boxes (nan/inf/out-of-range), 1 tiny (<0.002), 1 huge (>0.85), 1 valid (0.16)
                (in_dir / "labels" / split / "sample_01.txt").write_text(
                    "0 nan 0.5 0.3 0.3\n"
                    "0 0.5 inf 0.3 0.3\n"
                    "inf 0.5 0.5 0.3 0.3\n"
                    "0 1.2 0.5 0.3 0.3\n"
                    "0 0.5 0.5 0.02 0.02\n"
                    "1 0.5 0.5 0.96 0.96\n"
                    "2 0.5 0.5 0.40 0.40\n",
                    encoding="utf-8",
                )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(BUILD_CROPS_SCRIPT),
                    "--input-dir",
                    str(in_dir),
                    "--output-dir",
                    str(out_dir),
                    "--max-per-class",
                    "250",
                    "--img-size",
                    "224",
                    "--min-area",
                    "0.002",
                    "--max-area",
                    "0.85",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")
            with open(out_dir / "stats.json", "r", encoding="utf-8") as f:
                st = json.load(f)
            self.assertIn("splits", st, "stats.json must contain top-level 'splits' key")
            st_splits = st["splits"]
            for split in ("train", "val", "test"):
                self.assertEqual(st_splits[split]["dropped_invalid"], 4)
                self.assertEqual(st_splits[split]["raw_boxes"], 3)
                self.assertEqual(st_splits[split]["dropped_tiny"], 1)
                self.assertEqual(st_splits[split]["dropped_huge"], 1)
                self.assertEqual(st_splits[split]["kept_crops"], 1)


# ==============================================================================
# 3. TRAINER SMOKE TEST & PRODUCTION WEIGHT PROTECTION
# ==============================================================================
class Test03TrainerSmokeAndGuard(unittest.TestCase):
    def _discover_data_dir_flag(self) -> str:
        proc = subprocess.run(
            [sys.executable, str(TRAIN_CROPS_SCRIPT), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"--help failed: {proc.stderr}")
        help_txt = proc.stdout + proc.stderr
        for req_flag in ("--backend", "--arch", "--epochs", "--batch-size", "--lr", "--max-steps", "--dry-run", "--min-val-acc", "--output"):
            self.assertIn(req_flag, help_txt, f"train_crop_classifier.py missing CLI flag {req_flag}")
        for cand in ("--data-dir", "--crop-dir", "--dataset-dir", "--input-dir"):
            if cand in help_txt:
                return cand
        self.fail(f"Could not locate dataset directory CLI option in --help:\n{help_txt}")

    def _build_tiny_crop_dataset(self, root: Path, num_classes: int = 4) -> None:
        v4_names = _load_v4_names()
        yolo_id_to_name = {i: v4_names[i] for i in range(num_classes)}
        name_to_yolo_id = {v4_names[i]: i for i in range(num_classes)}
        yolo_id_to_folder = {}
        folder_to_yolo_id = {}
        for i in range(num_classes):
            safe = "".join(ch for ch in v4_names[i].replace(" ", "_") if ch.isalnum() or ch in ("_", "-"))
            folder = f"{i:03d}_{safe}"
            yolo_id_to_folder[str(i)] = folder
            folder_to_yolo_id[folder] = i
            for split in ("train", "val"):
                d = root / split / folder
                d.mkdir(parents=True, exist_ok=True)
                for j in range(2):
                    im = Image.new("RGB", (224, 224), ((i * 50 + j * 15) % 255, 90, 140))
                    im.save(d / f"crop_{j}.jpg")
        with open(root / "class_map.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "nc": num_classes,
                    "yolo_id_to_name": {str(k): v for k, v in yolo_id_to_name.items()},
                    "name_to_yolo_id": name_to_yolo_id,
                    "yolo_id_to_folder": yolo_id_to_folder,
                    "folder_to_yolo_id": folder_to_yolo_id,
                },
                f,
                indent=2,
            )

    def test_trainer_dry_run_writes_valid_checkpoint_to_scratch(self):
        data_flag = self._discover_data_dir_flag()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            crop_dir = tmp / "tiny_crops"
            out_ckpt = tmp / "scratch_stage2.pt"
            self._build_tiny_crop_dataset(crop_dir, num_classes=4)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_CROPS_SCRIPT),
                    data_flag,
                    str(crop_dir),
                    "--backend",
                    "torchvision",
                    "--arch",
                    "mobilenet_v3_large",
                    "--epochs",
                    "1",
                    "--batch-size",
                    "2",
                    "--max-steps",
                    "2",
                    "--dry-run",
                    "--min-val-acc",
                    "0.0",
                    "--output",
                    str(out_ckpt),
                ],
                cwd=str(REPO_ROOT),
                env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, f"Trainer smoke run failed:\nstderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertTrue(out_ckpt.is_file(), "Scratch checkpoint was not created")

            ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
            self.assertIsInstance(ckpt, dict)
            missing = REQUIRED_CKPT_KEYS - set(ckpt.keys())
            self.assertFalse(missing, f"Checkpoint missing required keys: {missing}")
            self.assertEqual(ckpt["backend"], "torchvision")
            self.assertEqual(ckpt["arch"], "mobilenet_v3_large")
            self.assertEqual(ckpt["num_classes"], len(ckpt["class_names"]))
            self.assertEqual(len(ckpt["idx_to_yolo_cls"]), ckpt["num_classes"])
            self.assertGreaterEqual(float(ckpt["temperature"]), 0.1)
            self.assertIsInstance(ckpt["state_dict"], dict)

    def test_trainer_refuses_unconverged_production_checkpoint_and_prod_not_polluted(self):
        # 1. Verify production file is either absent or valid (never unconverged junk)
        if V4_STAGE2_WEIGHTS.exists():
            ckpt = torch.load(V4_STAGE2_WEIGHTS, map_location="cpu", weights_only=False)
            self.assertIsInstance(ckpt, dict)
            self.assertFalse(REQUIRED_CKPT_KEYS - set(ckpt.keys()))
            self.assertGreaterEqual(float(ckpt["val_acc"]), 0.50, "Production Stage-2 weights appear unconverged!")
            self.assertEqual(int(ckpt["num_classes"]), 203)

        # 2. Verify trainer refuses to write unconverged weights to food_crop_classifier_v4_best.pt
        data_flag = self._discover_data_dir_flag()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            crop_dir = tmp / "tiny_crops"
            self._build_tiny_crop_dataset(crop_dir, num_classes=4)
            # Test against production path only when absent, otherwise a temp path named food_crop_classifier_v4_best.pt
            target_out = V4_STAGE2_WEIGHTS if not V4_STAGE2_WEIGHTS.exists() else (tmp / "food_crop_classifier_v4_best.pt")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_CROPS_SCRIPT),
                    data_flag,
                    str(crop_dir),
                    "--backend",
                    "torchvision",
                    "--arch",
                    "mobilenet_v3_large",
                    "--epochs",
                    "1",
                    "--batch-size",
                    "2",
                    "--max-steps",
                    "2",
                    "--min-val-acc",
                    "0.99",
                    "--output",
                    str(target_out),
                ],
                cwd=str(REPO_ROOT),
                env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
                capture_output=True,
                text=True,
                timeout=120,
            )
            if target_out == V4_STAGE2_WEIGHTS:
                self.assertFalse(V4_STAGE2_WEIGHTS.exists(), "Unconverged weights polluted production path!")
            else:
                self.assertFalse(target_out.exists(), "Trainer wrote unconverged weights despite val_acc < min_val_acc!")
            self.assertNotEqual(proc.returncode, 0, "Expected non-zero exit when refusing unconverged production save")


# ==============================================================================
# 4. STAGE-2 MODULE UNIT TESTS, APP.PY E2E, & DIAGNOSTIC RUNNER
# ==============================================================================
class Test04Stage2InferenceAppAndDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v4_names = _load_v4_names()
        cls.class_names = [cls.v4_names[i] for i in range(203)]

    def test_constants_and_build_classifier_model(self):
        from Food_Detection.stage2_crop_classifier import (
            CONFUSED_DISH_CLASSES,
            CROP_CLASSIFIER_CANDIDATES,
            build_classifier_model,
        )

        self.assertIn("Food_Detection/Models/Food Detection/Version4/food_crop_classifier_v4_best.pt", CROP_CLASSIFIER_CANDIDATES)
        for cls_name in ("Vegetable curry", "Poriyal", "Sambar", "Dal", "Rasam", "Tomato chutney", "Appalam"):
            self.assertIn(cls_name, CONFUSED_DISH_CLASSES)

        m = build_classifier_model("torchvision", "mobilenet_v3_large", num_classes=203, pretrained=False)
        m.eval()
        with torch.no_grad():
            out = m(torch.zeros(1, 3, 224, 224))
        self.assertEqual(tuple(out.shape), (1, 203))

        with self.assertRaises(ImportError):
            build_classifier_model("timm", "convnext_small.fb_in22k_ft_in1k", num_classes=203, pretrained=False)

    def test_extract_padded_crop_padding_and_clamping(self):
        from Food_Detection.stage2_crop_classifier import extract_padded_crop

        img = Image.new("RGB", (400, 400), (120, 80, 40))
        interior = extract_padded_crop(img, (100.0, 100.0, 200.0, 200.0), pad_frac=0.10)
        self.assertEqual(interior.mode, "RGB")
        self.assertEqual(interior.size, (120, 120))

        edge = extract_padded_crop(img, (0.0, 0.0, 50.0, 50.0), pad_frac=0.10)
        self.assertEqual(edge.mode, "RGB")
        self.assertEqual(edge.size, (55, 55))

        tiny = extract_padded_crop(img, (399.8, 399.8, 400.0, 400.0), pad_frac=0.10)
        self.assertGreaterEqual(tiny.size[0], 1)
        self.assertGreaterEqual(tiny.size[1], 1)

    def test_load_crop_classifier_with_status_variants(self):
        from Food_Detection.stage2_crop_classifier import (
            load_crop_classifier_bundle,
            load_crop_classifier_with_status,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Absent
            bundle, status, msg = load_crop_classifier_with_status(str(tmp / "does_not_exist.pt"))
            self.assertIsNone(bundle)
            self.assertEqual(status, "absent")
            self.assertIsInstance(msg, str)

            # Corrupt file -> error
            corrupt = tmp / "corrupt.pt"
            corrupt.write_bytes(b"not a valid torch zip checkpoint")
            bundle, status, msg = load_crop_classifier_with_status(str(corrupt))
            self.assertIsNone(bundle)
            self.assertEqual(status, "error")

            # Missing timm backend -> error
            timm_ckpt = tmp / "timm_ckpt.pt"
            _create_temp_stage2_checkpoint(timm_ckpt, self.class_names, arch="convnext_small.fb_in22k_ft_in1k", backend="timm")
            bundle, status, msg = load_crop_classifier_with_status(str(timm_ckpt))
            self.assertIsNone(bundle)
            self.assertEqual(status, "error")

            # Valid torchvision checkpoint -> loaded
            valid_ckpt = tmp / "valid_tv.pt"
            _create_temp_stage2_checkpoint(valid_ckpt, self.class_names, arch="mobilenet_v3_large", backend="torchvision")
            bundle, status, msg = load_crop_classifier_with_status(str(valid_ckpt))
            self.assertEqual(status, "loaded", msg)
            self.assertIsNotNone(bundle)
            for k in ("model", "backend", "arch", "class_names", "name_to_idx", "idx_to_yolo_cls", "img_size", "norm_mean", "norm_std", "temperature", "val_acc", "model_path", "device"):
                self.assertIn(k, bundle)
            self.assertIsNotNone(load_crop_classifier_bundle(str(valid_ckpt)))

    def test_classify_crop_stage2_and_fuse_rules(self):
        from Food_Detection.stage2_crop_classifier import (
            classify_crop_stage2,
            fuse_stage1_stage2,
            load_crop_classifier_bundle,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "s2.pt"
            # Force class 21 ("Sambar")
            _create_temp_stage2_checkpoint(ckpt_path, self.class_names, forced_class_idx=21)
            bundle = load_crop_classifier_bundle(str(ckpt_path))
            self.assertIsNotNone(bundle)

            img = Image.new("RGB", (320, 320), (200, 140, 60))
            res = classify_crop_stage2(bundle, img, (40, 40, 260, 260), pad_frac=0.10)
            self.assertEqual(res["s2_idx"], 21)
            self.assertEqual(res["s2_yolo_cid"], 21)
            self.assertEqual(res["s2_name"], "Sambar")
            self.assertGreater(res["s2_conf"], 0.95)
            self.assertEqual(res["probs"].shape, (203,))
            self.assertAlmostEqual(float(res["probs"].sum()), 1.0, places=4)

            # Regression: raw bundle dict with string keys in idx_to_yolo_cls (e.g. JSON-deserialized)
            ckpt_str = Path(tmpdir) / "s2_str.pt"
            _create_temp_stage2_checkpoint(ckpt_str, self.class_names, forced_class_idx=5)
            str_bundle = load_crop_classifier_bundle(str(ckpt_str))
            self.assertIsNotNone(str_bundle)
            raw_str_bundle = dict(str_bundle)
            raw_str_bundle["idx_to_yolo_cls"] = {"5": 197}
            res_str = classify_crop_stage2(raw_str_bundle, img, (40, 40, 260, 260), pad_frac=0.10)
            self.assertEqual(res_str["s2_idx"], 5)
            self.assertEqual(res_str["s2_yolo_cid"], 197)

        name_to_idx = {name: i for i, name in enumerate(self.class_names)}

        def make_s2(cid: int, conf: float, yolo_name: str | None = None, yolo_prob: float = 0.05) -> dict:
            probs = np.full(203, 0.001, dtype=np.float32)
            probs[cid] = conf
            if yolo_name is not None and name_to_idx[yolo_name] != cid:
                probs[name_to_idx[yolo_name]] = yolo_prob
            return {
                "s2_idx": cid,
                "s2_yolo_cid": cid,
                "s2_name": self.class_names[cid],
                "s2_conf": conf,
                "probs": probs,
            }

        # 1. bundle=None + s2_conf >= 0.55 override
        fcid, fname, fconf, used = fuse_stage1_stage2(23, "Dal", 0.70, make_s2(21, 0.65), bundle=None, name_to_idx=name_to_idx)
        self.assertEqual((fcid, fname, used), (21, "Sambar", True))
        self.assertEqual(used, (fcid != 23))
        self.assertAlmostEqual(fconf, min(1.0, 0.25 * 0.70 + 0.75 * 0.65), places=5)

        # 2. Agreement -> used_stage2 == False, agreement confidence boost
        fcid, fname, fconf, used = fuse_stage1_stage2(21, "Sambar", 0.60, make_s2(21, 0.80), bundle=None, name_to_idx=name_to_idx)
        self.assertEqual((fcid, fname, used), (21, "Sambar", False))
        self.assertAlmostEqual(fconf, min(1.0, 0.40 * 0.60 + 0.60 * max(0.60, 0.80)), places=5)

        # 3. yolo_conf < 0.78 and s2_conf >= 0.35 -> override
        fcid, fname, fconf, used = fuse_stage1_stage2(0, "Idli", 0.60, make_s2(7, 0.40), bundle=None, name_to_idx=name_to_idx)
        self.assertEqual((fcid, fname, used), (7, "Appam", True))

        # 4. Confused-class override even when yolo_conf >= 0.78 if 0.35 <= s2_conf < 0.55 and margin > 0.10
        fcid, fname, fconf, used = fuse_stage1_stage2(
            25, "Poriyal", 0.85, make_s2(32, 0.45, yolo_name="Poriyal", yolo_prob=0.10),
            bundle=None, name_to_idx=name_to_idx,
        )
        self.assertEqual((fcid, fname, used), (32, "Vegetable curry", True))

        # 5. High-confidence YOLO & low Stage-2 confidence -> keep YOLO
        fcid, fname, fconf, used = fuse_stage1_stage2(0, "Idli", 0.88, make_s2(7, 0.25), bundle=None, name_to_idx=name_to_idx)
        self.assertEqual((fcid, fname, used), (0, "Idli", False))
        self.assertAlmostEqual(fconf, 0.88, places=5)

        # 6. Non-V4 yolo_names (e.g. 231 V3 classes) must skip V4 Stage-2 relabeling
        v3_names = {i: f"V3_{i}" for i in range(231)}
        mock_bundle = {"class_names": self.class_names, "name_to_idx": name_to_idx}
        fcid, fname, fconf, used = fuse_stage1_stage2(
            10, "V3_10", 0.50, make_s2(21, 0.95), bundle=mock_bundle, yolo_names=v3_names
        )
        self.assertEqual((fcid, fname, fconf, used), (10, "V3_10", 0.50, False))

    def test_app_integration_contract_and_end_to_end_sample_images(self):
        # Verify app.py structure via AST/source without relying on UI execution
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("stage2_crop_classifier", src)
        self.assertIn("load_crop_classifier_state", src)
        self.assertIn("load_crop_classifier", src)
        self.assertIn("crop_classifier=crop_classifier if \"Version4\" in selected_model_path else None", src)

        app = _import_app_quietly()
        sig = inspect.signature(app.run_food_detection)
        params = list(sig.parameters.keys())
        self.assertEqual(params[:7], ["yolo_model", "pil_img", "conf_thresh", "iou_thresh", "multi_food", "shape_seg", "imgsz"])
        self.assertIn("crop_classifier", sig.parameters)
        self.assertIsNone(sig.parameters["crop_classifier"].default)

        from ultralytics import YOLO
        from Food_Detection.stage2_crop_classifier import load_crop_classifier_bundle
        from Incredient_Identification.ingredient_predictor import predict_with_model

        self.assertTrue(V4_YOLO_WEIGHTS.is_file(), f"Missing V4 YOLO weights: {V4_YOLO_WEIGHTS}")
        yolo_model = YOLO(str(V4_YOLO_WEIGHTS))
        s2_bundle = None
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = Path(tmpdir) / "e2e_stage2.pt"
                _create_temp_stage2_checkpoint(ckpt_path, self.class_names, forced_class_idx=21)
                s2_bundle = load_crop_classifier_bundle(str(ckpt_path))
                self.assertIsNotNone(s2_bundle)

                for split, fname in SAMPLE_TEST_IMAGES:
                    img_path = V4_DATASET_DIR / "images" / split / fname
                    self.assertTrue(img_path.is_file(), f"Missing sample image: {img_path}")
                    pil_img = Image.open(img_path).convert("RGB")

                    # Mode A: Fallback single-stage (crop_classifier=None, backward-compatible 7-arg call)
                    ann_fb, items_fb = app.run_food_detection(yolo_model, pil_img, 0.29, 0.45, True, False, 800)
                    self.assertIsInstance(ann_fb, np.ndarray)
                    self.assertEqual(ann_fb.shape[2], 3)
                    self.assertGreater(len(items_fb), 0, f"Fallback returned 0 items on {fname}")
                    for dish_name, conf_pct in items_fb:
                        self.assertIsInstance(dish_name, str)
                        self.assertGreater(conf_pct, 0.0)
                        pred = predict_with_model(dish_name)
                        self.assertIsNotNone(pred, f"Ingredient V4 returned None for {dish_name}")
                        self.assertIn("nutrition", pred)

                    # Mode B: Stage-2 active mode
                    ann_s2, items_s2 = app.run_food_detection(
                        yolo_model, pil_img, 0.29, 0.45, multi_food=True, shape_seg=False, imgsz=800, crop_classifier=s2_bundle
                    )
                    self.assertIsInstance(ann_s2, np.ndarray)
                    self.assertGreater(len(items_s2), 0, f"Stage-2 mode returned 0 items on {fname}")
                    for dish_name, conf_pct in items_s2:
                        self.assertEqual(dish_name, "Sambar", f"Expected forced Stage-2 override to Sambar on {fname}")
                        pred = predict_with_model(dish_name)
                        self.assertIsNotNone(pred)
                        self.assertIn("predicted_ingredients", pred)
        finally:
            del yolo_model
            del s2_bundle
            gc.collect()

    def test_diagnose_v4_confusion_cli_single_and_two_stage(self):
        self.assertTrue(DIAGNOSE_SCRIPT.is_file(), f"Missing diagnostic script: {DIAGNOSE_SCRIPT}")
        gc.collect()
        sub_env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

        # Single-stage baseline smoke run (--no-stage2 --max-images 4)
        proc_base = subprocess.run(
            [sys.executable, str(DIAGNOSE_SCRIPT), "--no-stage2", "--max-images", "4"],
            cwd=str(REPO_ROOT),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc_base.returncode, 0, f"stderr: {proc_base.stderr}\nstdout: {proc_base.stdout}")
        self.assertIn("correct=", proc_base.stdout)
        self.assertIn("wrong_name=", proc_base.stdout)

        # Two-stage diagnostic smoke run with temporary Stage-2 checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "diag_stage2.pt"
            _create_temp_stage2_checkpoint(ckpt_path, self.class_names, forced_class_idx=21)
            proc_s2 = subprocess.run(
                [
                    sys.executable,
                    str(DIAGNOSE_SCRIPT),
                    "--stage2-weights",
                    str(ckpt_path),
                    "--max-images",
                    "4",
                ],
                cwd=str(REPO_ROOT),
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc_s2.returncode, 0, f"stderr: {proc_s2.stderr}\nstdout: {proc_s2.stdout}")
            self.assertIn("correct=", proc_s2.stdout)


# ==============================================================================
# 5. OPTION 2 REBALANCE VERIFICATION (Version5 Used Data)
# ==============================================================================
class Test05Version5Rebalance(unittest.TestCase):
    def test_rebalance_safety_guard_blocks_protected_output(self):
        for unsafe_dir in (
            V4_DATASET_DIR,
            REPO_ROOT / "Food_Detection" / "DataSet" / "Version3 Used Data" / "sub",
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REBALANCE_SCRIPT),
                    "--input-dir",
                    str(V4_DATASET_DIR),
                    "--output-dir",
                    str(unsafe_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0, f"Safety guard failed to block {unsafe_dir}")

    def test_version5_dataset_yaml_parity_clean_boxes_balance_and_samples(self):
        self.assertTrue(V5_DATASET_DIR.is_dir(), f"Missing Version5 Used Data: {V5_DATASET_DIR}")
        yaml_path = V5_DATASET_DIR / "dataset.yaml"
        self.assertTrue(yaml_path.is_file(), f"Missing Version5 dataset.yaml: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            v5_cfg = yaml.safe_load(f)

        v4_names = _load_v4_names()
        self.assertEqual(v5_cfg.get("nc"), 203)
        self.assertEqual({int(k): str(v) for k, v in v5_cfg["names"].items()}, v4_names)
        self.assertEqual(v5_cfg.get("train"), "images/train")
        self.assertEqual(v5_cfg.get("val"), "images/val")
        self.assertEqual(v5_cfg.get("test"), "images/test")
        self.assertNotIn("\\", str(v5_cfg.get("path", "")), "dataset.yaml path must use POSIX forward slashes")

        train_cls_counts = Counter()
        train_v4_rot_imgs = 0
        for split in ("train", "val", "test"):
            img_dir = V5_DATASET_DIR / "images" / split
            lbl_dir = V5_DATASET_DIR / "labels" / split
            self.assertTrue(img_dir.is_dir())
            self.assertTrue(lbl_dir.is_dir())

            img_stems = {p.stem: p for p in img_dir.glob("*.jpg")}
            lbl_stems = {p.stem: p for p in lbl_dir.glob("*.txt")}
            self.assertEqual(set(img_stems.keys()), set(lbl_stems.keys()), f"{split} image-label stem mismatch")
            self.assertGreater(len(img_stems), 0)

            for stem, lp in lbl_stems.items():
                if split == "train" and stem.startswith("v4_rot_"):
                    train_v4_rot_imgs += 1
                try:
                    raw_text = lp.read_text(encoding="utf-8")
                except OSError:
                    raw_text = lp.read_text(encoding="utf-8")
                lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                self.assertGreater(len(lines), 0, f"Zero-box label file in {split}: {lp.name}")
                for ln in lines:
                    parts = ln.split()
                    self.assertEqual(len(parts), 5, f"Malformed box line in {lp}: {ln}")
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    self.assertTrue(0 <= cid < 203, f"Invalid cid {cid} in {lp}")
                    self.assertTrue(0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0, f"Out-of-bounds center in {lp}")
                    self.assertGreater(bw, 0.0)
                    self.assertGreater(bh, 0.0)
                    area = bw * bh
                    self.assertGreaterEqual(area, 0.002, f"Tiny outlier box ({area:.5f}) in {split}/{lp.name}")
                    self.assertLessEqual(area, 0.85, f"Huge outlier box ({area:.5f}) in {split}/{lp.name}")
                    if split == "train":
                        train_cls_counts[cid] += 1

        # All 203 classes retained & max/min ratio <= 6.5x
        self.assertEqual(len(train_cls_counts), 203, "Version5 train did not retain all 203 classes")
        min_cnt = min(train_cls_counts.values())
        max_cnt = max(train_cls_counts.values())
        self.assertGreater(min_cnt, 0)
        self.assertLessEqual(max_cnt / min_cnt, 6.5, f"Train imbalance too high: {max_cnt}/{min_cnt} = {max_cnt/min_cnt:.2f}x")
        self.assertLess(train_v4_rot_imgs, 700, f"Expected v4_rot_* reduction, got {train_v4_rot_imgs}")

        # All 4 sample test images must remain in val/test
        for split, fname in SAMPLE_TEST_IMAGES:
            self.assertTrue((V5_DATASET_DIR / "images" / split / fname).is_file(), f"Missing sample image in V5 {split}: {fname}")
            self.assertTrue((V5_DATASET_DIR / "labels" / split / f"{Path(fname).stem}.txt").is_file())

    def test_rebalance_audit_report_schema_and_confused_pairs(self):
        report_path = V5_DATASET_DIR / "rebalance_audit_report.json"
        self.assertTrue(report_path.is_file(), f"Missing audit report: {report_path}")
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        report_text = json.dumps(report)
        for pair_a, pair_b in TOP_13_CONFUSED_PAIRS:
            self.assertIn(pair_a, report_text, f"Missing confused-pair class '{pair_a}' in audit report")
            self.assertIn(pair_b, report_text, f"Missing confused-pair class '{pair_b}' in audit report")

        # Confirm key sections exist (outlier counts, v4_rot stats, dedup/overlap, per-class counts)
        self.assertTrue(any("outlier" in k.lower() or "tiny" in report_text.lower() for k in report.keys()))
        self.assertIn("v4_rot", report_text)


# ==============================================================================
# 6. VERSION 3 IMMUTABILITY & VERSION 4 READ-ONLY BASELINE
# ==============================================================================
class Test06ImmutabilityAndReadOnlyBaselines(unittest.TestCase):
    def test_version3_datasets_and_models_completely_unmodified(self):
        for path, exp_count, exp_bytes, exp_max_mtime in V3_BASELINE:
            with self.subTest(path=str(path)):
                self.assertTrue(path.is_dir(), f"Missing Version 3 directory: {path}")
                count = 0
                total_bytes = 0
                max_mtime = 0.0
                for root, _, files in os.walk(path):
                    for fn in files:
                        st = os.stat(os.path.join(root, fn))
                        count += 1
                        total_bytes += st.st_size
                        if st.st_mtime > max_mtime:
                            max_mtime = st.st_mtime
                self.assertEqual(count, exp_count, f"File count changed for {path}")
                self.assertEqual(total_bytes, exp_bytes, f"Total bytes changed for {path}")
                self.assertLess(abs(max_mtime - exp_max_mtime), 0.002, f"Max mtime changed for {path}: {max_mtime} vs {exp_max_mtime}")

    def test_version4_models_and_ingredient_module_intact(self):
        self.assertTrue(V4_YOLO_WEIGHTS.is_file())
        self.assertEqual(V4_YOLO_WEIGHTS.stat().st_size, 121742928)
        self.assertTrue(V4_ING_WEIGHTS.is_file())
        self.assertTrue((REPO_ROOT / "Incredient_Identification" / "ingredient_predictor.py").is_file())


if __name__ == "__main__":
    unittest.main()
