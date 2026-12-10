"""
Comprehensive Version 6 Acceptance & Regression Test Suite (Milestone M4).

Verifies:
  1. V6 YOLO Dataset (`Food_Detection/DataSet/Version6 Used Data/`):
     - nc=233, exact canonical 0..232 names, POSIX path in dataset.yaml
     - 1:1 image-to-label pairing, 0 empty/corrupt boxes, 0.002 <= bw*bh <= 0.85
     - >= 50 distinct natural images per new class (203..232) across train/val/test
       with zero synthetic inflation and zero cross-split MD5/dHash duplicates
     - Preservation of 4 SAMPLE_TEST_IMAGES + valid M1/M2 build & reannotation reports
  2. V6 Crop Classifier Dataset (`Food_Detection/DataSet/Version6 Crop Classifier Data/`):
     - 233 train folders, all 30 new classes in val & test, 224x224 RGB,
       class_map.json & stats.json parity, max_per_class <= 250
  3. V6 Ingredient & Nutrition Dataset (`Incredient_Identification/DataSet/Version6 Used Data/`):
     - 8 aligned files, num_foods=233 matching YOLO 0..232 1-to-1, Pesarattu at id 219
     - Both main_ingredients & ingredients populated, Home & Hotel recipes and
       macro/micronutrients for all 30 new classes
  4. V6 Scripts & Notebooks:
     - py_compile on all V6 scripts & inference modules
     - nbformat == 4 + valid Python AST for all 3 V6 Colab notebooks
     - train_crop_classifier_v6.py --dry-run & production guard (protects V6 & V4)
     - build_crop_classifier_dataset_v6.py safety guard & diagnose_v6_confusion.py CLI
  5. V6-First + V4/3/2/1 Fallback Inference Integration:
     - stage2_crop_classifier.py (V6-first candidates, 30 new confused classes, 233-class model, mismatch guard)
     - ingredient_predictor.py (V6-first paths, 30 new classes, 10 South Indian aliases, dual-schema fallback, V4/V3 fallback)
     - app.py (V6-first candidate lists, V6/V4/V3 Stage-2 gating, V4 YOLO fallback when V6 weights absent)
  6. Strict Immutability of Version 3, Version 4, and Version 5 datasets, models, scripts, and notebooks.
"""

from __future__ import annotations

import ast
import hashlib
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
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Directories & artifacts
V5_YOLO_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version5 Used Data"
V6_YOLO_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version6 Used Data"
V6_CROP_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version6 Crop Classifier Data"
V6_ING_DIR = REPO_ROOT / "Incredient_Identification" / "DataSet" / "Version6 Used Data"

FD_V6_CODE_DIR = REPO_ROOT / "Food_Detection" / "Converting Code Files" / "Version6"
FD_V6_NB_DIR = REPO_ROOT / "Food_Detection" / "NoteBooks" / "Food Detection" / "Version6"
ING_V6_CODE_DIR = REPO_ROOT / "Incredient_Identification" / "Converting Code Files" / "Version6"
ING_V6_NB_DIR = REPO_ROOT / "Incredient_Identification" / "NoteBooks" / "Ingredient Identification" / "Version6"

STAGE2_MODULE_PATH = REPO_ROOT / "Food_Detection" / "stage2_crop_classifier.py"
ING_MODULE_PATH = REPO_ROOT / "Incredient_Identification" / "ingredient_predictor.py"
APP_PATH = REPO_ROOT / "app.py"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

SAMPLE_TEST_IMAGES = [
    ("test", "v3_bananaleaf_0219.jpg"),
    ("val", "v3_bananaleaf_0230.jpg"),
    ("test", "v3_platter_0001.jpg"),
    ("val", "v3_platter_0003.jpg"),
]

NEW_30_CLASSES: dict[int, str] = {
    203: "Pickle",
    204: "Inji puli",
    205: "Banana chips",
    206: "Sharkara varatti",
    207: "Pachadi",
    208: "Pulissery",
    209: "Vathal kuzhambu",
    210: "Erissery",
    211: "Olan",
    212: "Keerai poriyal",
    213: "Potato poriyal",
    214: "Vazhakkai varuval",
    215: "Podi",
    216: "Uttapam",
    217: "Paniyaram",
    218: "Rava dosa",
    219: "Pesarattu",
    220: "Tamarind rice",
    221: "Coconut rice",
    222: "Bisibelebath",
    223: "Kothu parotta",
    224: "Curd vada",
    225: "Set dosa",
    226: "Mirchi bajji",
    227: "Punugulu",
    228: "Pappu",
    229: "Rava kesari",
    230: "Mysore pak",
    231: "Unniyappam",
    232: "Kozhukattai",
}

SOUTH_INDIAN_ALIASES = [
    ("Mor kuzhambu", "Pulissery"),
    ("Upperi", "Banana chips"),
    ("Puliyodharai", "Tamarind rice"),
    ("Pulihora", "Tamarind rice"),
    ("Thengai sadam", "Coconut rice"),
    ("Thayir vadai", "Curd vada"),
    ("Kuzhi paniyaram", "Paniyaram"),
    ("Modak", "Kozhukattai"),
    ("Kesari", "Rava kesari"),
    ("Avakkai", "Pickle"),
]

# Baseline manifest snapshots for V3 / V4 / V5 immutability verification
IMMUTABILITY_BASELINES = [
    (
        REPO_ROOT / "Food_Detection" / "DataSet" / "Version3 Used Data",
        24913,
        2525458814,
        {"dataset.yaml": "66fac6e72d25a9be9740ec53255596847198357abda9ece8f6efacc06e1d9368"},
    ),
    (
        REPO_ROOT / "Food_Detection" / "DataSet" / "Version4 Used Data",
        30974,
        3075601794,
        {
            "dataset.yaml": "293e3d7b7474fd3d20ae9e2a1562b9567d3f37e96c38f6c4f42714fabada279c",
            "v4_class_mapping.json": "60c8e48f8fcc2946d84b4c719383a40b33f21a656ba20426841161d8e51a04a2",
        },
    ),
    (
        REPO_ROOT / "Food_Detection" / "DataSet" / "Version4 Crop Classifier Data",
        24385,
        437535488,
        {
            "class_map.json": "8b43e94136e5dee5b585f39fb8f2e2b1f476f1a7128361c51382d93f72b45ac5",
            "stats.json": "95e8f1d6d078e249a426a0cce5b1f30a808ad617c336bcf8a8983589ba0714e0",
        },
    ),
    (
        REPO_ROOT / "Food_Detection" / "DataSet" / "Version5 Used Data",
        25456,
        2481418373,
        {
            "dataset.yaml": "75e3ea00fa243a4afb81dd8f3c4033ba8e125d0002b85eccb6ff4a06af78ef36",
            "rebalance_audit_report.json": "86fc381c026dcabbfac60419893df258098c44c234b985c1e6bc51f4350a7211",
        },
    ),
    (
        REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version3",
        1,
        22692202,
        {"food_detection_v3_best.pt": "af4a01ef3e141a6bba00286cceb9acd631c82db807adab915c7ad2164c7182aa"},
    ),
    (
        REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version4",
        2,
        320304495,
        {
            "food_crop_classifier_v4_best.pt": "82ba8f37bc6bd36c0fb31c6a9bade67078ea72624a1a177517f303a5a9e850c8",
            "food_detection_v4_best.pt": "804bddd7207daedebc29e2da0deef39c6a4f286323af50f95e4896cc24cc6677",
        },
    ),
    (
        REPO_ROOT / "Incredient_Identification" / "DataSet" / "Version3 Used Data",
        8,
        1348238,
        {
            "dataset.yaml": "5b1e46cf852e6b9e70866808c5e39302f9adb659116160889e89269eba7cde01",
            "dishes_ingredients_map_v3.json": "d265189f87cc41c62342b02f773e3f61b14190d525b0128a502a8c468033a275",
        },
    ),
    (
        REPO_ROOT / "Incredient_Identification" / "DataSet" / "Version4 Used Data",
        8,
        1221598,
        {
            "dataset.yaml": "1bcaf296406e420365b092c0990692cb0c8cb9813c38e3adfa5a459f2b756b1c",
            "dishes_ingredients_map_v4.json": "e5b8d8c9f05570d7b70403489822df380874ec41c821fff490228e403829f44d",
        },
    ),
    (
        REPO_ROOT / "Incredient_Identification" / "Models" / "Ingredient Identification" / "Version3",
        1,
        1159429,
        {"ingredient_identification_v3_best.pt": "d78a89c3e74d1de9afc7bf10b3237928e99aa808cc5939553fdd9a7485156daa"},
    ),
    (
        REPO_ROOT / "Incredient_Identification" / "Models" / "Ingredient Identification" / "Version4",
        1,
        1108869,
        {"ingredient_identification_v4_best.pt": "6add912c9e56cddfe28205dd01bf64616b2d74d2e03879b5b9c366adeb67396f"},
    ),
    (
        REPO_ROOT / "Food_Detection" / "NoteBooks" / "Food Detection" / "Version3",
        1,
        24707,
        {"food_detection_v3_training.ipynb": "d22495769dee51f30c8fad982c8c9a3e97f5261e3344cd18a40d9542190b349c"},
    ),
    (
        REPO_ROOT / "Food_Detection" / "NoteBooks" / "Food Detection" / "Version4",
        2,
        54087,
        {
            "food_crop_classifier_v4_training.ipynb": "1846b4567260a258c23d1e30b822f63f835426feae8991f41a2dbbf3f1c08aa4",
            "food_detection_v4_training.ipynb": "d3f362b72e67f8aa559964609ba618c975489e351861de62d9f77eb893a4f9b3",
        },
    ),
    (
        REPO_ROOT / "Incredient_Identification" / "NoteBooks" / "Ingredient Identification" / "Version3",
        1,
        22544,
        {"ingredient_identification_v3_training.ipynb": "275b1569640afcd9c03c0ac4ac4fcd428a291e2fb99ade267e97f1181465969e"},
    ),
    (
        REPO_ROOT / "Incredient_Identification" / "NoteBooks" / "Ingredient Identification" / "Version4",
        1,
        10585,
        {"ingredient_identification_v4_training.ipynb": "b0febf7b609258848c7b8d4c7d4b70f7a4a4df0c7e94c9b14dec6ba7065dcfe6"},
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash_64(path: Path, resampling: Image.Resampling = Image.Resampling.LANCZOS) -> int:
    """Compute 64-bit difference hash (dHash) using Pillow + NumPy."""
    with Image.open(path) as im:
        gray = im.convert("L").resize((9, 8), resampling)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _strip_ipython_magics(cell_source: str) -> str:
    cleaned = []
    for line in cell_source.splitlines():
        if line.lstrip().startswith(("!", "%")):
            cleaned.append("# " + line)
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _load_yaml_names(yaml_path: Path) -> dict[int, str]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {int(k): str(v) for k, v in data["names"].items()}


def _import_app_quietly():
    st_logger = logging.getLogger("streamlit")
    prev_level = st_logger.level
    st_logger.setLevel(logging.ERROR)
    try:
        if "app" in sys.modules:
            return sys.modules["app"]
        return importlib.import_module("app")
    finally:
        st_logger.setLevel(prev_level)


def _create_temp_stage2_checkpoint(
    ckpt_path: Path,
    class_names: list[str],
    arch: str = "mobilenet_v3_large",
    forced_class_idx: int | None = None,
    val_acc: float = 0.75,
) -> dict:
    from Food_Detection.stage2_crop_classifier import build_classifier_model

    num_classes = len(class_names)
    model = build_classifier_model("torchvision", arch, num_classes=num_classes, pretrained=False)
    if forced_class_idx is not None:
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            for mod in model.modules():
                if isinstance(mod, torch.nn.Linear) and mod.out_features == num_classes and mod.bias is not None:
                    mod.bias[forced_class_idx] = 12.0
    ckpt = {
        "format_version": 1,
        "backend": "torchvision",
        "arch": arch,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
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


# ==============================================================================
# 1. V6 YOLO DATASET VERIFICATION
# ==============================================================================
class Test01V6YoloDataset(unittest.TestCase):
    def test_v6_dataset_yaml_233_classes_and_canonical_order(self):
        yaml_path = V6_YOLO_DIR / "dataset.yaml"
        self.assertTrue(yaml_path.is_file(), f"Missing V6 dataset.yaml: {yaml_path}")
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.assertEqual(cfg.get("nc"), 233)
        self.assertEqual(cfg.get("train"), "images/train")
        self.assertEqual(cfg.get("val"), "images/val")
        self.assertEqual(cfg.get("test"), "images/test")
        self.assertNotIn("\\", str(cfg.get("path", "")), "V6 dataset.yaml path must use POSIX forward slashes")

        v5_names = _load_yaml_names(V5_YOLO_DIR / "dataset.yaml")
        v6_names = {int(k): str(v) for k, v in cfg["names"].items()}
        self.assertEqual(set(v6_names.keys()), set(range(233)))
        for cid in range(203):
            self.assertEqual(v6_names[cid], v5_names[cid], f"Mismatch at cid {cid}")
        for cid, cname in NEW_30_CLASSES.items():
            self.assertEqual(v6_names[cid], cname, f"Mismatch at new cid {cid}")

        lower_names = [v.strip().lower() for v in v6_names.values()]
        self.assertEqual(len(set(lower_names)), 233, "Case-insensitive collision in V6 class names")

    def test_v6_pairing_boxes_new_class_counts_dedup_and_samples(self):
        new_class_files: dict[int, list[tuple[str, Path]]] = defaultdict(list)
        new_class_splits: dict[int, Counter] = defaultdict(Counter)

        for split in ("train", "val", "test"):
            img_dir = V6_YOLO_DIR / "images" / split
            lbl_dir = V6_YOLO_DIR / "labels" / split
            self.assertTrue(img_dir.is_dir(), f"Missing {img_dir}")
            self.assertTrue(lbl_dir.is_dir(), f"Missing {lbl_dir}")

            img_stems = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
            lbl_stems = {p.stem: p for p in lbl_dir.glob("*.txt")}
            self.assertEqual(set(img_stems.keys()), set(lbl_stems.keys()), f"1:1 stem mismatch in {split}")
            self.assertGreater(len(img_stems), 0)

            for stem, lp in lbl_stems.items():
                lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertGreater(len(lines), 0, f"Empty label file: {split}/{lp.name}")
                cids_in_img = set()
                for ln in lines:
                    parts = ln.split()
                    self.assertEqual(len(parts), 5, f"Malformed box in {split}/{lp.name}: {ln}")
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    self.assertTrue(0 <= cid < 233, f"Out-of-range cid {cid} in {split}/{lp.name}")
                    self.assertTrue(np.isfinite([xc, yc, bw, bh]).all(), f"Non-finite coords in {split}/{lp.name}")
                    self.assertTrue(0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0, f"Out-of-bounds center in {split}/{lp.name}")
                    self.assertGreater(bw, 0.0)
                    self.assertGreater(bh, 0.0)
                    area = bw * bh
                    self.assertGreaterEqual(area, 0.002, f"Tiny outlier box ({area:.6f}) in {split}/{lp.name}")
                    self.assertLessEqual(area, 0.85, f"Huge outlier box ({area:.6f}) in {split}/{lp.name}")
                    cids_in_img.add(cid)

                # Track collected single-dish natural images for new classes 203..232 (exclude v3_* multi-dish / v4_* augs)
                if stem.startswith("v6_"):
                    for cid in cids_in_img:
                        if cid >= 203:
                            new_class_files[cid].append((split, img_stems[stem]))
                            new_class_splits[cid][split] += 1

        # Verify zero cross-split perceptual near-duplicates (dHash Hamming <= 5) across val/test vs train
        md5_splits: dict[str, set[str]] = defaultdict(set)
        dhash_by_split: dict[str, list[tuple[int, Path]]] = defaultdict(list)
        bilinear_by_cls_split: dict[tuple[int, str], list[tuple[int, Path]]] = defaultdict(list)

        for cid in range(203, 233):
            total_natural = len(new_class_files[cid])
            self.assertGreaterEqual(
                total_natural,
                50,
                f"Class {cid} ({NEW_30_CLASSES[cid]}) has only {total_natural} natural images (< 50)",
            )
            self.assertGreater(new_class_splits[cid]["train"], 0)
            self.assertGreater(new_class_splits[cid]["val"], 0)
            self.assertGreater(new_class_splits[cid]["test"], 0)

            for split, img_p in new_class_files[cid]:
                self.assertNotIn("_rot", img_p.stem.lower())
                self.assertNotIn("aug", img_p.stem.lower())
                md5_splits[_md5(img_p)].add(split)
                dhash_by_split[split].append((_dhash_64(img_p), img_p))
                bilinear_by_cls_split[(cid, split)].append(
                    (_dhash_64(img_p, resampling=Image.Resampling.BILINEAR), img_p)
                )

        for digest, splits in md5_splits.items():
            self.assertEqual(len(splits), 1, f"Cross-split MD5 duplicate ({digest}) across {splits}")

        # Verify zero cross-split perceptual near-duplicates (dHash Hamming <= 5) across val/test vs train
        train_hashes = dhash_by_split["train"]
        for eval_split in ("val", "test"):
            for eh, ep in dhash_by_split[eval_split]:
                for th, tp in train_hashes:
                    dist = _hamming(eh, th)
                    self.assertGreater(
                        dist,
                        5,
                        f"Cross-split dHash duplicate (dist={dist}): {eval_split}/{ep.name} vs train/{tp.name}",
                    )
        for cid in range(203, 233):
            tr_b = bilinear_by_cls_split[(cid, "train")]
            for eval_split in ("val", "test"):
                for eh, ep in bilinear_by_cls_split[(cid, eval_split)]:
                    for th, tp in tr_b:
                        dist = _hamming(eh, th)
                        self.assertGreater(
                            dist,
                            5,
                            f"Cross-split BILINEAR dHash duplicate (dist={dist}): {eval_split}/{ep.name} vs train/{tp.name}",
                        )

        # Preserve all 4 SAMPLE_TEST_IMAGES
        for split, fname in SAMPLE_TEST_IMAGES:
            self.assertTrue((V6_YOLO_DIR / "images" / split / fname).is_file(), f"Missing sample image {split}/{fname}")
            self.assertTrue((V6_YOLO_DIR / "labels" / split / f"{Path(fname).stem}.txt").is_file())

    def test_v6_build_and_reannotation_reports(self):
        build_rep_path = V6_YOLO_DIR / "v6_build_report.json"
        reann_rep_path = V6_YOLO_DIR / "v6_reannotation_report.json"
        self.assertTrue(build_rep_path.is_file(), f"Missing {build_rep_path}")
        self.assertTrue(reann_rep_path.is_file(), f"Missing {reann_rep_path}")

        with open(build_rep_path, "r", encoding="utf-8") as f:
            brep = json.load(f)
        self.assertEqual(brep.get("nc"), 233)
        self.assertEqual(brep.get("new_classes_count"), 30)
        for item in brep.get("new_classes", []):
            self.assertGreaterEqual(item["total_natural"], 50)

        with open(reann_rep_path, "r", encoding="utf-8") as f:
            rrep = json.load(f)
        self.assertEqual(rrep.get("base_multidish_targets"), 684)
        self.assertEqual(rrep.get("v4_rot_synced"), 391)
        self.assertGreater(rrep.get("relabeled_boxes_total", 0) + rrep.get("added_boxes_total", 0), 0)

    def test_v4_rot_labels_and_reannotation_report_synced(self):
        import re as _re

        lbl_train = V6_YOLO_DIR / "labels" / "train"
        rot_files = sorted(lbl_train.glob("v4_rot_*.txt"))
        self.assertEqual(len(rot_files), 391)
        mismatches = []
        for rp in rot_files:
            m = _re.match(r"^v4_rot_(v3_[a-z]+_\d+)_", rp.stem)
            self.assertIsNotNone(m, f"Unrecognized v4_rot filename: {rp.name}")
            base_lp = lbl_train / f"{m.group(1)}.txt"
            self.assertTrue(base_lp.is_file(), f"Missing base label for {rp.name}: {base_lp.name}")
            base_cids = sorted(ln.split()[0] for ln in base_lp.read_text(encoding="utf-8").splitlines() if ln.strip())
            rot_cids = sorted(ln.split()[0] for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip())
            if base_cids != rot_cids:
                mismatches.append((rp.name, base_lp.name, len(rot_cids), len(base_cids)))
        self.assertEqual(mismatches, [], f"Desynchronized v4_rot_* labels ({len(mismatches)}): {mismatches[:5]}")

        reann_rep_path = V6_YOLO_DIR / "v6_reannotation_report.json"
        rrep = json.loads(reann_rep_path.read_text(encoding="utf-8"))
        actual_boxes = 0
        for split in ("train", "val", "test"):
            for lp in (V6_YOLO_DIR / "labels" / split).glob("v3_*.txt"):
                if lp.stem.startswith(("v3_bananaleaf_", "v3_platter_", "v3_huggig_")):
                    actual_boxes += len([ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()])
        self.assertEqual(
            rrep.get("after_boxes_total"),
            actual_boxes,
            f"v6_reannotation_report.json after_boxes_total={rrep.get('after_boxes_total')} != actual={actual_boxes}",
        )


# ==============================================================================
# 2. V6 CROP CLASSIFIER DATASET VERIFICATION
# ==============================================================================
class Test02V6CropClassifierDataset(unittest.TestCase):
    def test_v6_crop_dataset_parity_233_classes_and_224_rgb(self):
        self.assertTrue(V6_CROP_DIR.is_dir(), f"Missing V6 Crop Classifier Data: {V6_CROP_DIR}")
        class_map_path = V6_CROP_DIR / "class_map.json"
        stats_path = V6_CROP_DIR / "stats.json"
        self.assertTrue(class_map_path.is_file(), f"Missing {class_map_path}")
        self.assertTrue(stats_path.is_file(), f"Missing {stats_path}")

        with open(class_map_path, "r", encoding="utf-8") as f:
            cmap = json.load(f)
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        v6_names = _load_yaml_names(V6_YOLO_DIR / "dataset.yaml")
        self.assertEqual(cmap.get("nc"), 233)
        self.assertEqual({int(k): v for k, v in cmap["yolo_id_to_name"].items()}, v6_names)
        self.assertEqual(len(cmap["folder_to_yolo_id"]), 233)

        train_dir = V6_CROP_DIR / "train"
        train_folders = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
        self.assertEqual(len(train_folders), 233, "train must contain all 233 class folders")
        for idx, folder in enumerate(train_folders):
            self.assertTrue(folder.startswith(f"{idx:03d}_"), f"Folder {folder} mismatch for id {idx}")
            self.assertEqual(int(cmap["folder_to_yolo_id"][folder]), idx)

        # Verify all 30 new classes are present in val and test
        for split in ("val", "test"):
            split_dir = V6_CROP_DIR / split
            self.assertTrue(split_dir.is_dir())
            present_ids = {
                int(cmap["folder_to_yolo_id"][p.name])
                for p in split_dir.iterdir()
                if p.is_dir() and any(p.glob("*.jpg"))
            }
            for cid in range(203, 233):
                self.assertIn(cid, present_ids, f"New class {cid} ({NEW_30_CLASSES[cid]}) missing from {split} crops")

        # Verify stats.json schema
        self.assertIn("config", stats)
        self.assertIn("splits", stats)
        for split in ("train", "val", "test"):
            s = stats["splits"][split]
            for req in (
                "raw_boxes", "dropped_tiny", "dropped_huge", "dropped_invalid",
                "kept_crops", "num_classes_present", "min_per_class",
                "max_per_class", "imbalance_ratio", "per_class_counts",
            ):
                self.assertIn(req, s)
        self.assertEqual(stats["splits"]["train"]["num_classes_present"], 233)
        self.assertGreaterEqual(stats["splits"]["train"]["min_per_class"], 1)
        self.assertLessEqual(stats["splits"]["train"]["max_per_class"], 250)

        # Sample images across splits & verify 224x224 RGB
        sampled = []
        for split in ("train", "val", "test"):
            for folder in sorted((V6_CROP_DIR / split).iterdir()):
                if folder.is_dir():
                    imgs = list(folder.glob("*.jpg"))
                    if split == "train":
                        self.assertLessEqual(len(imgs), 250)
                    if imgs and len(sampled) < 30:
                        sampled.append(imgs[0])
        self.assertGreaterEqual(len(sampled), 15)
        for img_p in sampled:
            with Image.open(img_p) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.size, (224, 224))


# ==============================================================================
# 3. V6 INGREDIENT & NUTRITION DATASET VERIFICATION
# ==============================================================================
class Test03V6IngredientDataset(unittest.TestCase):
    def test_v6_ingredient_8_files_1to1_alignment_and_new_classes(self):
        required_files = [
            "dataset.yaml",
            "food_and_nutrition_master_v6.csv",
            "ingredients_vocabulary_v6.csv",
            "train.csv",
            "val.csv",
            "test.csv",
            "dishes_ingredients_map_v6.json",
            "home_hotel_recipes_v6.json",
        ]
        for fn in required_files:
            self.assertTrue((V6_ING_DIR / fn).is_file(), f"Missing V6 ingredient file: {fn}")

        v6_yolo_names = _load_yaml_names(V6_YOLO_DIR / "dataset.yaml")
        with open(V6_ING_DIR / "dataset.yaml", "r", encoding="utf-8") as f:
            ing_yaml = yaml.safe_load(f)

        self.assertEqual(ing_yaml.get("num_foods"), 233)
        ing_names = {int(k): str(v) for k, v in ing_yaml["names"].items()}
        self.assertEqual(ing_names, v6_yolo_names, "Ingredient V6 names do not match YOLO V6 0..232 1-to-1")
        self.assertEqual(ing_names[219], "Pesarattu")

        master_df = pd.read_csv(V6_ING_DIR / "food_and_nutrition_master_v6.csv")
        self.assertEqual(len(master_df), 233)
        self.assertEqual(len(master_df.columns), 35)
        self.assertEqual(list(master_df["food_id"]), list(range(233)))
        self.assertEqual(list(master_df["food_name"]), [v6_yolo_names[i] for i in range(233)])

        self.assertEqual(len(pd.read_csv(V6_ING_DIR / "train.csv")), 466)
        self.assertEqual(len(pd.read_csv(V6_ING_DIR / "val.csv")), 233)
        self.assertEqual(len(pd.read_csv(V6_ING_DIR / "test.csv")), 233)

        with open(V6_ING_DIR / "dishes_ingredients_map_v6.json", "r", encoding="utf-8") as f:
            dmap = json.load(f)
        with open(V6_ING_DIR / "home_hotel_recipes_v6.json", "r", encoding="utf-8") as f:
            hh = json.load(f)

        self.assertEqual(len(dmap), 233)
        self.assertEqual(len(hh), 233)
        self.assertEqual(set(dmap.keys()), set(v6_yolo_names.values()))
        self.assertEqual(set(hh.keys()), set(v6_yolo_names.values()))

        # Verify all 30 new classes have dual-schema ingredients, nutrition, and Home/Hotel recipes
        for cid, cname in NEW_30_CLASSES.items():
            entry = dmap[cname]
            self.assertEqual(int(entry["food_id"]), cid)
            self.assertGreater(len(entry.get("main_ingredients", [])), 0, f"{cname} missing main_ingredients")
            self.assertEqual(entry.get("main_ingredients"), entry.get("ingredients"), f"{cname} schema mismatch")
            nut = entry.get("nutrition", {})
            for nk in ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g", "sodium_mg", "calcium_mg"):
                self.assertIn(nk, nut, f"{cname} missing nutrition key {nk}")
            self.assertGreater(float(nut["calories_kcal"]), 0.0)

            rec = hh[cname]
            self.assertEqual(int(rec["food_id"]), cid)
            for mode in ("home", "hotel"):
                blk = rec[mode]
                self.assertGreater(float(blk["total_weight_g"]), 0.0)
                self.assertGreater(len(blk["ingredients"]), 0)
                ing_sum = sum(float(v) for v in blk["ingredients"].values())
                self.assertAlmostEqual(
                    ing_sum,
                    float(blk["total_weight_g"]),
                    delta=max(5.0, 0.05 * float(blk["total_weight_g"])),
                    msg=f"{cname} {mode} ingredient weights sum {ing_sum} != total_weight_g {blk['total_weight_g']}",
                )


# ==============================================================================
# 4. V6 SCRIPTS, NOTEBOOKS & CLI GUARDS
# ==============================================================================
class Test04V6ScriptsAndNotebooks(unittest.TestCase):
    def test_py_compile_all_v6_scripts_and_modules(self):
        targets = [
            STAGE2_MODULE_PATH,
            ING_MODULE_PATH,
            APP_PATH,
            FD_V6_CODE_DIR / "collect_south_indian_classes_v6.py",
            FD_V6_CODE_DIR / "build_version6_dataset.py",
            FD_V6_CODE_DIR / "reannotate_multidish_v6.py",
            FD_V6_CODE_DIR / "build_crop_classifier_dataset_v6.py",
            FD_V6_CODE_DIR / "train_crop_classifier_v6.py",
            FD_V6_CODE_DIR / "diagnose_v6_confusion.py",
            ING_V6_CODE_DIR / "build_ingredient_nutrition_v6.py",
        ]
        for path in targets:
            with self.subTest(file=str(path)):
                self.assertTrue(path.is_file(), f"Missing script/module: {path}")
                with tempfile.TemporaryDirectory() as tmpdir:
                    py_compile.compile(str(path), cfile=str(Path(tmpdir) / f"{path.stem}.pyc"), doraise=True)

    def test_all_3_v6_notebooks_nbformat4_and_ast_valid(self):
        notebooks = [
            (
                FD_V6_NB_DIR / "food_detection_v6_training.ipynb",
                ["Version6 Used Data", "yolo11m.pt", "800", "food_detection_v6_best.pt"],
            ),
            (
                FD_V6_NB_DIR / "food_crop_classifier_v6_training.ipynb",
                ["Version6 Crop Classifier Data", "torchvision", "WeightedRandomSampler", "food_crop_classifier_v6_best.pt"],
            ),
            (
                ING_V6_NB_DIR / "ingredient_identification_v6_training.ipynb",
                ["Version6 Used Data", "food_and_nutrition_master_v6.csv", "ingredient_identification_v6_best.pt"],
            ),
        ]
        for nb_path, required_tokens in notebooks:
            with self.subTest(notebook=str(nb_path)):
                self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
                with open(nb_path, "r", encoding="utf-8") as f:
                    nb = json.load(f)
                self.assertEqual(nb.get("nbformat"), 4)
                code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
                self.assertGreater(len(code_cells), 0)
                joined_parts = []
                for idx, cell in enumerate(code_cells):
                    src = cell.get("source", "")
                    if isinstance(src, list):
                        src = "".join(src)
                    joined_parts.append(src)
                    try:
                        ast.parse(_strip_ipython_magics(src))
                    except SyntaxError as exc:
                        self.fail(f"SyntaxError in {nb_path.name} cell #{idx}: {exc}")
                joined = "\n".join(joined_parts)
                for tok in required_tokens:
                    self.assertIn(tok, joined, f"{nb_path.name} missing token {tok!r}")

    def test_train_crop_classifier_v6_dry_run_and_production_guards(self):
        script = FD_V6_CODE_DIR / "train_crop_classifier_v6.py"
        help_proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        help_txt = help_proc.stdout + help_proc.stderr
        for flag in ("--data-dir", "--backend", "--arch", "--epochs", "--batch-size", "--lr", "--max-steps", "--dry-run", "--min-val-acc", "--output"):
            self.assertIn(flag, help_txt)

        import importlib.util
        t_spec = importlib.util.spec_from_file_location("train_crop_classifier_v6", str(script))
        t_mod = importlib.util.module_from_spec(t_spec)
        t_spec.loader.exec_module(t_mod)
        self.assertIn("Version6 Crop Classifier Data", str(t_mod.DEFAULT_DATA_DIR))
        self.assertIn("food_crop_classifier_v6_best.pt", str(t_mod.DEFAULT_OUTPUT))
        self.assertTrue(t_mod.is_production_output(t_mod.DEFAULT_OUTPUT))
        self.assertTrue(t_mod.is_production_output(t_mod.V4_PROD_OUTPUT))

        # Build tiny 4-class crop dataset in temp dir
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            crop_dir = tmp / "tiny_crops_v6"
            class_names = ["Idli", "Dosa", "Pickle", "Pulissery"]
            yolo_id_to_name = {str(i): n for i, n in enumerate(class_names)}
            name_to_yolo_id = {n: i for i, n in enumerate(class_names)}
            yolo_id_to_folder = {}
            folder_to_yolo_id = {}
            for i, name in enumerate(class_names):
                folder = f"{i:03d}_{name.replace(' ', '_')}"
                yolo_id_to_folder[str(i)] = folder
                folder_to_yolo_id[folder] = i
                for split in ("train", "val"):
                    d = crop_dir / split / folder
                    d.mkdir(parents=True, exist_ok=True)
                    for j in range(2):
                        Image.new("RGB", (224, 224), (40 + i * 40, 120, 80 + j * 20)).save(d / f"c_{j}.jpg")
            (crop_dir / "class_map.json").write_text(
                json.dumps(
                    {
                        "nc": 4,
                        "yolo_id_to_name": yolo_id_to_name,
                        "name_to_yolo_id": name_to_yolo_id,
                        "yolo_id_to_folder": yolo_id_to_folder,
                        "folder_to_yolo_id": folder_to_yolo_id,
                    }
                ),
                encoding="utf-8",
            )

            # 1. --dry-run to scratch file succeeds
            scratch_out = tmp / "scratch_v6.pt"
            proc_ok = subprocess.run(
                [
                    sys.executable, str(script),
                    "--data-dir", str(crop_dir),
                    "--backend", "torchvision",
                    "--arch", "mobilenet_v3_large",
                    "--epochs", "1",
                    "--batch-size", "2",
                    "--max-steps", "2",
                    "--dry-run",
                    "--min-val-acc", "0.0",
                    "--cpu",
                    "--output", str(scratch_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc_ok.returncode, 0, f"stderr={proc_ok.stderr}\nstdout={proc_ok.stdout}")
            self.assertTrue(scratch_out.is_file())
            ckpt = torch.load(scratch_out, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["num_classes"], 4)

            # 2. Production guard protects BOTH V6 and V4 filenames against dry-run & unconverged saves
            for prod_name in ("food_crop_classifier_v6_best.pt", "food_crop_classifier_v4_best.pt"):
                guarded_out = tmp / prod_name
                proc_guard = subprocess.run(
                    [
                        sys.executable, str(script),
                        "--data-dir", str(crop_dir),
                        "--backend", "torchvision",
                        "--arch", "mobilenet_v3_large",
                        "--epochs", "1",
                        "--batch-size", "2",
                        "--max-steps", "2",
                        "--dry-run",
                        "--min-val-acc", "0.99",
                        "--cpu",
                        "--output", str(guarded_out),
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertNotEqual(proc_guard.returncode, 0, f"Guard failed to block {prod_name}")
                self.assertFalse(guarded_out.exists(), f"Guard wrote to {prod_name}")

    def test_build_crop_v6_safety_guard_and_diagnose_v6_cli(self):
        build_script = FD_V6_CODE_DIR / "build_crop_classifier_dataset_v6.py"
        for unsafe in (
            V6_YOLO_DIR,
            V5_YOLO_DIR,
            REPO_ROOT / "Food_Detection" / "DataSet" / "Version4 Used Data",
            REPO_ROOT / "Food_Detection" / "DataSet" / "Version3 Used Data",
        ):
            proc = subprocess.run(
                [sys.executable, str(build_script), "--input-dir", str(V6_YOLO_DIR), "--output-dir", str(unsafe)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0, f"Safety guard failed for {unsafe}")

        diag_script = FD_V6_CODE_DIR / "diagnose_v6_confusion.py"
        proc_help = subprocess.run(
            [sys.executable, str(diag_script), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc_help.returncode, 0, proc_help.stderr)
        self.assertIn("--dataset-dir", proc_help.stdout + proc_help.stderr)

        # Verify V6-first -> V4 fallback resolution & default dataset-dir in diagnose_v6_confusion
        import importlib.util
        spec = importlib.util.spec_from_file_location("diagnose_v6_confusion", str(diag_script))
        diag_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(diag_mod)
        self.assertIn("Version6 Used Data", diag_script.read_text(encoding="utf-8"))
        self.assertTrue(diag_mod.YOLO_WEIGHTS_CANDIDATES[0].startswith("Food_Detection/Models/Food Detection/Version6/"))
        resolved_w, is_fb = diag_mod._resolve_yolo_weights(None)
        self.assertTrue(resolved_w.is_file())
        if "Version4" in str(resolved_w):
            self.assertTrue(is_fb)


# ==============================================================================
# 5. V6-FIRST + FALLBACK INFERENCE INTEGRATION TESTS
# ==============================================================================
class Test05V6InferenceAndFallback(unittest.TestCase):
    def test_stage2_crop_classifier_v6_first_v4_fallback_and_233_guard(self):
        import Food_Detection.stage2_crop_classifier as s2

        self.assertEqual(
            s2.CROP_CLASSIFIER_CANDIDATES,
            [
                "Food_Detection/Models/Food Detection/Version6/food_crop_classifier_v6_best.pt",
                "food_crop_classifier_v6_best.pt",
                "Food_Detection/Models/Food Detection/Version4/food_crop_classifier_v4_best.pt",
                "food_crop_classifier_v4_best.pt",
            ],
        )
        for cname in NEW_30_CLASSES.values():
            self.assertIn(cname, s2.CONFUSED_DISH_CLASSES, f"{cname} missing from CONFUSED_DISH_CLASSES")

        m233 = s2.build_classifier_model("torchvision", "mobilenet_v3_large", num_classes=233, pretrained=False)
        m233.eval()
        with torch.no_grad():
            out = m233(torch.zeros(1, 3, 224, 224))
        self.assertEqual(tuple(out.shape), (1, 233))

        # Test V6-first -> V4 fallback candidate resolution using temp checkpoints
        v6_names_dict = _load_yaml_names(V6_YOLO_DIR / "dataset.yaml")
        v6_class_names = [v6_names_dict[i] for i in range(233)]
        v4_class_names = v6_class_names[:203]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            v6_ckpt = tmp / "v6_best.pt"
            v4_ckpt = tmp / "v4_best.pt"
            _create_temp_stage2_checkpoint(v6_ckpt, v6_class_names, forced_class_idx=204)  # Inji puli
            _create_temp_stage2_checkpoint(v4_ckpt, v4_class_names, forced_class_idx=21)   # Sambar

            orig_candidates = list(s2.CROP_CLASSIFIER_CANDIDATES)
            try:
                # Both exist -> V6 wins
                s2.CROP_CLASSIFIER_CANDIDATES = [str(v6_ckpt), str(v4_ckpt)]
                b_v6, st_v6, _ = s2.load_crop_classifier_with_status()
                self.assertEqual(st_v6, "loaded")
                self.assertEqual(len(b_v6["class_names"]), 233)

                # V6 absent -> falls back to V4
                s2.CROP_CLASSIFIER_CANDIDATES = [str(tmp / "missing_v6.pt"), str(v4_ckpt)]
                b_v4, st_v4, _ = s2.load_crop_classifier_with_status()
                self.assertEqual(st_v4, "loaded")
                self.assertEqual(len(b_v4["class_names"]), 203)

                # Guard prevents 203-class Stage-2 from relabeling 233-class V6 YOLO
                s2_res_203 = s2.classify_crop_stage2(b_v4, Image.new("RGB", (128, 128), (120, 80, 40)), (10, 10, 110, 110))
                fcid, fname, _, used = s2.fuse_stage1_stage2(
                    204, "Inji puli", 0.55, s2_res_203, bundle=b_v4, yolo_names=v6_names_dict
                )
                self.assertEqual((fcid, fname, used), (204, "Inji puli", False))

                # Matching 233-class Stage-2 fuses properly
                s2_res_233 = s2.classify_crop_stage2(b_v6, Image.new("RGB", (128, 128), (120, 80, 40)), (10, 10, 110, 110))
                fcid, fname, _, used = s2.fuse_stage1_stage2(
                    188, "Chutney", 0.60, s2_res_233, bundle=b_v6, yolo_names=v6_names_dict
                )
                self.assertEqual((fcid, fname, used), (204, "Inji puli", True))
            finally:
                s2.CROP_CLASSIFIER_CANDIDATES = orig_candidates

    def test_ingredient_predictor_v6_first_aliases_schemas_and_v4_v3_fallback(self):
        import Incredient_Identification.ingredient_predictor as ip

        self.assertTrue(ip.JSON_PATH.endswith("dishes_ingredients_map_v6.json"))
        self.assertTrue(ip.HOME_HOTEL_PATH.endswith("home_hotel_recipes_v6.json"))
        self.assertIn("Version6", ip.MODEL_PATHS[0])
        self.assertIn("Version4", ip.MODEL_PATHS[2])

        pred = ip.IngredientNutritionPredictor()
        self.assertEqual(len(pred.database), 233)

        # Predictions for all 30 new South Indian classes
        for cname in NEW_30_CLASSES.values():
            res = pred.predict_with_nn(cname)
            self.assertIsNotNone(res, f"predict_with_nn returned None for {cname}")
            self.assertGreater(len(res["predicted_ingredients"]), 0, f"No ingredients predicted for {cname}")
            self.assertGreater(float(res["nutrition"]["calories_kcal"]), 0.0)
            hh = pred.get_home_hotel_recipe(cname)
            self.assertIsNotNone(hh, f"Missing home/hotel recipe for {cname}")

        # All 10 South Indian aliases
        for alias_name, canonical_name in SOUTH_INDIAN_ALIASES:
            info = pred.get_info(alias_name)
            self.assertIsNotNone(info, f"Alias {alias_name!r} failed lookup")
            self.assertEqual(info["food_name"], canonical_name, f"Alias {alias_name!r} mapped to {info['food_name']!r}")
            hh = pred.get_home_hotel_recipe(alias_name)
            self.assertIsNotNone(hh, f"Alias {alias_name!r} failed home/hotel lookup")

        # Dual-schema fallback check ("main_ingredients" vs "ingredients"-only)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            schema_json = tmp / "dual_schema.json"
            schema_json.write_text(
                json.dumps(
                    {
                        "Inji puli": {
                            "food_id": 0,
                            "food_name": "Inji puli",
                            "category": "South Indian",
                            "ingredients": ["ginger", "tamarind", "jaggery"],
                            "nutrition": {"calories_kcal": 120.0, "protein_g": 1.5, "carbohydrates_g": 22.0, "fat_g": 3.0, "fiber_g": 2.0},
                        },
                        "Olan": {
                            "food_id": 1,
                            "food_name": "Olan",
                            "category": "South Indian",
                            "main_ingredients": ["ash_gourd", "cowpeas", "coconut_milk"],
                            "nutrition": {"calories_kcal": 140.0, "protein_g": 3.5, "carbohydrates_g": 16.0, "fat_g": 7.0, "fiber_g": 3.2},
                        },
                    }
                ),
                encoding="utf-8",
            )
            p_dual = ip.IngredientNutritionPredictor(str(schema_json))
            r_ing_only = p_dual.predict_with_nn("Inji puli")
            self.assertEqual(len(r_ing_only["predicted_ingredients"]), 3)
            r_main_only = p_dual.predict_with_nn("Olan")
            self.assertEqual(len(r_main_only["predicted_ingredients"]), 3)

        # Explicit fallback to Version 4 & Version 3 datasets
        p_v4 = ip.IngredientNutritionPredictor(ip.V4_JSON_PATH)
        self.assertIsNotNone(p_v4.get_info("Idli"))
        p_v3 = ip.IngredientNutritionPredictor(ip.V3_JSON_PATH)
        self.assertIsNotNone(p_v3.get_info("Idli"))

    def test_app_py_v6_first_priorities_and_stage2_gating(self):
        app = _import_app_quietly()
        src = APP_PATH.read_text(encoding="utf-8")

        # Check V6-first candidate priorities
        self.assertEqual(app.candidate_models[0], "Food_Detection/Models/Food Detection/Version6/food_detection_v6_best.pt")
        self.assertEqual(app.candidate_models[1], "Food_Detection/Models/Food Detection/Version6/best.pt")
        self.assertEqual(app.candidate_m2[0], "Incredient_Identification/Models/Ingredient Identification/Version6/ingredient_identification_v6_best.pt")
        self.assertEqual(app.dish_map_candidates[0], "Incredient_Identification/DataSet/Version6 Used Data/dishes_ingredients_map_v6.json")
        self.assertEqual(app.sample_dirs[0], "Food_Detection/DataSet/Version6 Used Data/images/test")
        self.assertEqual(len(app.ALL_DISHES), 233)

        # Check V6 YOLO fallback when V6 weights are absent
        v6_yolo_pt = REPO_ROOT / app.candidate_models[0]
        if not v6_yolo_pt.exists():
            self.assertIn("Version4", app.available_models[0])

        # Check Stage-2 gating by YOLO version
        v6_cands = app.resolve_stage2_candidates_for_yolo("Food_Detection/Models/Food Detection/Version6/food_detection_v6_best.pt")
        self.assertTrue(all("v6_best" in c for c in v6_cands))
        s2_v6_bundle, s2_v6_status, _ = app.load_stage2_for_yolo("Food_Detection/Models/Food Detection/Version6/food_detection_v6_best.pt")
        v6_s2_exists = any((REPO_ROOT / c).exists() for c in v6_cands)
        if not v6_s2_exists:
            self.assertIsNone(s2_v6_bundle)
            self.assertEqual(s2_v6_status, "absent_v6")

        s2_v4_bundle, s2_v4_status, _ = app.load_stage2_for_yolo("Food_Detection/Models/Food Detection/Version4/food_detection_v4_best.pt")
        self.assertEqual(s2_v4_status, "loaded")
        self.assertEqual(len(s2_v4_bundle["class_names"]), 203)

        s2_v3_bundle, s2_v3_status, _ = app.load_stage2_for_yolo("Food_Detection/Models/Food Detection/Version3/food_detection_v3_best.pt")
        self.assertIsNone(s2_v3_bundle)
        self.assertEqual(s2_v3_status, "disabled")

        # Check imgsz=800 for V6/V4, Tab 2 dual-schema GT, and signature preservation
        self.assertIn('infer_imgsz = 800 if ("Version6" in selected_model_path or "Version4" in selected_model_path) else 640', src)
        self.assertIn('raw_info.get("main_ingredients") or raw_info.get("ingredients") or []', src)
        sig = inspect.signature(app.run_food_detection)
        self.assertEqual(list(sig.parameters.keys())[:7], ["yolo_model", "pil_img", "conf_thresh", "iou_thresh", "multi_food", "shape_seg", "imgsz"])
        self.assertIsNone(sig.parameters["crop_classifier"].default)


# ==============================================================================
# 6. IMMUTABILITY VERIFICATION FOR VERSION 3, 4 & 5
# ==============================================================================
class Test06V3V4V5Immutability(unittest.TestCase):
    def test_v3_v4_v5_datasets_models_and_notebooks_unmodified(self):
        for dir_path, exp_files, exp_bytes, file_hashes in IMMUTABILITY_BASELINES:
            with self.subTest(directory=str(dir_path)):
                self.assertTrue(dir_path.is_dir(), f"Missing baseline directory: {dir_path}")
                count = 0
                total_bytes = 0
                for root, _, files in os.walk(dir_path):
                    for fn in files:
                        st = os.stat(os.path.join(root, fn))
                        count += 1
                        total_bytes += st.st_size
                self.assertEqual(count, exp_files, f"File count changed in {dir_path}: {count} != {exp_files}")
                self.assertEqual(total_bytes, exp_bytes, f"Total bytes changed in {dir_path}: {total_bytes} != {exp_bytes}")
                for rel_file, exp_hash in file_hashes.items():
                    fpath = dir_path / rel_file
                    self.assertTrue(fpath.is_file(), f"Missing baseline file: {fpath}")
                    self.assertEqual(_sha256(fpath), exp_hash, f"SHA-256 changed for {fpath}")


if __name__ == "__main__":
    unittest.main()
