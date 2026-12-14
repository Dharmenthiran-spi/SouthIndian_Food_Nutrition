"""Acceptance and regression tests for Version 7 (258 classes: V6 + 25 Chinese/Indo-Chinese)."""

import ast
import glob
import json
import os
import py_compile
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
V7_YOLO = ROOT / "Food_Detection" / "DataSet" / "Version7 Used Data"
V7_CROP = ROOT / "Food_Detection" / "DataSet" / "Version7 Crop Classifier Data"
V7_ING = ROOT / "Incredient_Identification" / "DataSet" / "Version7 Used Data"


def test_v7_yolo_dataset_258_classes_and_pairing():
    cfg = yaml.safe_load((V7_YOLO / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["nc"] == 258
    assert len(cfg["names"]) == 258
    assert cfg["names"][233] == "Gobi manchurian"
    assert cfg["names"][257] == "Egg drop soup"

    for split in ("train", "val", "test"):
        imgs = {p.stem for p in (V7_YOLO / "images" / split).iterdir() if p.is_file()}
        lbls = {p.stem for p in (V7_YOLO / "labels" / split).glob("*.txt")}
        assert imgs == lbls, f"Mismatch in {split}: {len(imgs)} imgs vs {len(lbls)} lbls"


def test_v7_crop_dataset_258_classes():
    stats = json.loads((V7_CROP / "stats.json").read_text(encoding="utf-8"))
    num_classes = int(stats.get("splits", {}).get("train", {}).get("num_classes_present", stats.get("num_classes", 0)))
    assert num_classes == 258
    train_dirs = [d for d in (V7_CROP / "train").iterdir() if d.is_dir()]
    assert len(train_dirs) == 258


def test_v7_ingredient_dataset_aligned_258():
    cfg = yaml.safe_load((V7_YOLO / "dataset.yaml").read_text(encoding="utf-8"))
    dmap = json.loads((V7_ING / "dishes_ingredients_map_v7.json").read_text(encoding="utf-8"))
    hh = json.loads((V7_ING / "home_hotel_recipes_v7.json").read_text(encoding="utf-8"))
    assert len(dmap) == 258
    assert len(hh) == 258
    for cid, name in cfg["names"].items():
        assert name in dmap, f"Missing {name} in dishes_ingredients_map_v7.json"
        assert name in hh, f"Missing {name} in home_hotel_recipes_v7.json"


def test_v7_notebooks_valid_and_github_sync():
    nbs = [
        ROOT / "Food_Detection" / "NoteBooks" / "Food Detection" / "Version7" / "food_detection_v7_training.ipynb",
        ROOT / "Food_Detection" / "NoteBooks" / "Food Detection" / "Version7" / "food_crop_classifier_v7_training.ipynb",
        ROOT / "Incredient_Identification" / "NoteBooks" / "Ingredient Identification" / "Version7" / "ingredient_identification_v7_training.ipynb",
    ]
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        txt = json.dumps(nb)
        assert "drive.mount" not in txt and "HAS_DRIVE" not in txt
        assert "Dharmenthiran/southindian-food-v7-models" in txt
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                lines = [l for l in "".join(cell["source"]).splitlines() if not l.lstrip().startswith(("!", "%"))]
                ast.parse("\n".join(lines))


def test_v7_app_and_predictors_compile_and_prioritize_v7():
    for rel in (
        "app.py",
        "Food_Detection/stage2_crop_classifier.py",
        "Incredient_Identification/ingredient_predictor.py",
        "Food_Detection/Converting Code Files/Version7/collect_chinese_classes_v7.py",
        "Food_Detection/Converting Code Files/Version7/build_version7_dataset.py",
        "Food_Detection/Converting Code Files/Version7/build_crop_classifier_dataset_v7.py",
        "Incredient_Identification/Converting Code Files/Version7/build_ingredient_nutrition_v7.py",
    ):
        py_compile.compile(str(ROOT / rel), doraise=True)

    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "Version7/food_detection_v7_best.pt" in app_src
    assert "Version7/food_crop_classifier_v7_best.pt" in app_src
    assert "Version7/ingredient_identification_v7_best.pt" in app_src

