"""Cloud FastAPI server for South Indian & Chinese Food Detection + Nutrition (V7).

Exposes:
  - GET  /health  : Readiness check & loaded model metadata
  - POST /predict : Accepts an image upload and returns detected foods, boxes,
                    ingredients, per-dish nutrition, and total meal nutrition.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch
import torchvision
from fastapi import BackgroundTasks, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import SAM, YOLO

from Food_Detection.stage2_crop_classifier import (
    classify_crop_stage2,
    extract_padded_crop,
    fuse_stage1_stage2,
    load_crop_classifier_bundle,
)
from Incredient_Identification.ingredient_predictor import (
    IngredientNutritionPredictor,
    calculate_custom_nutrition,
    calculate_hotel_proportional,
    get_home_hotel_recipe,
)

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))

_HERE = Path(__file__).resolve().parent
ROOT_DIR = _HERE if (_HERE / "Food_Detection").exists() else _HERE.parent
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v8_yolo26m").strip().lower()
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "Dharmenthiran/southindian-food-v7-models")
HF_V8_MODEL_REPO = os.environ.get("HF_V8_MODEL_REPO", "Dharmenthiran/food-nutrition-models")
COLLECTED_DIR = Path(os.environ.get("COLLECTED_DATASET_DIR", str(ROOT_DIR / "collected_dataset")))
GEMINI_MODELS_CASCADE = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-3-flash-preview",
]

def _resolve_model(*rel_candidates: str) -> Path:
    for rel in rel_candidates:
        p = ROOT_DIR / rel
        if p.exists():
            return p
    return ROOT_DIR / rel_candidates[0]


YOLO_V4_LOCAL = _resolve_model(
    "Food_Detection/Models/Version4/food_detection_v4_best.pt",
    "Food_Detection/Models/Food Detection/Version4/food_detection_v4_best.pt",
)
S2_V4_LOCAL = _resolve_model(
    "Food_Detection/Models/Version4/food_crop_classifier_v4_best.pt",
    "Food_Detection/Models/Food Detection/Version4/food_crop_classifier_v4_best.pt",
)
YOLO_V7_LOCAL = _resolve_model(
    "Food_Detection/Models/Version7/food_detection_v7_best.pt",
    "Food_Detection/Models/Food Detection/Version7/food_detection_v7_best.pt",
)
S2_V7_LOCAL = _resolve_model(
    "Food_Detection/Models/Version7/food_crop_classifier_v7_best.pt",
    "Food_Detection/Models/Food Detection/Version7/food_crop_classifier_v7_best.pt",
)
YOLO_V8_LOCAL = _resolve_model(
    "Food_Detection/Models/Version8/food_detection_v8_best.pt",
    "Food_Detection/Models/Food Detection/Version8/food_detection_v8_best.pt",
)
YOLO_V8_YOLO26M_LOCAL = _resolve_model(
    "Food_Detection/Models/Version8_YOLO26m/food_detection_v8_yolo26m_best.pt",
    "Food_Detection/Models/Food Detection/Version8_YOLO26m/food_detection_v8_yolo26m_best.pt",
)
ING_LOCAL = _resolve_model(
    "Incredient_Identification/Models/Version7/ingredient_identification_v7_best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version7/ingredient_identification_v7_best.pt",
)

STATE: dict[str, Any] = {
    "yolo": None,
    "yolo_models": {},
    "stage2": None,
    "ingredient_predictor": None,
    "sam": None,
}
_YOLO_LOAD_LOCK = threading.Lock()


def _normalize_yolo_version(ver: str | None) -> str:
    v = (ver or "").strip().lower()
    if v in ("26", "yolo26", "yolo26m", "v8_yolo26m", "v8-yolo26m"):
        return "v8_yolo26m"
    if v in ("11", "yolo11", "yolo11m", "v8", "v8_yolo11m"):
        return "v8"
    if v in ("v7", "7"):
        return "v7"
    if v in ("v4", "4"):
        return "v4"
    return _normalize_yolo_version(MODEL_VERSION) if ver else "v8_yolo26m"


def _resolve_yolo_path(norm_ver: str) -> Path:
    if norm_ver == "v8_yolo26m":
        onnx_p = YOLO_V8_YOLO26M_LOCAL.with_suffix(".onnx")
        return (
            onnx_p
            if onnx_p.exists()
            else _ensure_model(
                YOLO_V8_YOLO26M_LOCAL,
                "Version8_Improved/food_detection_v8_yolo26m/weights/best.pt",
                repo_id=HF_V8_MODEL_REPO,
            )
        )
    if norm_ver == "v8":
        onnx_p = YOLO_V8_LOCAL.with_suffix(".onnx")
        if onnx_p.exists():
            return onnx_p
        if YOLO_V8_LOCAL.exists():
            return YOLO_V8_LOCAL
        raise RuntimeError(f"Missing Version 8 (YOLO11m) model: {YOLO_V8_LOCAL}")
    if norm_ver == "v4":
        onnx_p = YOLO_V4_LOCAL.with_suffix(".onnx")
        yolo_p = onnx_p if onnx_p.exists() else YOLO_V4_LOCAL
        if not yolo_p.exists():
            raise RuntimeError(f"Missing Version 4 model: {yolo_p}")
        return yolo_p
    onnx_p = YOLO_V7_LOCAL.with_suffix(".onnx")
    return onnx_p if onnx_p.exists() else _ensure_model(YOLO_V7_LOCAL, "food_detection_v7/food_detection_v7_best.pt")


def _get_yolo_model(requested_version: str | None = None) -> tuple[str, YOLO]:
    norm_ver = _normalize_yolo_version(requested_version or MODEL_VERSION)
    models = STATE.setdefault("yolo_models", {})
    if norm_ver in models:
        return norm_ver, models[norm_ver]
    with _YOLO_LOAD_LOCK:
        if norm_ver in models:
            return norm_ver, models[norm_ver]
        yolo_p = _resolve_yolo_path(norm_ver)
        loaded = YOLO(str(yolo_p), task="detect")
        models[norm_ver] = loaded
        return norm_ver, loaded


def _ensure_model(local_path: Path, hf_filename: str, repo_id: str | None = None) -> Path:
    if local_path.exists() and local_path.stat().st_size > 1024:
        return local_path
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError(f"Missing {local_path} and HF_TOKEN is not set to download {hf_filename}.")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(repo_id=repo_id or HF_MODEL_REPO, filename=hf_filename, repo_type="model", token=tok)
    shutil.copy2(cached, local_path)
    return local_path


@asynccontextmanager
async def lifespan(_: FastAPI):
    default_ver = _normalize_yolo_version(MODEL_VERSION)
    _, default_yolo = _get_yolo_model(default_ver)
    STATE["yolo"] = default_yolo
    # Preload alternate V8 model (YOLO11m <-> YOLO26m) if present locally so swapping is instant
    alt_ver = "v8" if default_ver == "v8_yolo26m" else "v8_yolo26m"
    try:
        _get_yolo_model(alt_ver)
    except Exception:
        pass

    if default_ver == "v4":
        s2_p = S2_V4_LOCAL
        if not s2_p.exists():
            raise RuntimeError(f"Missing Version 4 Stage-2 model: {s2_p}")
    else:
        s2_p = _ensure_model(S2_V7_LOCAL, "food_crop_classifier_v7/food_crop_classifier_v7_best.pt")
    ing_p = _ensure_model(ING_LOCAL, "ingredient_identification_v7/ingredient_identification_v7_best.pt")

    STATE["stage2"] = load_crop_classifier_bundle(str(s2_p))
    STATE["ingredient_predictor"] = IngredientNutritionPredictor(model_paths=[str(ing_p)])
    try:
        sam_candidates = [
            ROOT_DIR / "CommonModels" / "mobile_sam.pt",
            ROOT_DIR / "Food_Detection" / "Models" / "Food Detection" / "Version4" / "mobile_sam.pt",
        ]
        sam_path = next((p for p in sam_candidates if p.exists()), None)
        STATE["sam"] = SAM(str(sam_path) if sam_path else "mobile_sam.pt")
    except Exception:
        STATE["sam"] = None
    yield
    STATE.clear()


app = FastAPI(
    title="South Indian & Chinese Food Inspection API (V7)",
    version="7.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _is_empty_surface(crop_bgr: np.ndarray) -> bool:
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return True
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_sat = float(np.mean(hsv[:, :, 1]))
    std_val = float(np.std(hsv[:, :, 2]))
    h_mean = float(np.mean(hsv[:, :, 0]))
    if lap_var < 25.0 and std_val < 18.0:
        return True
    if (30.0 <= h_mean <= 95.0 and mean_sat >= 45.0 and lap_var < 45.0) or (mean_sat < 22.0 and std_val < 20.0):
        return True
    return False


def _detect_dishes(
    pil_img: Image.Image,
    conf: float,
    iou: float,
    multi_food: bool,
    yolo_model: YOLO | None = None,
) -> list[dict[str, Any]]:
    yolo = yolo_model or STATE["yolo"]
    stage2 = STATE["stage2"]
    names = yolo.names
    w, h = pil_img.size
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _valid_box(x1: float, y1: float, x2: float, y2: float) -> bool:
        bw, bh = x2 - x1, y2 - y1
        if bw < max(16.0, 0.025 * w) or bh < max(16.0, 0.025 * h):
            return False
        aspect = max(bw / max(1.0, bh), bh / max(1.0, bw))
        if aspect > 5.0:
            return False
        ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        return not _is_empty_surface(img_bgr[iy1:iy2, ix1:ix2])

    all_boxes, all_scores, all_clses = [], [], []
    full_res = yolo.predict(source=pil_img, conf=conf, iou=iou, imgsz=800, verbose=False)[0]
    for b in full_res.boxes:
        xyxy = b.xyxy[0].cpu()
        if _valid_box(*xyxy.tolist()):
            all_boxes.append(xyxy)
            all_scores.append(float(b.conf[0].cpu()))
            all_clses.append(int(b.cls[0].cpu()))

    if multi_food and w >= 120 and h >= 120:
        tile_conf = max(conf, 0.22)
        if w >= 1.25 * h:
            # Wide banana-leaf / thali: 3x2 overlapping grid (6 tiles)
            crop_specs = [
                (int(w * cx1), int(h * ry1), int(w * cx2), int(h * ry2))
                for ry1, ry2 in ((0.0, 0.58), (0.38, 1.0))
                for cx1, cx2 in ((0.0, 0.40), (0.28, 0.70), (0.58, 1.0))
            ]
        else:
            # 4 overlapping quadrants already cover the center
            crop_specs = [
                (0, 0, int(w * 0.60), int(h * 0.60)),
                (int(w * 0.40), 0, w, int(h * 0.60)),
                (0, int(h * 0.40), int(w * 0.60), h),
                (int(w * 0.40), int(h * 0.40), w, h),
            ]

        crops = [pil_img.crop(spec) for spec in crop_specs]
        tile_results = yolo.predict(source=crops, conf=tile_conf, iou=iou, imgsz=640, verbose=False)
        for res, (ox, oy, cx2, cy2) in zip(tile_results, crop_specs):
            cw, ch = cx2 - ox, cy2 - oy
            for b in res.boxes:
                lx1, ly1, lx2, ly2 = b.xyxy[0].cpu().tolist()
                on_cut = (ox > 0 and lx1 <= 3) or (oy > 0 and ly1 <= 3) or (cx2 < w and lx2 >= cw - 3) or (cy2 < h and ly2 >= ch - 3)
                if on_cut and ((lx2 - lx1) < 0.18 * cw or (ly2 - ly1) < 0.18 * ch):
                    continue
                xyxy = b.xyxy[0].cpu().clone()
                xyxy[0] += ox
                xyxy[1] += oy
                xyxy[2] += ox
                xyxy[3] += oy
                if _valid_box(*xyxy.tolist()):
                    all_boxes.append(xyxy)
                    all_scores.append(float(b.conf[0].cpu()))
                    all_clses.append(int(b.cls[0].cpu()))

    if not all_boxes:
        return []

    boxes_t = torch.stack(all_boxes)
    scores_t = torch.tensor(all_scores, dtype=torch.float32)
    cls_t = torch.tensor(all_clses, dtype=torch.int64)

    keep = torchvision.ops.batched_nms(boxes_t, scores_t, cls_t, iou_threshold=iou)
    boxes_t, scores_t, cls_t = boxes_t[keep], scores_t[keep], cls_t[keep]

    keep_cross = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=0.45)
    boxes_t, scores_t, cls_t = boxes_t[keep_cross], scores_t[keep_cross], cls_t[keep_cross]

    order = torch.argsort(scores_t, descending=True).tolist()
    kept = []
    for i in order:
        bx1, by1, bx2, by2 = boxes_t[i].tolist()
        b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        cid_i = int(cls_t[i].item())
        contained = False
        for j in kept:
            kx1, ky1, kx2, ky2 = boxes_t[j].tolist()
            ix1, iy1, ix2, iy2 = max(bx1, kx1), max(by1, ky1), min(bx2, kx2), min(by2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                k_area = max(1.0, (kx2 - kx1) * (ky2 - ky1))
                overlap_min = inter / min(b_area, k_area)
                area_ratio = max(b_area, k_area) / min(b_area, k_area)
                if int(cls_t[j].item()) == cid_i and overlap_min >= 0.55:
                    contained = True
                    break
                if int(cls_t[j].item()) != cid_i and overlap_min >= 0.70 and area_ratio <= 3.5 and k_area <= 0.40 * w * h:
                    contained = True
                    break
        if not contained:
            kept.append(i)

    # Batch all Stage-2 crops in a single forward pass for faster CPU inference
    s2_results: list[dict[str, Any]] | None = None
    if stage2 is not None and len(names) == len(stage2["class_names"]) and kept:
        tfm = stage2["transform"]
        img_sz = int(stage2.get("img_size", 224))
        tfm = torchvision.transforms.Compose([
            torchvision.transforms.Resize((img_sz, img_sz)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=stage2["norm_mean"], std=stage2["norm_std"]),
        ])
        crop_tensors = []
        for i in kept:
            bx1, by1, bx2, by2 = boxes_t[i].tolist()
            crop_pil = extract_padded_crop(pil_img, (bx1, by1, bx2, by2), pad_frac=0.10)
            crop_tensors.append(tfm(crop_pil))
        batch_t = torch.stack(crop_tensors).to(stage2["device"])
        temp = max(0.05, float(stage2.get("temperature", 1.0)))
        with torch.inference_mode():
            logits = stage2["model"](batch_t)
            probs_batch = torch.softmax(logits / temp, dim=1).cpu().numpy()
        s2_results = []
        for probs in probs_batch:
            top_idx = int(np.argmax(probs))
            s2_results.append({
                "s2_idx": top_idx,
                "s2_yolo_cid": int(stage2["idx_to_yolo_cls"][top_idx]),
                "s2_name": stage2["class_names"][top_idx],
                "s2_conf": float(probs[top_idx]),
                "probs": probs,
            })

    detections = []
    for k_idx, i in enumerate(kept):
        x1, y1, x2, y2 = [round(float(v), 1) for v in boxes_t[i].tolist()]
        cid = int(cls_t[i].item())
        s1_conf = float(scores_t[i].item())
        s1_name = names.get(cid, f"Class {cid}")
        if s2_results is not None:
            final_cid, final_name, final_conf, _ = fuse_stage1_stage2(
                cid, s1_name, s1_conf, s2_results[k_idx], bundle=stage2, yolo_names=names
            )
        else:
            final_cid, final_name, final_conf = cid, s1_name, s1_conf

        detections.append({
            "class_id": final_cid,
            "name": final_name,
            "confidence": round(final_conf * 100.0, 2),
            "box_xyxy": [x1, y1, x2, y2],
        })
    return detections


@app.get("/health")
def health() -> dict[str, Any]:
    yolo = STATE.get("yolo")
    return {
        "status": "ok" if yolo is not None else "loading",
        "model_version": _normalize_yolo_version(MODEL_VERSION),
        "available_models": sorted(list(STATE.get("yolo_models", {}).keys())),
        "num_classes": len(yolo.names) if yolo is not None else 0,
        "stage2_loaded": STATE.get("stage2") is not None,
        "ingredient_model_loaded": STATE.get("ingredient_predictor") is not None,
    }


@app.get("/catalog")
def catalog() -> dict[str, Any]:
    predictor: IngredientNutritionPredictor | None = STATE.get("ingredient_predictor")
    db = (predictor.database or {}) if predictor else {}
    dishes = sorted(list(db.keys()))
    ing_set: set[str] = set()
    for v in db.values():
        ings = v.get("ingredients", {})
        if isinstance(ings, dict):
            ing_set.update(str(k) for k in ings.keys())
        elif isinstance(ings, list):
            for ing in ings:
                ing_set.add(ing[0] if isinstance(ing, (list, tuple)) else str(ing))
    return {"dishes": dishes, "ingredients": sorted(ing_set)}


@app.post("/dish-info")
def dish_info(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Missing dish name")
    predictor: IngredientNutritionPredictor = STATE["ingredient_predictor"]
    pred = predictor.predict_with_nn(name)
    if not pred:
        raise HTTPException(status_code=404, detail=f"Dish not found: {name}")
    return {
        "name": pred.get("food_name", name),
        "category": pred.get("category", "Food"),
        "portion_size": pred.get("portion_size", "1 serving"),
        "estimated_weight_g": pred.get("estimated_weight_g", 200),
        "ingredients": pred.get("predicted_ingredients") or pred.get("ingredients") or [],
        "nutrition": pred.get("nutrition", {}),
        "home_hotel_recipe": get_home_hotel_recipe(name),
    }


@app.post("/recalculate-nutrition")
def recalculate_nutrition(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    mode = str(payload.get("mode") or "home").lower()
    food_name = str(payload.get("food_name") or "").strip()
    predictor: IngredientNutritionPredictor = STATE["ingredient_predictor"]
    if mode == "hotel":
        wt = float(payload.get("total_weight_g") or 200.0)
        res = predictor.calculate_hotel_proportional(food_name, wt)
        if res:
            return res
        # Fallback proportional scaling with typical +15% hotel oil/richness factor
        info = predictor.predict_with_nn(food_name) or {}
        base_wt = float(info.get("estimated_weight_g") or 200.0)
        scale = (wt / base_wt) * 1.15 if base_wt > 0 else 1.15
        nut = info.get("nutrition") or {}
        split_ings = {}
        for ing in info.get("predicted_ingredients") or []:
            if isinstance(ing, (list, tuple)) and len(ing) >= 3:
                split_ings[str(ing[0])] = round(float(ing[2]) * (wt / base_wt), 1)
        return {
            "food_name": food_name,
            "prep_mode": "hotel",
            "total_weight_g": wt,
            "split_ingredients": split_ings,
            "nutrition": {
                "calories_kcal": round(float(nut.get("calories_kcal", 0)) * scale, 1),
                "protein_g": round(float(nut.get("protein_g", 0)) * (wt / base_wt), 1),
                "carbs_g": round(float(nut.get("carbs_g", nut.get("carbohydrates_g", 0))) * (wt / base_wt), 1),
                "carbohydrates_g": round(float(nut.get("carbs_g", nut.get("carbohydrates_g", 0))) * (wt / base_wt), 1),
                "fat_g": round(float(nut.get("fat_g", 0)) * (wt / base_wt) * 1.35, 1),
                "fiber_g": round(float(nut.get("fiber_g", 0)) * (wt / base_wt), 1),
            },
        }
    ing_weights = payload.get("ingredients") or {}
    clean_weights = {str(k): float(v) for k, v in ing_weights.items() if float(v) > 0}
    res = predictor.calculate_custom_nutrition(food_name, clean_weights)
    if res:
        return res
    # Fallback macro sum directly from ingredient macro table
    p = c = f = fib = 0.0
    for ing, wt in clean_weights.items():
        m = predictor._match_ingredient_macro(ing)
        p += (wt * m["p"]) / 100.0
        c += (wt * m["c"]) / 100.0
        f += (wt * m["f"]) / 100.0
        fib += (wt * m["fib"]) / 100.0
    cal = round(4.0 * c + 4.0 * p + 9.0 * f, 1)
    return {
        "food_name": food_name,
        "prep_mode": "home_custom",
        "total_weight_g": round(sum(clean_weights.values()), 1),
        "ingredients": clean_weights,
        "nutrition": {
            "calories_kcal": cal,
            "protein_g": round(p, 1),
            "carbs_g": round(c, 1),
            "carbohydrates_g": round(c, 1),
            "fat_g": round(f, 1),
            "fiber_g": round(fib, 1),
        },
    }


@app.get("/collected-stats")
def collected_stats() -> dict[str, Any]:
    img_dir = COLLECTED_DIR / "images"
    lbl_dir = COLLECTED_DIR / "labels"
    n_imgs = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
    n_lbls = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
    return {
        "collected_dir": str(COLLECTED_DIR),
        "images": n_imgs,
        "gemini_labels": n_lbls,
        "gemini_key_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
    }


@app.get("/collected-list")
def collected_list(limit: int = 100) -> dict[str, Any]:
    meta_path = COLLECTED_DIR / "metadata.jsonl"
    lbl_dir = COLLECTED_DIR / "labels"
    items: list[dict[str, Any]] = []
    if meta_path.exists():
        lines = [l for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for raw in reversed(lines[-max(1, min(limit, 500)):]):
            try:
                rec = json.loads(raw)
                sid = rec.get("id", "")
                rec["has_label"] = (lbl_dir / f"{sid}.txt").exists()
                items.append(rec)
            except Exception:
                continue
    return {"count": len(items), "items": items}


@app.get("/collected-item/{sample_id}")
def collected_item(sample_id: str) -> dict[str, Any]:
    safe_id = Path(sample_id).name
    img_path = COLLECTED_DIR / "images" / f"{safe_id}.jpg"
    lbl_path = COLLECTED_DIR / "labels" / f"{safe_id}.txt"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample {safe_id} not found")
    yolo = STATE.get("yolo")
    names = {int(k): v for k, v in yolo.names.items()} if yolo is not None else {}
    label_text = lbl_path.read_text(encoding="utf-8") if lbl_path.exists() else ""
    return {
        "id": safe_id,
        "image_base64": base64.b64encode(img_path.read_bytes()).decode("ascii"),
        "label_text": label_text,
        "names": names,
    }


@app.post("/collected-delete")
def collected_delete(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    raw_ids = payload.get("ids") or []
    target_ids = {Path(str(sid)).name for sid in raw_ids if str(sid).strip()}
    if not target_ids:
        return {"deleted": [], "count": 0}

    deleted: list[str] = []
    for sid in sorted(target_ids):
        removed_any = False
        for p in (COLLECTED_DIR / "images" / f"{sid}.jpg", COLLECTED_DIR / "labels" / f"{sid}.txt"):
            if p.exists():
                p.unlink()
                removed_any = True
        if removed_any:
            deleted.append(sid)

    meta_path = COLLECTED_DIR / "metadata.jsonl"
    if meta_path.exists():
        kept_lines = []
        for raw in meta_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                if rec.get("id") in target_ids:
                    if rec.get("id") not in deleted:
                        deleted.append(rec["id"])
                    continue
            except Exception:
                pass
            kept_lines.append(raw)
        meta_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    return {"deleted": deleted, "count": len(deleted)}


def _annotate_with_gemini_bg(sample_id: str, img_path: Path, model_items: list[dict[str, Any]]) -> None:
    """Save Gemini Vision YOLO labels in the background without delaying user predictions."""
    lbl_dir = COLLECTED_DIR / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    meta_path = COLLECTED_DIR / "metadata.jsonl"

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    yolo = STATE.get("yolo")
    gemini_status = "skipped_no_key"
    yolo_lines: list[str] = []

    if api_key and yolo is not None:
        names: dict[int, str] = yolo.names
        valid_ids = {int(k) for k in names}
        class_menu = "\n".join(f"{int(k)}: {v}" for k, v in sorted(names.items()))
        prompt = (
            "Detect EVERY visible food dish, rice mound, curry bowl, chutney, bread, sweet, or side item in this meal image.\n"
            "Return ONLY a JSON array of objects, each with:\n"
            '- "class_id": integer from the allowed list below\n'
            '- "box_2d": [ymin, xmin, ymax, xmax] normalized from 0 to 1000\n\n'
            f"Allowed class_ids:\n{class_menu}\n\n"
            "Only label real food items/bowls. Do NOT label empty leaf, steel rim, spoons, or tables. Output pure JSON array only."
        )
        b64_img = base64.b64encode(img_path.read_bytes()).decode("ascii")
        headers = {"Content-Type": "application/json", "X-goog-api-key": api_key}
        payload = {
            "contents": [{"parts": [{"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        for model_name in GEMINI_MODELS_CASCADE:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=45)
                if resp.status_code == 200:
                    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    if text.startswith("```"):
                        text = text.strip("`").replace("json", "", 1).strip()
                    parsed = json.loads(text)
                    for item in parsed:
                        try:
                            cid_raw = item.get("class_id")
                            cid = int(cid_raw[0] if isinstance(cid_raw, list) else cid_raw)
                            if cid not in valid_ids:
                                continue
                            box_raw = item.get("box_2d")
                            if not isinstance(box_raw, list) or len(box_raw) != 4:
                                continue
                            ymin, xmin, ymax, xmax = [max(0.0, min(float(v) / 1000.0, 1.0)) for v in box_raw]
                            bw, bh = xmax - xmin, ymax - ymin
                            if bw < 0.025 or bh < 0.025 or (bw > 0.94 and bh > 0.94):
                                continue
                            yolo_lines.append(f"{cid} {(xmin + xmax) / 2.0:.6f} {(ymin + ymax) / 2.0:.6f} {bw:.6f} {bh:.6f}")
                        except Exception:
                            continue
                    if yolo_lines:
                        (lbl_dir / f"{sample_id}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                    gemini_status = f"ok:{model_name}"
                    break
                gemini_status = f"http_{resp.status_code}:{model_name}"
            except Exception as exc:
                gemini_status = f"err:{model_name}:{exc}"

    record = {
        "id": sample_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_version": MODEL_VERSION,
        "model_items": [{"name": it["name"], "confidence": it["confidence"], "box_xyxy": it["box_xyxy"]} for it in model_items],
        "gemini_boxes": len(yolo_lines),
        "gemini_status": gemini_status,
    }
    with meta_path.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps(record) + "\n")


def _draw_food_shape_annotations(pil_img: Image.Image, items: list[dict[str, Any]], shape_seg: bool = True) -> np.ndarray:
    """Draw food-shape MobileSAM contours + translucent fill + collision-avoiding labels."""
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    if not items:
        return img_bgr

    palette = [
        (255, 87, 34), (46, 125, 50), (30, 136, 229), (156, 39, 176),
        (245, 124, 0), (0, 150, 136), (194, 24, 91), (93, 64, 55),
    ]
    thickness = max(2, int(min(w, h) / 260))
    font_scale = max(0.52, min(w, h) / 950.0)

    sam_masks = None
    sam_model = STATE.get("sam")
    if shape_seg and sam_model is not None:
        try:
            bboxes = [it["box_xyxy"] for it in items]
            sam_res = sam_model.predict(source=img_bgr, bboxes=bboxes, verbose=False)[0]
            if sam_res.masks is not None and len(sam_res.masks.data) == len(items):
                sam_masks = sam_res.masks.data.cpu().numpy()
        except Exception:
            sam_masks = None

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    render_items = []
    for idx, it in enumerate(items):
        x1, y1, x2, y2 = [int(v) for v in it["box_xyxy"]]
        box_area = max(1, (x2 - x1) * (y2 - y1))
        clean_mask = None
        mask_area = box_area
        if sam_masks is not None:
            m = cv2.resize((sam_masks[idx] > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, morph_kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, morph_kernel)
            area_px = int(m.sum())
            if area_px > max(100, int(0.05 * box_area)):
                clean_mask = m
                mask_area = area_px
        render_items.append({"item": it, "box": (x1, y1, x2, y2), "mask": clean_mask, "area": mask_area, "idx": idx})

    render_order = sorted(render_items, key=lambda r: -r["area"])
    overlay = img_bgr.copy()
    label_specs = []
    for r in render_order:
        it = r["item"]
        x1, y1, x2, y2 = r["box"]
        rgb_col = palette[r["idx"] % len(palette)]
        bgr_col = (rgb_col[2], rgb_col[1], rgb_col[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if r["mask"] is not None:
            overlay[r["mask"] > 0] = bgr_col
            cnts, _ = cv2.findContours(r["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_cnts = []
            for cnt in cnts:
                if cv2.contourArea(cnt) >= 80:
                    eps = 0.004 * cv2.arcLength(cnt, True)
                    valid_cnts.append(cv2.approxPolyDP(cnt, eps, True))
            if valid_cnts:
                cv2.drawContours(img_bgr, valid_cnts, -1, bgr_col, thickness, lineType=cv2.LINE_AA)
                largest_cnt = max(valid_cnts, key=cv2.contourArea)
                mom = cv2.moments(largest_cnt)
                if mom["m00"] > 0:
                    cx = int(mom["m10"] / mom["m00"])
                    cy = int(mom["m01"] / mom["m00"])
        else:
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), bgr_col, thickness)
        label_specs.append((f"{it['name']} {it['confidence']:.0f}%", bgr_col, cx, cy))

    if any(r["mask"] is not None for r in render_order):
        img_bgr = cv2.addWeighted(overlay, 0.28, img_bgr, 0.72, 0)

    placed_rects = []
    for label, bgr_col, cx, cy in label_specs:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        pad_x, pad_y = 8, 6
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        lx = max(4, min(w - bw - 4, cx - bw // 2))
        ly = max(4, min(h - bh - 4, cy - bh // 2))
        for step in range(8):
            cand = (lx, ly, lx + bw, ly + bh)
            if not any(not (cand[2] < p[0] or cand[0] > p[2] or cand[3] < p[1] or cand[1] > p[3]) for p in placed_rects):
                break
            offset = ((step // 2) + 1) * (bh + 6) * (1 if step % 2 == 0 else -1)
            ly = max(4, min(h - bh - 4, (cy - bh // 2) + offset))
        placed_rects.append((lx, ly, lx + bw, ly + bh))
        cv2.rectangle(img_bgr, (lx, ly), (lx + bw, ly + bh), (20, 20, 20), -1)
        cv2.rectangle(img_bgr, (lx, ly), (lx + bw, ly + bh), bgr_col, 2)
        cv2.putText(img_bgr, label, (lx + pad_x, ly + pad_y + th), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img_bgr


def _predict_with_gemini(pil_img: Image.Image) -> list[dict[str, Any]]:
    """Optional Gemini Vision food detection + ingredient & nutrition estimation."""
    api_key = (os.environ.get("GEMINI_FOOD_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_FOOD_API_KEY is not configured on the server.")

    w, h = pil_img.size
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        "Detect EVERY visible food dish, rice mound, curry bowl, chutney, bread, sweet, or side item in this meal image.\n"
        "For EACH item return a JSON object with:\n"
        '- "name": concise dish name (e.g. "Masala dosa", "Sambar", "Coconut chutney", "Rava kesari")\n'
        '- "confidence": number 70 to 99\n'
        '- "box_2d": [ymin, xmin, ymax, xmax] normalized 0 to 1000\n'
        '- "category": cuisine/category (e.g. "South Indian", "Chinese", "Dessert")\n'
        '- "estimated_weight_g": estimated serving weight in grams (number)\n'
        '- "ingredients": array of [ingredient_name, 0.95, grams] (3 to 7 main ingredients)\n'
        '- "nutrition": {"calories_kcal": number, "protein_g": number, "carbohydrates_g": number, "fat_g": number, "fiber_g": number, "sodium_mg": number}\n'
        "Return ONLY a valid JSON array."
    )
    headers = {"Content-Type": "application/json", "X-goog-api-key": api_key}
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }

    last_err = "All Gemini models failed"
    for model_name in GEMINI_MODELS_CASCADE:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=15)
            if resp.status_code == 200:
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text.startswith("```"):
                    text = text.strip("`").replace("json", "", 1).strip()
                parsed = json.loads(text)
                out_items = []
                for idx, raw in enumerate(parsed):
                    try:
                        box_raw = raw.get("box_2d")
                        if not isinstance(box_raw, list) or len(box_raw) != 4:
                            continue
                        ymin, xmin, ymax, xmax = [max(0.0, min(float(v) / 1000.0, 1.0)) for v in box_raw]
                        x1, y1, x2, y2 = round(xmin * w, 1), round(ymin * h, 1), round(xmax * w, 1), round(ymax * h, 1)
                        if (x2 - x1) < 12 or (y2 - y1) < 12:
                            continue
                        wt = float(raw.get("estimated_weight_g") or 150)
                        nut = raw.get("nutrition") or {}
                        out_items.append({
                            "class_id": idx,
                            "name": str(raw.get("name") or f"Dish {idx + 1}"),
                            "confidence": round(float(raw.get("confidence") or 90.0), 2),
                            "box_xyxy": [x1, y1, x2, y2],
                            "category": str(raw.get("category") or "Food"),
                            "portion_size": f"1 serving (~{int(round(wt))}g)",
                            "estimated_weight_g": wt,
                            "ingredients": raw.get("ingredients") or [],
                            "nutrition": {
                                "calories_kcal": float(nut.get("calories_kcal") or 0.0),
                                "protein_g": float(nut.get("protein_g") or 0.0),
                                "carbohydrates_g": float(nut.get("carbohydrates_g") or 0.0),
                                "fat_g": float(nut.get("fat_g") or 0.0),
                                "fiber_g": float(nut.get("fiber_g") or 0.0),
                                "sodium_mg": float(nut.get("sodium_mg") or 0.0),
                            },
                            "cooking_method": f"Estimated by Gemini Vision ({model_name})",
                        })
                    except Exception:
                        continue
                return out_items
            last_err = f"{model_name} HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as exc:
            last_err = f"{model_name} exc: {exc}"
    raise HTTPException(status_code=502, detail=f"Gemini prediction failed: {last_err}")


@app.post("/predict")
async def predict(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    multi_food: bool = Form(True),
    shape_seg: bool = Form(True),
    engine: str = Form("trained"),
    yolo_model: str = Form(""),
    recipe_type: str = Form("hotel"),
    return_image: bool = Form(False),
) -> dict[str, Any]:
    if STATE.get("yolo") is None:
        raise HTTPException(status_code=503, detail="Models are still loading.")

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        # Cap image size at 1024px max side for fast CPU inference & MobileSAM segmentation
        if max(pil_img.size) > 1024:
            pil_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    mode = engine.strip().lower()
    use_gemini = mode == "gemini"
    use_both = mode == "both"
    items: list[dict[str, Any]] = []
    totals: dict[str, float] = {}
    gemini_items: list[dict[str, Any]] = []
    gemini_totals: dict[str, float] = {}

    chosen_yolo_ver = _normalize_yolo_version(yolo_model or MODEL_VERSION)

    def _run_trained() -> tuple[list[dict[str, Any]], dict[str, float]]:
        nonlocal chosen_yolo_ver
        try:
            chosen_yolo_ver, active_yolo = _get_yolo_model(yolo_model or MODEL_VERSION)
        except Exception as m_exc:
            raise HTTPException(status_code=400, detail=f"Requested YOLO model unavailable: {m_exc}") from m_exc
        detections = _detect_dishes(pil_img, conf=conf, iou=iou, multi_food=multi_food, yolo_model=active_yolo)
        predictor: IngredientNutritionPredictor = STATE["ingredient_predictor"]
        t_items: list[dict[str, Any]] = []
        t_totals: dict[str, float] = {}
        pred_cache: dict[str, dict[str, Any]] = {}
        for det in detections:
            dname = det["name"]
            if dname not in pred_cache:
                pred_cache[dname] = predictor.predict(dname)
            pred = pred_cache[dname]
            nut = pred.get("nutrition", {})
            for k, v in nut.items():
                if isinstance(v, (int, float)):
                    t_totals[k] = round(t_totals.get(k, 0.0) + float(v), 2)
            t_items.append({
                "class_id": det["class_id"],
                "name": det["name"],
                "confidence": det["confidence"],
                "box_xyxy": det["box_xyxy"],
                "category": pred.get("category", ""),
                "portion_size": pred.get("portion_size", ""),
                "estimated_weight_g": pred.get("estimated_weight_g"),
                "ingredients": pred.get("predicted_ingredients") or pred.get("ingredients") or [],
                "nutrition": nut,
                "home_hotel_recipe": get_home_hotel_recipe(dname),
                "cooking_method": pred.get("cooking_method", ""),
            })
        return t_items, t_totals

    def _run_gemini() -> tuple[list[dict[str, Any]], dict[str, float]]:
        g_items = _predict_with_gemini(pil_img)
        g_totals: dict[str, float] = {}
        for it in g_items:
            for k, v in (it.get("nutrition") or {}).items():
                if isinstance(v, (int, float)):
                    g_totals[k] = round(g_totals.get(k, 0.0) + float(v), 2)
        return g_items, g_totals

    gemini_error: str | None = None
    warning_msg: str | None = None

    if use_both:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tr = pool.submit(_run_trained)
            f_gm = pool.submit(_run_gemini)
            items, totals = f_tr.result()
            try:
                gemini_items, gemini_totals = f_gm.result()
            except Exception as g_exc:
                gemini_error = getattr(g_exc, "detail", str(g_exc))
                warning_msg = "Gemini API limit reached — showing Our Trained Model response."
    elif use_gemini:
        try:
            items, totals = _run_gemini()
        except Exception as g_exc:
            gemini_error = getattr(g_exc, "detail", str(g_exc))
            warning_msg = "Gemini API limit reached — switched to Our Trained Model response."
            items, totals = _run_trained()
            use_gemini = False
    else:
        items, totals = _run_trained()

    resp: dict[str, Any] = {
        "status": "ok",
        "model_version": "both" if (use_both and not gemini_error) else ("gemini" if use_gemini else chosen_yolo_ver),
        "yolo_model": chosen_yolo_ver,
        "engine": "trained" if (use_gemini is False and not use_both) else ("both" if use_both else "gemini"),
        "image_size": [pil_img.size[0], pil_img.size[1]],
        "count": len(items),
        "items": items,
        "total_nutrition": totals,
    }
    if warning_msg:
        resp["warning"] = warning_msg
    if gemini_error:
        resp["gemini_error"] = gemini_error

    if use_both and not gemini_error:
        t_set = {it["name"].strip().lower(): it["name"] for it in items}
        g_set = {it["name"].strip().lower(): it["name"] for it in gemini_items}
        matched_keys = sorted(set(t_set) & set(g_set))
        union_keys = set(t_set) | set(g_set)
        agreement_pct = round(100.0 * len(matched_keys) / max(1, len(union_keys)), 1)

        macro_diff = {}
        for mk in ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g"):
            tv = float(totals.get(mk, 0.0))
            gv = float(gemini_totals.get(mk, 0.0))
            diff = round(tv - gv, 2)
            base = max(abs(tv), abs(gv), 1e-6)
            diff_pct = round(100.0 * abs(diff) / base, 1) if (tv or gv) else 0.0
            macro_diff[mk] = {
                "trained": round(tv, 1),
                "gemini": round(gv, 1),
                "diff": round(diff, 1),
                "diff_pct": diff_pct,
            }

        resp["gemini_count"] = len(gemini_items)
        resp["gemini_items"] = gemini_items
        resp["gemini_total_nutrition"] = gemini_totals
        resp["comparison"] = {
            "trained_count": len(items),
            "gemini_count": len(gemini_items),
            "matched_dishes": [t_set[k] for k in matched_keys],
            "only_trained": [t_set[k] for k in sorted(set(t_set) - set(g_set))],
            "only_gemini": [g_set[k] for k in sorted(set(g_set) - set(t_set))],
            "dish_agreement_pct": agreement_pct,
            "macros": macro_diff,
        }

    if return_image:
        canvas = _draw_food_shape_annotations(pil_img, items, shape_seg=shape_seg)
        ok, enc = cv2.imencode(".jpg", canvas)
        if ok:
            resp["annotated_image_base64"] = base64.b64encode(enc.tobytes()).decode("ascii")
        if use_both and not gemini_error:
            g_canvas = _draw_food_shape_annotations(pil_img, gemini_items, shape_seg=shape_seg)
            ok_g, enc_g = cv2.imencode(".jpg", g_canvas)
            if ok_g:
                resp["gemini_annotated_image_base64"] = base64.b64encode(enc_g.tobytes()).decode("ascii")

    # Persist every uploaded/captured image on VPS and auto-annotate with Gemini in background
    img_dir = COLLECTED_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sample_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    saved_img_path = img_dir / f"{sample_id}.jpg"
    pil_img.save(saved_img_path, format="JPEG", quality=92)
    background_tasks.add_task(_annotate_with_gemini_bg, sample_id, saved_img_path, items)

    return resp

