"""Version 6 R2 Multi-Dish Re-Annotation Pipeline (Offline + Optional Gemini).

Targets the 684 base multi-dish images (`v3_bananaleaf_*`, `v3_platter_*`,
`v3_huggig_*`) across `train`, `val`, and `test`, plus deterministically syncs
all 391 derived `v4_rot_*` training augmentation labels in
`Food_Detection/DataSet/Version6 Used Data/`.

Pipeline:
- Idempotency: Always reads clean pre-R2 base boxes from read-only
  `Food_Detection/DataSet/Version5 Used Data/labels/{split}/{stem}.txt`.
- Step A: Extracts frozen L2-normalized `convnext_small` features (from V4
  `food_crop_classifier_v4_best.pt`) on V6 single-dish crops across all 233
  classes and trains a temperature-calibrated cosine-logit linear probe in pure
  PyTorch so all 233 class scores are calibrated softmax probabilities.
- Step B: Audits existing V5 boxes (`pad_frac=0.10`) and relabels ONLY
  high-confidence domain-plausible transitions (`conf >= 0.70`,
  `margin >= 0.15` over existing label probability).
- Step C: Proposes unlabeled dishes via HSV food-pile segmentation, leaf-masked
  HoughCircles, and targeted `mobile_sam.pt` foreground prompts on uncovered
  regions, filtering overlaps (`IoU >= 0.30`), sub-box containment
  (`IoA >= 0.55`), giant multi-dish boxes, and empty-surface/leaf/flower
  false positives, then accepts proposals with calibrated `conf >= 0.72`.
- Step D: Applies `verified_v6_overrides.json`, enforces bounds
  (`0.002 <= bw*bh <= 0.85`, `0 <= cid < 233`, `>= 1` box, same-class NMS
  `IoU < 0.80`), deterministically syncs `v4_rot_*` labels in `train`, writes
  `v6_reannotation_report.json`, and optionally renders numbered-box inspection
  samples (`--render-samples`).
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from ultralytics import SAM
import yaml

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Food_Detection.stage2_crop_classifier import (  # noqa: E402
    extract_padded_crop,
    load_crop_classifier_bundle,
)

V5_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version5 Used Data"
V6_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version6 Used Data"
V4_STAGE2_CKPT = (
    ROOT_DIR / "Food_Detection" / "Models" / "Food Detection" / "Version4" / "food_crop_classifier_v4_best.pt"
)
MOBILE_SAM_PATH = ROOT_DIR / "mobile_sam.pt"
DEFAULT_OVERRIDES_PATH = THIS_DIR / "verified_v6_overrides.json"

MULTIDISH_PREFIXES = ("v3_bananaleaf_", "v3_platter_", "v3_huggig_")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ROT_TAGS = ("_r90_bright", "_r270_dim", "_flip_bright", "_dim")

NON_PLATE_AUTO_ADD_NAMES = {
    "Water",
    "Tender coconut water",
    "Soft drinks",
    "Energy drinks",
    "Creatine",
    "Protein bars",
    "Almonds",
    "Cashews",
    "Walnuts",
    "Pistachios",
    "Peanuts",
    "Hazelnuts",
    "Brazil nuts",
    "Macadamia nuts",
    "Pecans",
    "Chia seeds",
    "Flax seeds",
    "Pumpkin seeds",
    "Sunflower seeds",
    "Sesame seeds",
    "Watermelon seeds",
    "Melon seeds",
    "Hemp seeds",
    "Basil seeds",
    "Poppy seeds",
    "Cornflakes",
    "Muesli",
    "Granola",
    "Peanut butter",
    "Popcorn",
    "Biscuits",
    "Dark chocolate",
}

WESTERN_ANCHOR_NAMES = {
    "Pizza",
    "Burger",
    "French fries",
    "Sandwich",
    "Wraps",
    "Shawarma",
    "Tacos",
    "Pasta",
    "Macaroni",
    "Hot dogs",
    "Nachos",
    "Momos",
    "Noodles",
}

SOUTH_INDIAN_SADYA_NAMES = {
    "Pickle",
    "Inji puli",
    "Banana chips",
    "Sharkara varatti",
    "Pachadi",
    "Pulissery",
    "Vathal kuzhambu",
    "Erissery",
    "Olan",
    "Keerai poriyal",
    "Potato poriyal",
    "Vazhakkai varuval",
    "Podi",
    "Avial",
}

STEP_C_EXCLUDED_NAMES = NON_PLATE_AUTO_ADD_NAMES | {"Mysore pak", "Kozhukattai"}


def _is_same_or_child(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_safe_paths(v5_dir: Path, v6_dir: Path) -> None:
    protected = [
        v5_dir,
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version3 Used Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version4 Used Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version4 Crop Classifier Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version5 Used Data",
    ]
    v6_res = v6_dir.resolve()
    for p in protected:
        p_res = p.resolve()
        if _is_same_or_child(v6_res, p_res) or _is_same_or_child(p_res, v6_res):
            raise ValueError(f"Unsafe V6 output dir '{v6_res}' overlaps protected '{p_res}'.")
    if not (v5_dir / "dataset.yaml").is_file():
        raise FileNotFoundError(f"V5 dataset.yaml not found at {v5_dir}")
    if not (v6_dir / "dataset.yaml").is_file():
        raise FileNotFoundError(f"V6 dataset.yaml not found at {v6_dir}")


def load_v6_names(v6_dir: Path) -> tuple[dict[int, str], dict[str, int]]:
    cfg = yaml.safe_load((v6_dir / "dataset.yaml").read_text(encoding="utf-8"))
    id_to_name = {int(k): str(v) for k, v in cfg["names"].items()}
    name_to_id = {v: k for k, v in id_to_name.items()}
    assert len(id_to_name) == 233, f"Expected 233 classes in V6 dataset.yaml, got {len(id_to_name)}"
    return id_to_name, name_to_id


def parse_yolo_file(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = [float(x) for x in parts[1:5]]
        boxes.append((cid, xc, yc, bw, bh))
    return boxes


def format_yolo_lines(boxes: list[tuple[int, float, float, float, float]]) -> str:
    return "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes) + "\n"


def box_xywh_to_xyxy(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    xc, yc, bw, bh = box
    return (xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0)


def box_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    x1a, y1a, x2a, y2a = box_xywh_to_xyxy(b1)
    x1b, y1b, x2b, y2b = box_xywh_to_xyxy(b2)
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = max(1e-9, b1[2] * b1[3] + b2[2] * b2[3] - inter)
    return inter / union


def box_inter_over_a(b_a: tuple[float, float, float, float], b_b: tuple[float, float, float, float]) -> float:
    x1a, y1a, x2a, y2a = box_xywh_to_xyxy(b_a)
    x1b, y1b, x2b, y2b = box_xywh_to_xyxy(b_b)
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-9, b_a[2] * b_a[3])
    return inter / area_a


def build_domain_transitions(name_to_id: dict[str, int]) -> dict[int, set[int]]:
    """Domain-plausible transition sets for Step B existing box audit."""
    groups_by_name: list[tuple[list[str], list[str]]] = [
        # Condiments / pickles / chutneys / podi
        (
            ["Chutney", "Tomato chutney", "Coconut chutney", "Mint chutney", "Pickle", "Inji puli", "Podi", "Dal", "Pappu", "Sambar"],
            ["Pickle", "Inji puli", "Podi", "Pachadi", "Chutney", "Tomato chutney", "Coconut chutney", "Mint chutney", "Rasam", "Curd"],
        ),
        # Crispy snacks / chips / jaggery banana / vada / bajji
        (
            ["Chicken fry", "Bonda", "Dates", "Halwa", "Cutlet", "Samosa", "Vada", "Bajji"],
            ["Sharkara varatti", "Unniyappam", "Banana chips", "Paniyaram", "Punugulu", "Curd vada", "Kozhukattai", "Mirchi bajji"],
        ),
        (
            ["Bajji", "Appalam", "Potato", "Murukku", "Poori"],
            ["Banana chips", "Mirchi bajji", "Vazhakkai varuval", "Appalam", "Poori"],
        ),
        (
            ["Vada"],
            ["Curd vada", "Paniyaram", "Punugulu", "Unniyappam", "Vada"],
        ),
        # Yogurt / coconut / Sadya gravies
        (
            ["Curd", "Avial", "Kootu", "Kurma", "Mixed vegetable salad", "Coconut chutney", "Beetroot poriyal"],
            ["Pachadi", "Pulissery", "Olan", "Erissery", "Avial", "Kootu", "Curd"],
        ),
        (
            ["Sambar", "Dal", "Curd", "Rasam", "Kootu", "Kurma", "Vegetable curry", "Brinjal", "Chicken curry", "Mutton curry", "Payasam"],
            ["Pulissery", "Vathal kuzhambu", "Erissery", "Pappu", "Dal", "Sambar", "Rasam", "Kootu", "Payasam", "Kurma"],
        ),
        # Poriyals / stir-fries (exclude Vegetable curry -> Keerai poriyal; okra/mixed veg != spinach)
        (
            ["Poriyal", "Spinach", "Amaranth leaves", "Cabbage", "Beans", "Beetroot poriyal", "Carrot poriyal", "Potato", "Brinjal", "Mixed vegetable salad"],
            ["Keerai poriyal", "Potato poriyal", "Vazhakkai varuval", "Beetroot poriyal", "Carrot poriyal", "Poriyal", "Pachadi", "Erissery", "Avial"],
        ),
        # Sweets
        (
            ["Halwa", "Pongal", "Payasam", "Kheer", "Laddu", "Gulab jamun", "Rasgulla", "Cake", "Ghee"],
            ["Rava kesari", "Mysore pak", "Unniyappam", "Kozhukattai", "Payasam", "Halwa", "Laddu"],
        ),
        # Tiffin / dosas (avoid false Dosa -> Rava dosa auto-transitions)
        (
            ["Dosa", "Masala dosa", "Ragi dosa", "Adai", "Appam", "Idli"],
            ["Uttapam", "Pesarattu", "Set dosa", "Dosa", "Masala dosa", "Appam", "Kozhukattai"],
        ),
        # Breads / parotta
        (
            ["Chapati", "Parotta", "Naan", "Poori", "Fried rice"],
            ["Kothu parotta", "Parotta", "Chapati", "Appam", "Kozhukattai"],
        ),
        # Rice dishes
        (
            ["Rice", "Lemon rice", "Curd rice", "Tomato rice", "Sambar rice", "Rasam rice", "Pulao", "Kichadi", "Vegetable pulao", "Vegetable fried rice", "Fried rice", "Chicken biryani", "Mutton biryani"],
            ["Tamarind rice", "Coconut rice", "Bisibelebath", "Lemon rice", "Curd rice", "Tomato rice", "Sambar rice", "Rasam rice", "Rice"],
        ),
    ]
    transitions: dict[int, set[int]] = defaultdict(set)
    for srcs, dsts in groups_by_name:
        dst_ids = {name_to_id[d] for d in dsts if d in name_to_id}
        for s in srcs:
            if s in name_to_id:
                transitions[name_to_id[s]].update(dst_ids)
    return transitions


class CosineLogitProbe(nn.Module):
    def __init__(self, init_weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(init_weight.clone())
        self.bias = nn.Parameter(torch.zeros(init_weight.shape[0]))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.temperature = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.weight, dim=-1)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        return scale * (x @ w_norm.T) + self.bias

    def calibrated_probs(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x) / max(0.2, float(self.temperature))
        return torch.softmax(logits, dim=-1)


def preprocess_crop_pil(
    crop: Image.Image, img_size: int, norm_mean: np.ndarray, norm_std: np.ndarray
) -> torch.Tensor:
    crop_resized = crop.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(crop_resized, dtype=np.float32) / 255.0
    arr = (arr - norm_mean) / norm_std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def extract_convnext_features_batch(
    backbone: nn.Module, tensors: list[torch.Tensor], batch_size: int = 32
) -> torch.Tensor:
    if not tensors:
        return torch.empty((0, 768), dtype=torch.float32)
    feats_list: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i : i + batch_size])
            x = backbone.features(batch)
            x = backbone.avgpool(x)
            x = backbone.classifier[0](x)
            x = backbone.classifier[1](x)
            x = F.normalize(x, dim=-1)
            feats_list.append(x.cpu())
    return torch.cat(feats_list, dim=0)


def collect_and_extract_probe_features(
    v6_dir: Path,
    backbone: nn.Module,
    split: str,
    nc: int,
    img_size: int,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    max_per_class: int,
    new_class_max: int | None = None,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream-collect single-dish crops and extract frozen 768-d features in small batches."""
    rng = random.Random(seed)
    img_dir = v6_dir / "images" / split
    lbl_dir = v6_dir / "labels" / split
    img_map = {
        p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }

    single_non_multi: dict[int, list[tuple[Path, tuple[float, float, float, float]]]] = defaultdict(list)
    multi_box_non_multi: dict[int, list[tuple[Path, tuple[float, float, float, float]]]] = defaultdict(list)
    fallback_multi: dict[int, list[tuple[Path, tuple[float, float, float, float]]]] = defaultdict(list)

    for lp in sorted(lbl_dir.glob("*.txt")):
        stem = lp.stem
        if stem.startswith("v4_rot_"):
            continue
        img_p = img_map.get(stem)
        if img_p is None:
            continue
        boxes = parse_yolo_file(lp)
        if not boxes:
            continue
        is_multi_plate = stem.startswith(MULTIDISH_PREFIXES)
        if not is_multi_plate and len(boxes) == 1:
            cid, xc, yc, bw, bh = boxes[0]
            if 0 <= cid < nc:
                single_non_multi[cid].append((img_p, (xc, yc, bw, bh)))
        elif not is_multi_plate:
            for cid, xc, yc, bw, bh in boxes:
                if 0 <= cid < nc:
                    multi_box_non_multi[cid].append((img_p, (xc, yc, bw, bh)))
        else:
            for cid, xc, yc, bw, bh in boxes:
                if 0 <= cid < nc:
                    fallback_multi[cid].append((img_p, (xc, yc, bw, bh)))

    selected_items: list[tuple[int, Path, tuple[float, float, float, float]]] = []
    for cid in range(nc):
        cap = new_class_max if (new_class_max is not None and cid >= 203) else max_per_class
        pool = list(single_non_multi[cid])
        rng.shuffle(pool)
        chosen = pool[:cap]
        if len(chosen) < min(12, cap):
            extra = list(multi_box_non_multi[cid])
            rng.shuffle(extra)
            chosen.extend(extra[: cap - len(chosen)])
        if len(chosen) < min(5, cap):
            extra2 = list(fallback_multi[cid])
            rng.shuffle(extra2)
            chosen.extend(extra2[: cap - len(chosen)])
        for img_p, b in chosen:
            selected_items.append((cid, img_p, b))

    by_img: dict[Path, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    for cid, img_p, b in selected_items:
        by_img[img_p].append((cid, b))

    feats_chunks: list[torch.Tensor] = []
    labels_all: list[int] = []
    buf_tensors: list[torch.Tensor] = []
    processed = 0
    total_target = len(selected_items)

    def flush_buf() -> None:
        if not buf_tensors:
            return
        with torch.no_grad():
            batch = torch.stack(buf_tensors)
            x = backbone.features(batch)
            x = backbone.avgpool(x)
            x = backbone.classifier[0](x)
            x = backbone.classifier[1](x)
            x = F.normalize(x, dim=-1)
            feats_chunks.append(x.cpu())
        buf_tensors.clear()

    for img_p, entries in by_img.items():
        try:
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                for cid, (xc, yc, bw, bh) in entries:
                    x1 = (xc - bw / 2.0) * w
                    y1 = (yc - bh / 2.0) * h
                    x2 = (xc + bw / 2.0) * w
                    y2 = (yc + bh / 2.0) * h
                    crop = extract_padded_crop(rgb, (x1, y1, x2, y2), pad_frac=0.10)
                    buf_tensors.append(preprocess_crop_pil(crop, img_size, norm_mean, norm_std))
                    labels_all.append(cid)
                    processed += 1
                    if len(buf_tensors) >= batch_size:
                        flush_buf()
                        if processed % 1024 == 0:
                            print(f"    [{split}] extracted {processed}/{total_target} crops...", flush=True)
        except Exception:
            continue

    flush_buf()
    gc.collect()
    feats = torch.cat(feats_chunks, dim=0) if feats_chunks else torch.empty((0, 768), dtype=torch.float32)
    return feats, torch.tensor(labels_all, dtype=torch.long)


def train_step_a_probe(
    v6_dir: Path,
    bundle: dict[str, Any],
    nc: int = 233,
    max_train_per_class: int = 12,
    new_class_train_max: int = 28,
    max_val_per_class: int = 4,
    seed: int = 42,
    probe_cache: Path | None = None,
) -> tuple[CosineLogitProbe, dict[str, Any]]:
    """Step A: Extract frozen ConvNeXt features and train calibrated 233-class probe."""
    torch.manual_seed(seed)
    model = bundle["model"]
    img_size = int(bundle.get("img_size", 224))
    norm_mean = np.asarray(bundle.get("norm_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    norm_std = np.asarray(bundle.get("norm_std", [0.229, 0.224, 0.225]), dtype=np.float32)

    if probe_cache is not None and probe_cache.is_file():
        cached = torch.load(str(probe_cache), map_location="cpu", weights_only=False)
        probe = CosineLogitProbe(cached["weight"].clone())
        probe.load_state_dict(cached["state_dict"])
        probe.temperature = float(cached["temperature"])
        probe.eval()
        print(f"Step A: Loaded cached calibrated probe from {probe_cache}", flush=True)
        return probe, dict(cached["stats"])

    print("Step A: Streaming single-dish crops + frozen convnext_small feature extraction...", flush=True)
    tr_feats, tr_y = collect_and_extract_probe_features(
        v6_dir,
        model,
        "train",
        nc,
        img_size,
        norm_mean,
        norm_std,
        max_train_per_class,
        new_class_max=new_class_train_max,
        batch_size=32,
        seed=seed,
    )
    va_feats, va_y = collect_and_extract_probe_features(
        v6_dir,
        model,
        "val",
        nc,
        img_size,
        norm_mean,
        norm_std,
        max_val_per_class,
        new_class_max=6,
        batch_size=32,
        seed=seed + 1,
    )
    tr_labels = tr_y.tolist()
    va_labels = va_y.tolist()
    print(
        f"  Extracted train_feats={tuple(tr_feats.shape)} (classes={len(set(tr_labels))}), "
        f"val_feats={tuple(va_feats.shape)} (classes={len(set(va_labels))})",
        flush=True,
    )

    # Initialize class prototypes
    feat_dim = tr_feats.shape[1]
    init_w = torch.zeros((nc, feat_dim), dtype=torch.float32)
    counts = Counter(tr_labels)
    for c in range(nc):
        mask = tr_y == c
        if mask.any():
            cent = tr_feats[mask].mean(dim=0)
            init_w[c] = F.normalize(cent, dim=0)
        else:
            init_w[c] = F.normalize(torch.randn(feat_dim), dim=0)

    class_weights = torch.ones(nc, dtype=torch.float32)
    for c in range(nc):
        class_weights[c] = 1.0 / math.sqrt(max(1, counts[c]))
    class_weights = class_weights / class_weights.mean()

    probe = CosineLogitProbe(init_w)
    opt = torch.optim.AdamW(probe.parameters(), lr=2.5e-2, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    probe.train()
    for _ in range(180):
        opt.zero_grad()
        logits = probe(tr_feats)
        loss = criterion(logits, tr_y)
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        tr_logits = probe(tr_feats)
        tr_acc = float((tr_logits.argmax(dim=-1) == tr_y).float().mean().item())
        va_logits = probe(va_feats)
        va_acc = float((va_logits.argmax(dim=-1) == va_y).float().mean().item())

    # Temperature calibration on validation features
    log_temp = nn.Parameter(torch.zeros(1))
    t_opt = torch.optim.Adam([log_temp], lr=0.05)
    for _ in range(100):
        t_opt.zero_grad()
        temp = log_temp.exp().clamp(0.5, 5.0)
        nll = F.cross_entropy(va_logits / temp, va_y)
        nll.backward()
        t_opt.step()
    calibrated_temp = float(log_temp.exp().clamp(0.5, 5.0).item())
    probe.temperature = calibrated_temp

    with torch.no_grad():
        probs_check = probe.calibrated_probs(va_feats[:8])
        prob_sum_err = float((probs_check.sum(dim=-1) - 1.0).abs().max().item())

    stats = {
        "train_crops": int(len(tr_labels)),
        "val_crops": int(len(va_labels)),
        "train_classes_covered": int(len(set(tr_labels))),
        "val_classes_covered": int(len(set(va_labels))),
        "probe_train_acc": round(tr_acc, 4),
        "probe_val_acc": round(va_acc, 4),
        "calibrated_temperature": round(calibrated_temp, 4),
        "softmax_sum_max_err": round(prob_sum_err, 8),
    }
    print(
        f"  Step A Probe ready: train_acc={tr_acc:.3f}, val_acc={va_acc:.3f}, "
        f"T={calibrated_temp:.3f}",
        flush=True,
    )
    if probe_cache is not None:
        probe_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "weight": probe.weight.detach().cpu(),
                "state_dict": probe.state_dict(),
                "temperature": calibrated_temp,
                "stats": stats,
            },
            str(probe_cache),
        )
    return probe, stats


def classify_boxes_with_probe(
    rgb: Image.Image,
    boxes_xyxy: list[tuple[float, float, float, float]],
    bundle: dict[str, Any],
    probe: CosineLogitProbe,
    pad_frac: float = 0.10,
) -> np.ndarray:
    if not boxes_xyxy:
        return np.zeros((0, 233), dtype=np.float32)
    img_size = int(bundle.get("img_size", 224))
    norm_mean = np.asarray(bundle.get("norm_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    norm_std = np.asarray(bundle.get("norm_std", [0.229, 0.224, 0.225]), dtype=np.float32)
    tensors = [
        preprocess_crop_pil(
            extract_padded_crop(rgb, b, pad_frac=pad_frac), img_size, norm_mean, norm_std
        )
        for b in boxes_xyxy
    ]
    feats = extract_convnext_features_batch(bundle["model"], tensors, batch_size=32)
    with torch.no_grad():
        probs = probe.calibrated_probs(feats).cpu().numpy()
    return probs


def is_flower_corner(
    im_hsv: np.ndarray, x1: int, y1: int, x2: int, y2: int, w: int, h: int
) -> bool:
    xc = ((x1 + x2) / 2.0) / max(1, w)
    yc = ((y1 + y2) / 2.0) / max(1, h)
    if (xc < 0.16 or xc > 0.84) and (yc < 0.16 or yc > 0.84):
        roi = im_hsv[y1:y2, x1:x2]
        if roi.size > 0:
            flower_mask = (
                (roi[:, :, 0] >= 8)
                & (roi[:, :, 0] <= 34)
                & (roi[:, :, 1] > 150)
                & (roi[:, :, 2] > 150)
            )
            if float(np.mean(flower_mask)) > 0.28:
                return True
    return False


def is_empty_surface(
    im_gray: np.ndarray,
    im_hsv: np.ndarray,
    leaf_mask: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> bool:
    roi_gray = im_gray[y1:y2, x1:x2]
    roi_hsv = im_hsv[y1:y2, x1:x2]
    roi_leaf = leaf_mask[y1:y2, x1:x2]
    if roi_gray.size == 0:
        return True
    if float(np.mean(roi_leaf)) >= 0.45:
        return True
    mean_v = float(np.mean(roi_gray))
    std_v = float(np.std(roi_gray))
    if mean_v < 14.0 and std_v < 16.0:
        return True
    if std_v < 10.5 and float(np.mean(roi_hsv[:, :, 1] < 24)) > 0.85:
        return True
    return False


def propose_uncovered_boxes(
    im_bgr: np.ndarray,
    existing_boxes: list[tuple[int, float, float, float, float]],
    sam_model: SAM | None,
) -> list[tuple[float, float, float, float]]:
    """Step C: HSV food-pile + HoughCircles + targeted MobileSAM on uncovered regions."""
    h, w = im_bgr.shape[:2]
    img_area = float(w * h)
    hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    leaf_mask = (
        (hsv[:, :, 0] >= 25)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 25)
    )
    leaf_u8 = (leaf_mask.astype(np.uint8) * 255)
    leaf_frac = float(np.mean(leaf_mask))

    raw_props: list[tuple[float, float, float, float, float]] = []

    # 1. HSV non-leaf food-pile segmentation
    if leaf_frac > 0.08:
        kernel_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        leaf_filled = cv2.morphologyEx(leaf_u8, cv2.MORPH_CLOSE, kernel_big)
        on_leaf_food = cv2.bitwise_and(leaf_filled, cv2.bitwise_not(leaf_u8))
        on_leaf_food = cv2.morphologyEx(
            on_leaf_food, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        on_leaf_food = cv2.morphologyEx(
            on_leaf_food, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        contours, _ = cv2.findContours(on_leaf_food, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, bw_px, bh_px = cv2.boundingRect(cnt)
            area_frac = (bw_px * bh_px) / img_area
            aspect = max(bw_px / max(bh_px, 1), bh_px / max(bw_px, 1))
            if 0.0025 <= area_frac <= 0.38 and bw_px >= 20 and bh_px >= 20 and aspect <= 3.2:
                raw_props.append((float(x), float(y), float(x + bw_px), float(y + bh_px), 0.60))

    # 2. Leaf-masked HoughCircles for metal/ceramic katori bowls
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    min_r = max(16, int(min(w, h) * 0.042))
    max_r = int(min(w, h) * 0.16)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min_r * 1.8),
        param1=90,
        param2=42,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None:
        for cx, cy, r in np.round(circles[0, :]).astype(int):
            x1, y1 = max(0, cx - r), max(0, cy - r)
            x2, y2 = min(w, cx + r), min(h, cy + r)
            if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                raw_props.append((float(x1), float(y1), float(x2), float(y2), 0.65))

    # 3. Targeted MobileSAM on uncovered points (skip closeups already >50% covered by a single large box)
    single_closeup = len(existing_boxes) == 1 and (existing_boxes[0][3] * existing_boxes[0][4]) >= 0.50
    if sam_model is not None and not single_closeup:
        covered = np.zeros((h, w), dtype=np.uint8)
        for _, xc, yc, bw, bh in existing_boxes:
            ex1 = max(0, int((xc - bw * 0.48) * w))
            ey1 = max(0, int((yc - bh * 0.48) * h))
            ex2 = min(w, int((xc + bw * 0.48) * w))
            ey2 = min(h, int((yc + bh * 0.48) * h))
            covered[ey1:ey2, ex1:ex2] = 1

        cand_pts: list[list[int]] = []
        # Seed from uncovered raw proposals
        for x1, y1, x2, y2, _ in raw_props:
            px, py = int((x1 + x2) / 2.0), int((y1 + y2) / 2.0)
            if 0 <= px < w and 0 <= py < h and covered[py, px] == 0 and not leaf_mask[py, px]:
                cand_pts.append([px, py])

        # Plus coarse 5x5 uncovered grid
        for gx in (0.15, 0.32, 0.50, 0.68, 0.85):
            for gy in (0.15, 0.32, 0.50, 0.68, 0.85):
                px, py = int(w * gx), int(h * gy)
                if covered[py, px] > 0 or leaf_mask[py, px]:
                    continue
                patch = gray[max(0, py - 10) : min(h, py + 10), max(0, px - 10) : min(w, px + 10)]
                if patch.size == 0 or float(np.mean(patch)) < 16.0 or float(np.std(patch)) < 11.0:
                    continue
                # Avoid points too close to existing seed points
                if any((px - qx) ** 2 + (py - qy) ** 2 < (min(w, h) * 0.08) ** 2 for qx, qy in cand_pts):
                    continue
                cand_pts.append([px, py])

        cand_pts = cand_pts[:10]
        if cand_pts:
            try:
                sam_res = sam_model.predict(
                    source=im_bgr,
                    points=[[p] for p in cand_pts],
                    labels=[[1] for _ in cand_pts],
                    imgsz=512,
                    verbose=False,
                )[0]
                if sam_res.masks is not None and len(sam_res.masks.data) > 0:
                    for m_tensor in sam_res.masks.data:
                        m = cv2.resize(
                            (m_tensor.cpu().numpy() > 0.5).astype(np.uint8),
                            (w, h),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        ys, xs = np.where(m > 0)
                        if len(xs) < 64:
                            continue
                        sx1, sx2 = float(xs.min()), float(xs.max())
                        sy1, sy2 = float(ys.min()), float(ys.max())
                        raw_props.append((sx1, sy1, sx2, sy2, 0.70))
            except Exception:
                pass

    # Filter proposals against invariants, empty-surface, overlaps, containment, and giant boxes
    ex_norm = [(xc, yc, bw, bh) for _, xc, yc, bw, bh in existing_boxes]
    surviving: list[tuple[float, float, float, float, float]] = []

    for x1, y1, x2, y2, score in raw_props:
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
        pw, ph = ix2 - ix1, iy2 - iy1
        if pw < 18 or ph < 18:
            continue
        bw_n, bh_n = pw / float(w), ph / float(h)
        area_n = bw_n * bh_n
        if not (0.002 <= area_n <= 0.85):
            continue
        if max(pw / max(ph, 1), ph / max(pw, 1)) > 3.5:
            continue
        if is_flower_corner(hsv, ix1, iy1, ix2, iy2, w, h):
            continue
        if is_empty_surface(gray, hsv, leaf_mask, ix1, iy1, ix2, iy2):
            continue

        xc_n = ((ix1 + ix2) / 2.0) / float(w)
        yc_n = ((iy1 + iy2) / 2.0) / float(h)
        cand_norm = (xc_n, yc_n, bw_n, bh_n)

        # Reject rotation-padded black borders, plate-rim / low-saturation edge artifacts, and wide background strips
        roi_gray = gray[iy1:iy2, ix1:ix2]
        roi_hsv = hsv[iy1:iy2, ix1:ix2]
        if roi_gray.size == 0 or float(np.mean(roi_gray < 10)) > 0.15:
            continue
        mean_sat = float(np.mean(roi_hsv[:, :, 1]))
        low_sat_frac = float(np.mean(roi_hsv[:, :, 1] < 28))
        near_border = (xc_n < 0.10 or xc_n > 0.90 or yc_n < 0.10 or yc_n > 0.90)
        if near_border and mean_sat < 42.0:
            continue
        if low_sat_frac > 0.78 and mean_sat < 26.0:
            continue

        # Giant multi-dish filter
        if len(ex_norm) >= 2 and (area_n > 0.35 or bw_n > 0.72 or bh_n > 0.72):
            continue
        covered_existing = sum(1 for eb in ex_norm if box_inter_over_a(eb, cand_norm) >= 0.50)
        if covered_existing >= 2:
            continue

        # Overlap & sub-box containment filter
        if any(box_iou(cand_norm, eb) >= 0.30 for eb in ex_norm):
            continue
        if any(box_inter_over_a(cand_norm, eb) >= 0.55 for eb in ex_norm):
            continue

        surviving.append((float(ix1), float(iy1), float(ix2), float(iy2), score))

    if not surviving:
        return []

    boxes_t = torch.tensor([[p[0], p[1], p[2], p[3]] for p in surviving], dtype=torch.float32)
    scores_t = torch.tensor([p[4] for p in surviving], dtype=torch.float32)
    keep = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=0.40)
    kept = [boxes_t[i].tolist() for i in keep.tolist()]

    # Remove nested proposals among survivors
    final_xyxy: list[tuple[float, float, float, float]] = []
    for i, b1 in enumerate(kept):
        a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        nested = False
        for j, b2 in enumerate(kept):
            if i == j:
                continue
            a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
            if a2 <= a1:
                continue
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            if ix2 > ix1 and iy2 > iy1:
                if ((ix2 - ix1) * (iy2 - iy1) / a1) >= 0.55:
                    nested = True
                    break
        if not nested:
            final_xyxy.append((b1[0], b1[1], b1[2], b1[3]))

    return final_xyxy[:10]


def optional_gemini_audit(
    img_path: Path,
    boxes: list[tuple[int, float, float, float, float]],
    id_to_name: dict[int, str],
    name_to_id: dict[str, int],
    api_key: str,
) -> tuple[list[tuple[int, float, float, float, float]], int, int]:
    """Optional Gemini Vision audit when --mode gemini and GEMINI_API_KEY are provided."""
    if not api_key:
        return boxes, 0, 0
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((1024, 1024))
        w, h = rgb.size
        draw = ImageDraw.Draw(rgb)
        desc = []
        for idx, (cid, xc, yc, bw, bh) in enumerate(boxes):
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            draw.rectangle([x1, y1, x2, y2], outline="#00FF66", width=3)
            tag = f"[{idx}] {id_to_name[cid]}"
            draw.rectangle([x1, max(0, y1 - 16), x1 + len(tag) * 7 + 4, max(0, y1 - 16) + 16], fill="#00FF66")
            draw.text((x1 + 2, max(0, y1 - 15)), tag, fill="black")
            desc.append(tag)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=86)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    menu = ", ".join(id_to_name[i] for i in sorted(id_to_name))
    prompt = (
        f"Audit South Indian meal boxes: {', '.join(desc)}.\n"
        f"Allowed classes: {menu}.\n"
        'Return strict JSON: {"relabel": {"0": "Pickle"}, "add": [{"label": "Inji puli", "box_2d": [ymin,xmin,ymax,xmax]}]}.'
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    try:
        r = requests.post(url, json=payload, timeout=45)
        if r.status_code != 200:
            return boxes, 0, 0
        data = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        return boxes, 0, 0

    out = list(boxes)
    rel, add = 0, 0
    for k, v in (data.get("relabel") or {}).items():
        try:
            idx = int(k)
        except Exception:
            continue
        if 0 <= idx < len(out) and v in name_to_id:
            nc = name_to_id[v]
            if nc != out[idx][0]:
                _, xc, yc, bw, bh = out[idx]
                out[idx] = (nc, xc, yc, bw, bh)
                rel += 1
    for item in (data.get("add") or []):
        lbl = item.get("label")
        b = item.get("box_2d")
        if lbl in name_to_id and isinstance(b, list) and len(b) == 4:
            ymin, xmin, ymax, xmax = [max(0.0, min(1.0, float(x) / 1000.0)) for x in b]
            bw, bh = xmax - xmin, ymax - ymin
            if 0.002 <= bw * bh <= 0.85 and bw > 0 and bh > 0:
                cand = ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, bw, bh)
                if not any(box_iou(cand, ob[1:]) >= 0.30 for ob in out):
                    out.append((name_to_id[lbl], *cand))
                    add += 1
    return out, rel, add


def post_filter_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    fallback_boxes: list[tuple[int, float, float, float, float]],
    nc: int = 233,
) -> list[tuple[int, float, float, float, float]]:
    """Enforce bounds, area invariants, >=1 box, and same-class NMS (IoU < 0.80)."""
    cleaned: list[tuple[int, float, float, float, float]] = []
    for cid, xc, yc, bw, bh in boxes:
        if not (0 <= cid < nc):
            continue
        if not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
            continue
        xc_c = max(0.0, min(1.0, xc))
        yc_c = max(0.0, min(1.0, yc))
        bw_c = max(0.0, min(1.0, bw))
        bh_c = max(0.0, min(1.0, bh))
        area = bw_c * bh_c
        if bw_c <= 0.0 or bh_c <= 0.0 or not (0.002 <= area <= 0.85):
            continue
        cleaned.append((int(cid), xc_c, yc_c, bw_c, bh_c))

    # Same-class NMS IoU < 0.80
    kept: list[tuple[int, float, float, float, float]] = []
    for item in cleaned:
        cid, xc, yc, bw, bh = item
        if any(
            k_cid == cid and box_iou((xc, yc, bw, bh), (k_x, k_y, k_w, k_h)) >= 0.80
            for k_cid, k_x, k_y, k_w, k_h in kept
        ):
            continue
        kept.append(item)

    if not kept:
        return list(fallback_boxes)
    return kept


def load_verified_overrides(
    overrides_path: Path, name_to_id: dict[str, int]
) -> dict[str, dict[str, Any]]:
    if not overrides_path.is_file():
        return {}
    raw = json.loads(overrides_path.read_text(encoding="utf-8"))
    entries = raw.get("overrides", {}) if isinstance(raw, dict) else {}
    parsed: dict[str, dict[str, Any]] = {}
    for key, spec in entries.items():
        if not isinstance(spec, dict):
            continue
        norm_spec: dict[str, Any] = {}
        if "replace" in spec and isinstance(spec["replace"], list):
            rep: list[tuple[int, float, float, float, float]] = []
            for row in spec["replace"]:
                if isinstance(row, dict):
                    lbl = row["label"]
                    cid = int(row["cid"]) if "cid" in row else name_to_id[lbl]
                    if "box_2d" in row:
                        ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in row["box_2d"]]
                        rep.append((cid, (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin))
                    else:
                        xc, yc, bw, bh = [float(v) for v in row["xywh"]]
                        rep.append((cid, xc, yc, bw, bh))
            if rep:
                norm_spec["replace"] = rep
        if "relabel" in spec and isinstance(spec["relabel"], dict):
            norm_spec["relabel"] = {
                str(k): (name_to_id[v] if isinstance(v, str) else int(v))
                for k, v in spec["relabel"].items()
                if (isinstance(v, int) or (isinstance(v, str) and v in name_to_id))
            }
        if "add" in spec and isinstance(spec["add"], list):
            adds = []
            for row in spec["add"]:
                lbl = row["label"]
                cid = int(row["cid"]) if "cid" in row else name_to_id[lbl]
                if "box_2d" in row:
                    ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in row["box_2d"]]
                    adds.append((cid, (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin))
                else:
                    xc, yc, bw, bh = [float(v) for v in row["xywh"]]
                    adds.append((cid, xc, yc, bw, bh))
            norm_spec["add"] = adds
        if "remove" in spec and isinstance(spec["remove"], list):
            norm_spec["remove"] = [int(i) for i in spec["remove"]]
        parsed[str(key)] = norm_spec
    return parsed


def transform_rot_box(
    xc: float, yc: float, bw: float, bh: float, tag: str
) -> tuple[float, float, float, float]:
    if tag == "_r90_bright":
        nx, ny, nw, nh = 1.0 - yc, xc, bh, bw
    elif tag == "_r270_dim":
        nx, ny, nw, nh = yc, 1.0 - xc, bh, bw
    elif tag == "_flip_bright":
        nx, ny, nw, nh = 1.0 - xc, yc, bw, bh
    else:  # "_dim"
        nx, ny, nw, nh = xc, yc, bw, bh
    nx = min(max(nx, 0.0), 1.0)
    ny = min(max(ny, 0.0), 1.0)
    nw = min(max(nw, 1e-4), 1.0)
    nh = min(max(nh, 1e-4), 1.0)
    return nx, ny, nw, nh


def sync_v4_rot_labels(
    v6_dir: Path,
    updated_train_boxes: dict[str, list[tuple[int, float, float, float, float]]],
    dry_run: bool = False,
) -> int:
    lbl_train_dir = v6_dir / "labels" / "train"
    synced = 0
    for lp in sorted(lbl_train_dir.glob("v4_rot_*.txt")):
        stem_rest = lp.stem[len("v4_rot_") :]
        matched_base = None
        matched_tag = None
        for tag in ROT_TAGS:
            if stem_rest.endswith(tag):
                matched_base = stem_rest[: -len(tag)]
                matched_tag = tag
                break
        if matched_base is None or matched_tag is None:
            raise ValueError(f"Unrecognized v4_rot filename: {lp.name}")
        base_boxes = updated_train_boxes.get(matched_base)
        if base_boxes is None:
            base_boxes = parse_yolo_file(lbl_train_dir / f"{matched_base}.txt")
        rot_boxes = [
            (cid, *transform_rot_box(xc, yc, bw, bh, matched_tag))
            for cid, xc, yc, bw, bh in base_boxes
        ]
        rot_boxes = post_filter_boxes(rot_boxes, rot_boxes, nc=233)
        if not dry_run:
            lp.write_text(format_yolo_lines(rot_boxes), encoding="utf-8")
        synced += 1
    return synced


def render_sample_overlay(
    img_path: Path,
    boxes: list[tuple[int, float, float, float, float]],
    id_to_name: dict[int, str],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((1024, 1024))
        w, h = rgb.size
        draw = ImageDraw.Draw(rgb)
        try:
            font = ImageFont.truetype("arialbd.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
        colors = ["#00FF66", "#FF3366", "#33CCFF", "#FFCC00", "#CC66FF", "#FF6600"]
        for idx, (cid, xc, yc, bw, bh) in enumerate(boxes):
            x1 = int((xc - bw / 2.0) * w)
            y1 = int((yc - bh / 2.0) * h)
            x2 = int((xc + bw / 2.0) * w)
            y2 = int((yc + bh / 2.0) * h)
            col = colors[idx % len(colors)]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            tag = f"[{idx}] {id_to_name[cid]}"
            ty = max(0, y1 - 18)
            draw.rectangle([x1, ty, x1 + len(tag) * 8 + 6, ty + 18], fill=col)
            draw.text((x1 + 3, ty + 1), tag, fill="black", font=font)
        rgb.save(out_path, format="JPEG", quality=90)


def choose_render_targets(
    v6_dir: Path, overrides: dict[str, dict[str, Any]]
) -> set[str]:
    targets = {
        "test/v3_bananaleaf_0219",
        "val/v3_bananaleaf_0230",
        "val/v3_bananaleaf_0250",
        "test/v3_bananaleaf_0237",
        "test/v3_bananaleaf_0242",
        "train/v3_bananaleaf_0220",
        "test/v3_platter_0001",
        "val/v3_platter_0003",
        "val/v3_platter_0013",
        "test/v3_platter_0044",
        "train/v3_platter_0002",
        "val/v3_platter_0024",
        "val/v3_bananaleaf_0345",
        "val/v3_bananaleaf_0312",
        "test/v3_bananaleaf_0387",
        "val/v3_huggig_0299",
        "test/v3_huggig_0335",
    }
    targets.update(overrides.keys())
    return targets


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R2 Multi-Dish Re-Annotation for Version 6.")
    parser.add_argument("--mode", choices=["offline", "gemini"], default="offline")
    parser.add_argument("--v5-dir", type=Path, default=V5_DIR)
    parser.add_argument("--v6-dir", type=Path, default=V6_DIR)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES_PATH)
    parser.add_argument("--stage2-ckpt", type=Path, default=V4_STAGE2_CKPT)
    parser.add_argument("--sam-weights", type=Path, default=MOBILE_SAM_PATH)
    parser.add_argument("--render-samples", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--relabel-conf", type=float, default=0.70)
    parser.add_argument("--relabel-margin", type=float, default=0.15)
    parser.add_argument("--add-conf", type=float, default=0.72)
    parser.add_argument("--max-train-per-class", type=int, default=12)
    parser.add_argument("--probe-cache", type=Path, default=None)
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    args = parse_args(argv)
    validate_safe_paths(args.v5_dir, args.v6_dir)
    id_to_name, name_to_id = load_v6_names(args.v6_dir)
    non_plate_ids = {name_to_id[n] for n in NON_PLATE_AUTO_ADD_NAMES if n in name_to_id}
    step_c_excluded_ids = {name_to_id[n] for n in STEP_C_EXCLUDED_NAMES if n in name_to_id}
    western_anchor_ids = {name_to_id[n] for n in WESTERN_ANCHOR_NAMES if n in name_to_id}
    sadya_ids = {name_to_id[n] for n in SOUTH_INDIAN_SADYA_NAMES if n in name_to_id}
    inji_puli_id = name_to_id.get("Inji puli", -1)
    transitions = build_domain_transitions(name_to_id)
    overrides = load_verified_overrides(args.overrides, name_to_id)
    print(f"Loaded {len(overrides)} verified visual override entries from {args.overrides}", flush=True)

    bundle = load_crop_classifier_bundle(str(args.stage2_ckpt), device="cpu")
    if bundle is None:
        raise RuntimeError(f"Failed to load Stage-2 V4 checkpoint: {args.stage2_ckpt}")

    probe, probe_stats = train_step_a_probe(
        args.v6_dir,
        bundle,
        nc=233,
        max_train_per_class=args.max_train_per_class,
        seed=args.seed,
        probe_cache=args.probe_cache,
    )

    sam_model = None if args.no_sam else (SAM(str(args.sam_weights)) if args.sam_weights.is_file() else None)
    print(f"MobileSAM loaded: {sam_model is not None} ({args.sam_weights})", flush=True)

    api_key = os.environ.get("GEMINI_API_KEY", "") if args.mode == "gemini" else ""
    if args.mode == "gemini" and not api_key:
        print("Warning: --mode gemini requested but GEMINI_API_KEY is unset; running offline pipeline.", flush=True)

    render_targets = choose_render_targets(args.v6_dir, overrides) if args.render_samples else set()

    # Collect all 684 base multi-dish targets
    targets: list[tuple[str, Path, Path, Path]] = []
    for split in ("train", "val", "test"):
        img_dir = args.v6_dir / "images" / split
        v5_lbl_dir = args.v5_dir / "labels" / split
        v6_lbl_dir = args.v6_dir / "labels" / split
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            if not img_p.stem.startswith(MULTIDISH_PREFIXES):
                continue
            v5_lp = v5_lbl_dir / f"{img_p.stem}.txt"
            v6_lp = v6_lbl_dir / f"{img_p.stem}.txt"
            if not v5_lp.is_file():
                continue
            targets.append((split, img_p, v5_lp, v6_lp))

    print(f"Processing {len(targets)} base multi-dish images...", flush=True)
    t_start = time.time()

    before_boxes_total = 0
    after_boxes_total = 0
    relabeled_count = 0
    added_count = 0
    override_replaced_count = 0
    override_patched_count = 0
    relabeled_transitions: Counter[str] = Counter()
    added_by_class: Counter[str] = Counter()
    relabeled_by_new_class: Counter[str] = Counter()
    per_prefix_stats: dict[str, dict[str, int]] = {
        "v3_bananaleaf_": {"images": 0, "before_boxes": 0, "after_boxes": 0, "relabeled": 0, "added": 0},
        "v3_platter_": {"images": 0, "before_boxes": 0, "after_boxes": 0, "relabeled": 0, "added": 0},
        "v3_huggig_": {"images": 0, "before_boxes": 0, "after_boxes": 0, "relabeled": 0, "added": 0},
    }
    updated_train_boxes: dict[str, list[tuple[int, float, float, float, float]]] = {}
    rendered_paths: list[str] = []

    for idx, (split, img_p, v5_lp, v6_lp) in enumerate(targets, 1):
        stem = img_p.stem
        key = f"{split}/{stem}"
        pref = next(p for p in MULTIDISH_PREFIXES if stem.startswith(p))
        base_boxes = parse_yolo_file(v5_lp)
        before_boxes_total += len(base_boxes)
        per_prefix_stats[pref]["images"] += 1
        per_prefix_stats[pref]["before_boxes"] += len(base_boxes)

        ov = overrides.get(key)
        if ov and "replace" in ov:
            final_boxes = post_filter_boxes(ov["replace"], base_boxes, nc=233)
            override_replaced_count += 1
            # Count transitions / additions relative to V5 base
            for nb in final_boxes:
                matched = False
                for ob in base_boxes:
                    if box_iou(nb[1:], ob[1:]) >= 0.45:
                        matched = True
                        if nb[0] != ob[0]:
                            relabeled_count += 1
                            per_prefix_stats[pref]["relabeled"] += 1
                            relabeled_transitions[f"{id_to_name[ob[0]]} -> {id_to_name[nb[0]]}"] += 1
                            if nb[0] >= 203:
                                relabeled_by_new_class[id_to_name[nb[0]]] += 1
                        break
                if not matched:
                    added_count += 1
                    per_prefix_stats[pref]["added"] += 1
                    added_by_class[id_to_name[nb[0]]] += 1
        else:
            im_bgr = cv2.imread(str(img_p))
            if im_bgr is None:
                final_boxes = list(base_boxes)
            else:
                h, w = im_bgr.shape[:2]
                rgb = Image.fromarray(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))

                # Pre-apply verified relabel/remove patches on V5 base indices (and lock them)
                working_base = list(base_boxes)
                locked_indices: set[int] = set()
                if ov:
                    override_patched_count += 1
                    if "relabel" in ov:
                        for k_str, new_cid in ov["relabel"].items():
                            b_idx = int(k_str)
                            if 0 <= b_idx < len(working_base):
                                old_c, xc, yc, bw, bh = working_base[b_idx]
                                locked_indices.add(b_idx)
                                if new_cid != old_c:
                                    working_base[b_idx] = (new_cid, xc, yc, bw, bh)
                                    relabeled_count += 1
                                    per_prefix_stats[pref]["relabeled"] += 1
                                    relabeled_transitions[f"{id_to_name[old_c]} -> {id_to_name[new_cid]}"] += 1
                                    if new_cid >= 203:
                                        relabeled_by_new_class[id_to_name[new_cid]] += 1
                    if "remove" in ov:
                        rm_set = set(ov["remove"])
                        kept_after_rm = []
                        new_locked = set()
                        for bi, b in enumerate(working_base):
                            if bi not in rm_set:
                                if bi in locked_indices:
                                    new_locked.add(len(kept_after_rm))
                                kept_after_rm.append(b)
                        working_base = kept_after_rm
                        locked_indices = new_locked

                # Step B: Existing box audit (skip boxes locked by verified overrides)
                base_cids = {c for c, *_ in working_base}
                has_western_context = bool(base_cids & western_anchor_ids)
                is_sadya_plate = stem.startswith(("v3_bananaleaf_", "v3_platter_"))

                base_xyxy = [
                    ((xc - bw / 2.0) * w, (yc - bh / 2.0) * h, (xc + bw / 2.0) * w, (yc + bh / 2.0) * h)
                    for _, xc, yc, bw, bh in working_base
                ]
                probs_b = classify_boxes_with_probe(rgb, base_xyxy, bundle, probe, pad_frac=0.10)

                audited_boxes: list[tuple[int, float, float, float, float]] = []
                for b_idx, ((old_cid, xc, yc, bw, bh), p_vec) in enumerate(zip(working_base, probs_b)):
                    if b_idx in locked_indices:
                        audited_boxes.append((old_cid, xc, yc, bw, bh))
                        continue
                    best_cid = int(np.argmax(p_vec))
                    best_conf = float(p_vec[best_cid])
                    old_prob = float(p_vec[old_cid]) if 0 <= old_cid < 233 else 0.0
                    allowed = transitions.get(old_cid, set())
                    if has_western_context and best_cid in sadya_ids:
                        audited_boxes.append((old_cid, xc, yc, bw, bh))
                        continue
                    if best_cid == inji_puli_id and not is_sadya_plate:
                        audited_boxes.append((old_cid, xc, yc, bw, bh))
                        continue
                    if (
                        best_cid != old_cid
                        and best_cid in allowed
                        and best_conf >= args.relabel_conf
                        and (best_conf - old_prob) >= args.relabel_margin
                    ):
                        audited_boxes.append((best_cid, xc, yc, bw, bh))
                        relabeled_count += 1
                        per_prefix_stats[pref]["relabeled"] += 1
                        relabeled_transitions[f"{id_to_name[old_cid]} -> {id_to_name[best_cid]}"] += 1
                        if best_cid >= 203:
                            relabeled_by_new_class[id_to_name[best_cid]] += 1
                    else:
                        audited_boxes.append((old_cid, xc, yc, bw, bh))

                # Step C: Unlabeled dish proposals
                prop_xyxy = propose_uncovered_boxes(im_bgr, audited_boxes, sam_model)
                if prop_xyxy:
                    probs_c = classify_boxes_with_probe(rgb, prop_xyxy, bundle, probe, pad_frac=0.10)
                    for (x1, y1, x2, y2), p_vec in zip(prop_xyxy, probs_c):
                        best_cid = int(np.argmax(p_vec))
                        best_conf = float(p_vec[best_cid])
                        if best_cid in step_c_excluded_ids:
                            continue
                        if has_western_context and best_cid in sadya_ids:
                            continue
                        if best_conf >= args.add_conf:
                            xc_n = ((x1 + x2) / 2.0) / float(w)
                            yc_n = ((y1 + y2) / 2.0) / float(h)
                            bw_n = (x2 - x1) / float(w)
                            bh_n = (y2 - y1) / float(h)
                            cand = (xc_n, yc_n, bw_n, bh_n)
                            if not any(box_iou(cand, ab[1:]) >= 0.30 for ab in audited_boxes):
                                audited_boxes.append((best_cid, xc_n, yc_n, bw_n, bh_n))
                                added_count += 1
                                per_prefix_stats[pref]["added"] += 1
                                added_by_class[id_to_name[best_cid]] += 1

                # Optional Gemini audit
                if api_key:
                    audited_boxes, g_rel, g_add = optional_gemini_audit(
                        img_p, audited_boxes, id_to_name, name_to_id, api_key
                    )
                    relabeled_count += g_rel
                    added_count += g_add

                # Apply verified add patches cleanly (prefer verified add over overlapping Step C proposals)
                if ov and "add" in ov:
                    n_base_kept = len(working_base)
                    for nb in ov["add"]:
                        replaced_step_c = False
                        for ai in range(n_base_kept, len(audited_boxes)):
                            if box_iou(nb[1:], audited_boxes[ai][1:]) >= 0.35:
                                old_c_name = id_to_name[audited_boxes[ai][0]]
                                new_c_name = id_to_name[nb[0]]
                                if old_c_name != new_c_name:
                                    added_by_class[old_c_name] = max(0, added_by_class[old_c_name] - 1)
                                    added_by_class[new_c_name] += 1
                                audited_boxes[ai] = nb
                                replaced_step_c = True
                                break
                        if replaced_step_c:
                            continue
                        if any(box_iou(nb[1:], ab[1:]) >= 0.45 and nb[0] == ab[0] for ab in audited_boxes):
                            continue
                        audited_boxes.append(nb)
                        added_count += 1
                        per_prefix_stats[pref]["added"] += 1
                        added_by_class[id_to_name[nb[0]]] += 1

                final_boxes = post_filter_boxes(audited_boxes, base_boxes, nc=233)

        after_boxes_total += len(final_boxes)
        per_prefix_stats[pref]["after_boxes"] += len(final_boxes)
        if split == "train":
            updated_train_boxes[stem] = final_boxes

        if not args.dry_run:
            v6_lp.write_text(format_yolo_lines(final_boxes), encoding="utf-8")

        if args.render_samples is not None and (key in render_targets or idx <= 0):
            out_img = args.render_samples / f"{split}__{stem}.jpg"
            render_sample_overlay(img_p, final_boxes, id_to_name, out_img)
            rendered_paths.append(str(out_img))

        if idx % 25 == 0 or idx == len(targets):
            elapsed = time.time() - t_start
            print(
                f"  [{idx}/{len(targets)}] elapsed={elapsed:.1f}s | relabeled={relabeled_count} | added={added_count}",
                flush=True,
            )

    # Sync v4_rot_* train augmentations
    rot_synced = sync_v4_rot_labels(args.v6_dir, updated_train_boxes, dry_run=args.dry_run)
    print(f"Synced v4_rot_* train labels: {rot_synced}", flush=True)

    # Verify dataset invariants across all V6 splits (when not dry-run)
    pairing_ok = True
    empty_or_corrupt = 0
    new_class_boxes_on_multidish: Counter[str] = Counter()
    for split in ("train", "val", "test"):
        img_stems = {
            p.stem
            for p in (args.v6_dir / "images" / split).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }
        lbl_stems = {p.stem for p in (args.v6_dir / "labels" / split).glob("*.txt")}
        if img_stems != lbl_stems:
            pairing_ok = False
        for lp in (args.v6_dir / "labels" / split).glob("*.txt"):
            rows = parse_yolo_file(lp)
            if not rows:
                empty_or_corrupt += 1
            is_multi = lp.stem.startswith(MULTIDISH_PREFIXES)
            for cid, xc, yc, bw, bh in rows:
                if not (
                    0 <= cid < 233
                    and 0.0 <= xc <= 1.0
                    and 0.0 <= yc <= 1.0
                    and bw > 0.0
                    and bh > 0.0
                    and 0.002 <= bw * bh <= 0.85
                ):
                    empty_or_corrupt += 1
                if is_multi and cid >= 203:
                    new_class_boxes_on_multidish[id_to_name[cid]] += 1

    report = {
        "version": "6.0",
        "mode": args.mode if not api_key else "gemini",
        "dry_run": bool(args.dry_run),
        "base_multidish_targets": len(targets),
        "v4_rot_synced": rot_synced,
        "before_boxes_total": before_boxes_total,
        "after_boxes_total": after_boxes_total,
        "relabeled_boxes_total": relabeled_count,
        "added_boxes_total": added_count,
        "override_replaced_images": override_replaced_count,
        "override_patched_images": override_patched_count,
        "probe_metrics": probe_stats,
        "per_prefix_stats": per_prefix_stats,
        "new_classes_on_base_multidish_counts": dict(new_class_boxes_on_multidish.most_common()),
        "top_relabeled_transitions": dict(relabeled_transitions.most_common(40)),
        "relabeled_to_new_classes": dict(relabeled_by_new_class.most_common()),
        "added_boxes_by_class": dict(added_by_class.most_common()),
        "rendered_samples": rendered_paths,
        "invariants": {
            "pairing_1_to_1": pairing_ok,
            "empty_or_corrupt_count": empty_or_corrupt,
        },
    }

    if not args.dry_run:
        report_path = args.v6_dir / "v6_reannotation_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report: {report_path}", flush=True)

    print(
        f"Done! Base={len(targets)}, before={before_boxes_total}, after={after_boxes_total}, "
        f"relabeled={relabeled_count}, added={added_count}, v4_rot_synced={rot_synced}, "
        f"pairing_ok={pairing_ok}, corrupt={empty_or_corrupt}",
        flush=True,
    )
    return 0 if (pairing_ok and empty_or_corrupt == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
