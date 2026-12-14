"""Pure-Python Stage-2 Dish Crop Classifier and Stage-1/Stage-2 fusion helpers.

This module intentionally avoids any Streamlit imports or side effects so that
``app.py``, CLI evaluation scripts, and automated tests can import and run
Stage-2 inference deterministically.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]

CROP_CLASSIFIER_CANDIDATES: list[str] = [
    "Food_Detection/Models/Food Detection/Version7/food_crop_classifier_v7_best.pt",
    "food_crop_classifier_v7_best.pt",
    "Food_Detection/Models/Food Detection/Version6/food_crop_classifier_v6_best.pt",
    "food_crop_classifier_v6_best.pt",
    "Food_Detection/Models/Food Detection/Version4/food_crop_classifier_v4_best.pt",
    "food_crop_classifier_v4_best.pt",
]

CONFUSED_DISH_CLASSES: set[str] = {
    "Vegetable curry",
    "Poriyal",
    "Sambar",
    "Dal",
    "Rasam",
    "Kootu",
    "Avial",
    "Kurma",
    "Paneer butter masala",
    "Payasam",
    "Onion",
    "Mixed vegetable salad",
    "Sambar rice",
    "Rice",
    "Appalam",
    "Poori",
    "Chapati",
    "Tomato chutney",
    "Chutney",
    "Coconut chutney",
    "Mint chutney",
    "Beetroot poriyal",
    "Carrot poriyal",
    # Version 6 South Indian & Banana-Leaf classes (203..232)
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
    "Uttapam",
    "Paniyaram",
    "Rava dosa",
    "Pesarattu",
    "Tamarind rice",
    "Coconut rice",
    "Bisibelebath",
    "Kothu parotta",
    "Curd vada",
    "Set dosa",
    "Mirchi bajji",
    "Punugulu",
    "Pappu",
    "Rava kesari",
    "Mysore pak",
    "Unniyappam",
    "Kozhukattai",
}


def build_classifier_model(
    backend: str,
    arch: str,
    num_classes: int,
    pretrained: bool = False,
) -> nn.Module:
    """Build a torchvision or timm classification backbone with ``num_classes`` logits."""
    backend_norm = str(backend).strip().lower()
    arch_name = str(arch).strip()

    if backend_norm == "timm":
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "The 'timm' package is required for backend='timm' "
                f"(arch={arch_name!r}), but it is not installed."
            ) from exc
        return timm.create_model(arch_name, pretrained=pretrained, num_classes=int(num_classes))

    if backend_norm != "torchvision":
        raise ValueError(f"Unsupported Stage-2 classifier backend: {backend!r}")

    tv_models = torchvision.models
    builders: dict[str, tuple[Any, Any, str]] = {
        "mobilenet_v3_large": (
            tv_models.mobilenet_v3_large,
            tv_models.MobileNet_V3_Large_Weights.DEFAULT,
            "classifier",
        ),
        "mobilenet_v3_small": (
            tv_models.mobilenet_v3_small,
            tv_models.MobileNet_V3_Small_Weights.DEFAULT,
            "classifier",
        ),
        "efficientnet_b0": (
            tv_models.efficientnet_b0,
            tv_models.EfficientNet_B0_Weights.DEFAULT,
            "classifier",
        ),
        "efficientnet_b2": (
            tv_models.efficientnet_b2,
            tv_models.EfficientNet_B2_Weights.DEFAULT,
            "classifier",
        ),
        "convnext_tiny": (
            tv_models.convnext_tiny,
            tv_models.ConvNeXt_Tiny_Weights.DEFAULT,
            "classifier",
        ),
        "convnext_small": (
            tv_models.convnext_small,
            tv_models.ConvNeXt_Small_Weights.DEFAULT,
            "classifier",
        ),
        "resnet50": (
            tv_models.resnet50,
            tv_models.ResNet50_Weights.DEFAULT,
            "fc",
        ),
    }

    if arch_name not in builders:
        raise ValueError(
            f"Unsupported torchvision architecture {arch_name!r}. "
            f"Supported: {sorted(builders.keys())}"
        )

    builder_fn, default_weights, head_attr = builders[arch_name]
    weights = default_weights if pretrained else None
    model = builder_fn(weights=weights)

    if head_attr == "fc":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, int(num_classes))
    else:
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, int(num_classes))

    return model


def _resolve_candidate_paths(model_path: str | None = None) -> list[Path]:
    """Resolve candidate paths against CWD and repo root, deduplicated in order."""
    raw_candidates = [model_path] if model_path is not None else CROP_CLASSIFIER_CANDIDATES
    resolved_list: list[Path] = []
    seen: set[Path] = set()

    for raw in raw_candidates:
        if raw is None:
            continue
        p = Path(raw)
        probes = [p] if p.is_absolute() else [Path.cwd() / p, _REPO_ROOT / p]
        for probe in probes:
            try:
                norm = probe.resolve()
            except OSError:
                norm = probe
            if norm not in seen:
                seen.add(norm)
                resolved_list.append(probe)

    return resolved_list


def load_crop_classifier_with_status(
    model_path: str | None = None,
    device: str = "cpu",
) -> tuple[dict | None, str, str]:
    """Load Stage-2 crop classifier checkpoint with explicit status reporting.

    Returns ``(bundle, status, message)`` where ``status`` is one of:
    ``"loaded"``, ``"absent"``, or ``"error"``.
    """
    candidates = _resolve_candidate_paths(model_path)
    existing_path = next((p for p in candidates if p.is_file()), None)

    if existing_path is None:
        return None, "absent", "Stage-2 weights file not found."

    try:
        try:
            ckpt = torch.load(str(existing_path), map_location=device, weights_only=False, mmap=(device == "cpu"))
        except TypeError:
            ckpt = torch.load(str(existing_path), map_location=device, weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError("Checkpoint root object must be a dictionary.")

        required_keys = ("state_dict", "arch", "class_names")
        missing = [k for k in required_keys if k not in ckpt]
        if missing:
            raise ValueError(f"Checkpoint missing required keys: {missing}")

        backend = str(ckpt.get("backend", "torchvision"))
        arch = str(ckpt["arch"])
        class_names = [str(c) for c in ckpt["class_names"]]
        if not class_names:
            raise ValueError("Checkpoint 'class_names' must not be empty.")

        num_classes = int(ckpt.get("num_classes", len(class_names)))
        if num_classes != len(class_names):
            raise ValueError(
                f"Checkpoint num_classes={num_classes} does not match len(class_names)={len(class_names)}."
            )

        raw_map = ckpt.get("idx_to_yolo_cls")
        if isinstance(raw_map, dict):
            idx_to_yolo_cls = {int(k): int(v) for k, v in raw_map.items()}
        else:
            idx_to_yolo_cls = {i: i for i in range(num_classes)}

        name_to_idx = {name: idx for idx, name in enumerate(class_names)}
        img_size = int(ckpt.get("img_size", 224))
        norm_mean = [float(x) for x in ckpt.get("norm_mean", [0.485, 0.456, 0.406])]
        norm_std = [float(x) for x in ckpt.get("norm_std", [0.229, 0.224, 0.225])]
        temperature = float(ckpt.get("temperature", 1.0))
        val_acc_raw = ckpt.get("val_acc")
        val_acc = float(val_acc_raw) if val_acc_raw is not None else None

        if device == "cpu":
            try:
                with torch.device("meta"):
                    model = build_classifier_model(
                        backend=backend,
                        arch=arch,
                        num_classes=num_classes,
                        pretrained=False,
                    )
                model.load_state_dict(ckpt["state_dict"], strict=True, assign=True)
            except Exception:
                model = build_classifier_model(
                    backend=backend,
                    arch=arch,
                    num_classes=num_classes,
                    pretrained=False,
                )
                model.load_state_dict(ckpt["state_dict"], strict=True)
        else:
            model = build_classifier_model(
                backend=backend,
                arch=arch,
                num_classes=num_classes,
                pretrained=False,
            )
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.to(device)
        model.eval()

        bundle = {
            "model": model,
            "backend": backend,
            "arch": arch,
            "class_names": class_names,
            "name_to_idx": name_to_idx,
            "idx_to_yolo_cls": idx_to_yolo_cls,
            "img_size": img_size,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "temperature": temperature,
            "val_acc": val_acc,
            "model_path": str(existing_path.resolve()),
            "device": str(device),
        }
        return bundle, "loaded", f"Loaded {existing_path.name}"
    except Exception as exc:
        logger.warning("Stage-2 crop classifier found at %s but failed to load: %s", existing_path, exc)
        return None, "error", f"Found at {existing_path} but failed to load: {exc}"


def load_crop_classifier_bundle(
    model_path: str | None = None,
    device: str = "cpu",
) -> dict | None:
    """Load Stage-2 crop classifier bundle, returning ``None`` if absent or invalid."""
    bundle, _, _ = load_crop_classifier_with_status(model_path=model_path, device=device)
    return bundle


def extract_padded_crop(
    pil_img: Image.Image,
    box_xyxy: tuple[float, float, float, float],
    pad_frac: float = 0.10,
) -> Image.Image:
    """Extract an RGB crop around ``box_xyxy`` with ``pad_frac`` context margin."""
    w, h = pil_img.size
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_w = pad_frac * bw
    pad_h = pad_frac * bh

    cx1 = max(0, int(round(x1 - pad_w)))
    cy1 = max(0, int(round(y1 - pad_h)))
    cx2 = min(w, int(round(x2 + pad_w)))
    cy2 = min(h, int(round(y2 + pad_h)))

    if cx2 <= cx1:
        if cx1 >= w:
            cx1 = max(0, w - 1)
            cx2 = w
        else:
            cx2 = min(w, cx1 + 1)
    if cy2 <= cy1:
        if cy1 >= h:
            cy1 = max(0, h - 1)
            cy2 = h
        else:
            cy2 = min(h, cy1 + 1)

    return pil_img.crop((cx1, cy1, cx2, cy2)).convert("RGB")


def classify_crop_stage2(
    bundle: dict,
    pil_img: Image.Image,
    box_xyxy: tuple[float, float, float, float],
    pad_frac: float = 0.10,
) -> dict:
    """Run Stage-2 classification on a padded crop and return calibrated probabilities."""
    crop = extract_padded_crop(pil_img, box_xyxy, pad_frac=pad_frac)
    img_size = int(bundle.get("img_size", 224))
    crop_resized = crop.resize((img_size, img_size), Image.Resampling.BILINEAR)

    arr = np.asarray(crop_resized, dtype=np.float32) / 255.0
    mean = np.asarray(bundle.get("norm_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(bundle.get("norm_std", [0.229, 0.224, 0.225]), dtype=np.float32)
    arr = (arr - mean) / std

    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
    device = bundle.get("device", "cpu")
    model = bundle["model"]
    temperature = max(0.1, float(bundle.get("temperature", 1.0)))

    with torch.no_grad():
        logits = model(tensor.to(device))
        probs_t = torch.softmax(logits / temperature, dim=-1)[0]
        probs = probs_t.detach().cpu().numpy()

    s2_idx = int(np.argmax(probs))
    s2_conf = float(probs[s2_idx])
    idx_to_yolo_cls = bundle.get("idx_to_yolo_cls", {})
    s2_yolo_cid = int(idx_to_yolo_cls.get(s2_idx, idx_to_yolo_cls.get(str(s2_idx), s2_idx)))
    s2_name = str(bundle["class_names"][s2_idx])

    return {
        "s2_idx": s2_idx,
        "s2_yolo_cid": s2_yolo_cid,
        "s2_name": s2_name,
        "s2_conf": s2_conf,
        "probs": probs,
    }


def fuse_stage1_stage2(
    yolo_cid: int,
    yolo_name: str,
    yolo_conf: float,
    s2_result: dict,
    bundle: dict | None = None,
    yolo_names: dict[int, str] | None = None,
    name_to_idx: dict[str, int] | None = None,
) -> tuple[int, str, float, bool]:
    """Fuse Stage-1 YOLO box prediction with Stage-2 crop classifier output."""
    yolo_cid_int = int(yolo_cid)
    yolo_name_str = str(yolo_name)
    yolo_conf_f = float(yolo_conf)

    if bundle is not None and yolo_names is not None and len(yolo_names) != len(bundle["class_names"]):
        return yolo_cid_int, yolo_name_str, yolo_conf_f, False

    lookup = name_to_idx if name_to_idx is not None else (bundle.get("name_to_idx") if bundle is not None else None)
    probs = s2_result["probs"]
    if lookup is not None and yolo_name_str in lookup:
        idx = int(lookup[yolo_name_str])
        s2_prob_of_yolo = float(probs[idx]) if 0 <= idx < len(probs) else 0.0
    else:
        s2_prob_of_yolo = 0.0

    s2_yolo_cid = int(s2_result["s2_yolo_cid"])
    s2_name = str(s2_result["s2_name"])
    s2_conf = float(s2_result["s2_conf"])

    should_override = (
        s2_conf >= 0.55
        or (yolo_conf_f < 0.78 and s2_conf >= 0.35)
        or (yolo_name_str in CONFUSED_DISH_CLASSES and s2_conf >= 0.35 and s2_conf > s2_prob_of_yolo + 0.10)
    )

    if s2_yolo_cid == yolo_cid_int:
        final_cid = yolo_cid_int
        final_name = yolo_name_str
        fused_conf = min(1.0, 0.40 * yolo_conf_f + 0.60 * max(yolo_conf_f, s2_conf))
    elif should_override:
        final_cid = s2_yolo_cid
        final_name = s2_name
        fused_conf = min(1.0, 0.25 * yolo_conf_f + 0.75 * s2_conf)
    else:
        final_cid = yolo_cid_int
        final_name = yolo_name_str
        fused_conf = yolo_conf_f

    used_stage2 = final_cid != yolo_cid_int
    return final_cid, final_name, fused_conf, used_stage2
