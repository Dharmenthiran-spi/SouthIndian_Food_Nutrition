"""Diagnostic evaluation for Version 6 Food Detection (single-stage YOLO vs Stage-2 fusion)."""

from __future__ import annotations

import argparse
import glob
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image
from ultralytics import YOLO

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Food_Detection.stage2_crop_classifier import (  # noqa: E402
    classify_crop_stage2,
    fuse_stage1_stage2,
    load_crop_classifier_with_status,
)

YOLO_WEIGHTS_CANDIDATES: list[str] = [
    "Food_Detection/Models/Food Detection/Version6/food_detection_v6_best.pt",
    "Food_Detection/Models/Food Detection/Version6/best.pt",
    "Food_Detection/Models/Food Detection/Version4/food_detection_v4_best.pt",
    "Food_Detection/Models/Food Detection/Version4/best.pt",
]

V6_STAGE2_CANDIDATES: list[str] = [
    "Food_Detection/Models/Food Detection/Version6/food_crop_classifier_v6_best.pt",
    "food_crop_classifier_v6_best.pt",
]


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    repo_candidate = _REPO_ROOT / p
    return repo_candidate if repo_candidate.exists() else p


def _resolve_yolo_weights(explicit_path: str | None) -> tuple[Path, bool]:
    if explicit_path is not None:
        resolved = _resolve_path(explicit_path)
        is_fallback = "Version4" in str(resolved)
        return resolved, is_fallback

    for cand in YOLO_WEIGHTS_CANDIDATES:
        resolved = _resolve_path(cand)
        if resolved.is_file():
            is_fallback = "Version4" in cand
            return resolved, is_fallback

    raise FileNotFoundError(
        "No YOLO weights found across V6/V4 candidates: "
        + ", ".join(YOLO_WEIGHTS_CANDIDATES)
    )


def _resolve_v6_stage2_candidate() -> str | None:
    for cand in V6_STAGE2_CANDIDATES:
        resolved = _resolve_path(cand)
        if resolved.is_file():
            return str(resolved)
    return None


def _iou(b1: list[float], b2: list[float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def _collect_val_images(dataset_dir: Path, max_images: int | None = None) -> list[Path]:
    val_img_dir = dataset_dir / "images" / "val"
    sampled = (
        sorted(glob.glob(str(val_img_dir / "v3_bananaleaf_*.jpg")))[:35]
        + sorted(glob.glob(str(val_img_dir / "v3_platter_*.jpg")))[:35]
        + sorted(glob.glob(str(val_img_dir / "v3_huggig_*.jpg")))[:20]
        + sorted(glob.glob(str(val_img_dir / "v6_*.jpg")))[:30]
        + sorted(glob.glob(str(val_img_dir / "v2_*.jpg")))[:30]
    )
    if not sampled:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            sampled.extend(sorted(glob.glob(str(val_img_dir / ext))))
    paths = [Path(p) for p in sampled]
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]
    return paths


def _load_gt_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    gts: list[tuple[int, list[float]]] = []
    if not label_path.exists():
        return gts
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            pts = line.strip().split()
            if len(pts) == 5:
                c = int(pts[0])
                xc, yc, bw, bh = float(pts[1]), float(pts[2]), float(pts[3]), float(pts[4])
                gts.append(
                    (
                        c,
                        [
                            (xc - bw / 2.0) * width,
                            (yc - bh / 2.0) * height,
                            (xc + bw / 2.0) * width,
                            (yc + bh / 2.0) * height,
                        ],
                    )
                )
    return gts


def _evaluate_stage(
    cached_records: list[dict],
    names: dict[int, str],
    use_stage2: bool = False,
    bundle: dict | None = None,
) -> dict:
    correct = 0
    wrong = 0
    missed = 0
    overrides = 0
    total_preds = 0
    confusions: Counter[tuple[str, str]] = Counter()
    missed_cls: Counter[str] = Counter()

    for rec in cached_records:
        im = rec["image"]
        gts = rec["gts"]
        preds = rec["yolo_preds"]

        if use_stage2 and bundle is not None:
            eval_preds = []
            for pc, pb, pconf in preds:
                total_preds += 1
                yolo_name = names.get(pc, f"Class {pc}")
                s2_res = classify_crop_stage2(bundle, im, tuple(pb), pad_frac=0.10)
                final_cid, _, fused_conf, used_s2 = fuse_stage1_stage2(
                    pc,
                    yolo_name,
                    pconf,
                    s2_res,
                    bundle=bundle,
                    yolo_names=names,
                )
                if used_s2:
                    overrides += 1
                eval_preds.append((final_cid, pb, fused_conf))
        else:
            eval_preds = preds
            total_preds += len(preds)

        for gc, gb in gts:
            best_iou, best_pc = 0.0, None
            for pc, pb, _ in eval_preds:
                v = _iou(gb, pb)
                if v > best_iou:
                    best_iou, best_pc = v, pc
            if best_iou >= 0.35 and best_pc is not None:
                if best_pc == gc:
                    correct += 1
                else:
                    wrong += 1
                    confusions[(names.get(gc, str(gc)), names.get(best_pc, str(best_pc)))] += 1
            else:
                missed += 1
                missed_cls[names.get(gc, str(gc))] += 1

    return {
        "correct": correct,
        "wrong": wrong,
        "missed": missed,
        "total": correct + wrong + missed,
        "overrides": overrides,
        "total_preds": total_preds,
        "confusions": confusions,
        "missed_cls": missed_cls,
    }


def _print_report(title: str, num_images: int, stats: dict) -> None:
    tot = max(1, stats["total"])
    c = stats["correct"]
    w = stats["wrong"]
    m = stats["missed"]
    print(f"\n=== {title} ===")
    print(
        f"Sampled {num_images} val images | GT={stats['total']}: "
        f"correct={c} ({c * 100.0 / tot:.1f}%), "
        f"wrong_name={w} ({w * 100.0 / tot:.1f}%), "
        f"missed={m} ({m * 100.0 / tot:.1f}%)"
    )
    if stats["overrides"] > 0 or "Two-Stage" in title:
        print(f"Stage-2 overrides: {stats['overrides']} / {stats['total_preds']} predicted boxes")
    print("Top 20 GT -> Predicted wrong food-name confusions:")
    for (gt_n, pr_n), cnt in stats["confusions"].most_common(20):
        print(f"  {gt_n} -> {pr_n}: {cnt}")
    print("Top 15 missed GT classes:")
    for n, cnt in stats["missed_cls"].most_common(15):
        print(f"  {n}: {cnt}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose Version 6 YOLO food-name confusions with optional Stage-2 fusion."
    )
    parser.add_argument(
        "--dataset-dir",
        default="Food_Detection/DataSet/Version6 Used Data",
        help="Path to YOLO dataset root containing dataset.yaml, images/val, and labels/val.",
    )
    parser.add_argument(
        "--yolo-weights",
        default=None,
        help=(
            "Path to Stage-1 YOLO weights "
            "(auto-resolves V6 first, falling back to V4 if V6 weights are absent)."
        ),
    )
    parser.add_argument(
        "--stage2-weights",
        default=None,
        help="Optional path to Stage-2 crop classifier checkpoint (auto-checks V6 candidates if omitted).",
    )
    parser.add_argument(
        "--no-stage2",
        action="store_true",
        help="Disable Stage-2 loading/evaluation and run single-stage YOLO baseline only.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit on number of validation images to evaluate.",
    )
    args = parser.parse_args()

    dataset_dir = _resolve_path(args.dataset_dir)
    yolo_weights, is_v4_fallback = _resolve_yolo_weights(args.yolo_weights)

    with open(dataset_dir / "dataset.yaml", encoding="utf-8") as f:
        raw_names = yaml.safe_load(f)["names"]
    names: dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}

    val_imgs = _collect_val_images(dataset_dir, max_images=args.max_images)
    if not val_imgs:
        print(f"No validation images found under {dataset_dir / 'images' / 'val'}", file=sys.stderr)
        return 1

    model = YOLO(str(yolo_weights))
    model_nc = len(model.names) if hasattr(model, "names") and model.names else 0
    if is_v4_fallback or (model_nc and model_nc != len(names)):
        print(
            f"[YOLO Fallback Notice] V6 YOLO weights not found; falling back to "
            f"{model_nc or 'V4'}-class weights ({yolo_weights}) on {len(names)}-class V6 val split. "
            f"New V6 classes (203..{len(names) - 1}) will not be predicted until V6 YOLO training completes."
        )
    else:
        print(f"[YOLO] Loaded {model_nc}-class weights: {yolo_weights}")

    cached_records: list[dict] = []
    for p in val_imgs:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        lp = dataset_dir / "labels" / "val" / f"{p.stem}.txt"
        gts = _load_gt_boxes(lp, w, h)
        res = model.predict(im, conf=0.25, iou=0.45, imgsz=800, verbose=False)[0]
        preds = [(int(b.cls[0]), b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes]
        cached_records.append({"path": p, "image": im, "gts": gts, "yolo_preds": preds})

    s1_stats = _evaluate_stage(cached_records, names, use_stage2=False)
    _print_report("Single-Stage YOLO Baseline", len(val_imgs), s1_stats)

    if args.no_stage2:
        print("\n[Stage-2] Skipped (--no-stage2 specified).")
        return 0

    stage2_target = args.stage2_weights
    if stage2_target is None:
        stage2_target = _resolve_v6_stage2_candidate()
        if stage2_target is None:
            print(
                "\n[Stage-2] ABSENT: Version 6 Stage-2 crop classifier weights not found "
                f"(checked {', '.join(V6_STAGE2_CANDIDATES)})."
            )
            print(
                "[Stage-2] Skipping two-stage evaluation. Train real Stage-2 weights via "
                "Food_Detection/NoteBooks/Food Detection/Version6/food_crop_classifier_v6_training.ipynb "
                "on Colab GPU to evaluate Stage-2 val accuracy gains."
            )
            return 0

    bundle, s2_status, s2_msg = load_crop_classifier_with_status(model_path=stage2_target)
    if s2_status != "loaded" or bundle is None:
        print(f"\n[Stage-2] {s2_status.upper()}: {s2_msg}")
        print(
            "[Stage-2] Skipping two-stage evaluation. Train real Stage-2 weights via "
            "Food_Detection/NoteBooks/Food Detection/Version6/food_crop_classifier_v6_training.ipynb "
            "on Colab GPU to evaluate Stage-2 val accuracy gains."
        )
        return 0

    if len(bundle["class_names"]) != len(names):
        print(
            f"\n[Stage-2 Notice] Stage-2 checkpoint has {len(bundle['class_names'])} classes, "
            f"which differs from dataset {len(names)} classes; fuse_stage1_stage2 will skip overrides."
        )

    s2_stats = _evaluate_stage(cached_records, names, use_stage2=True, bundle=bundle)
    _print_report(
        f"Two-Stage YOLO + Stage-2 ({bundle['arch']})",
        len(val_imgs),
        s2_stats,
    )
    delta_correct = s2_stats["correct"] - s1_stats["correct"]
    delta_wrong = s2_stats["wrong"] - s1_stats["wrong"]
    print(
        f"\nDelta vs Single-Stage: correct {delta_correct:+d}, wrong_name {delta_wrong:+d}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
