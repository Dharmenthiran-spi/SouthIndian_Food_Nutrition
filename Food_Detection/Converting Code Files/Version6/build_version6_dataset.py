"""Build Version 6 YOLO Detection Dataset (233 classes) from V5 + 30 New Classes.

1. Copies all existing images & labels from read-only `Version5 Used Data`
   (classes 0..202, preserving splits, filenames, SAMPLE_TEST_IMAGES,
   v3_bananaleaf_*, v3_platter_*, v3_huggig_*, v4_rot_*).
2. Reads collected natural images for the 30 new South Indian classes (203..232)
   from `Food_Detection/DataSet/RawData/Version6_SouthIndian/`.
3. Re-verifies quality + exact MD5 + dHash/pHash (Hamming <= 5) deduplication
   across all 30 classes and splits (zero cross-split duplicate leakage).
4. Splits each new class deterministically ~80/10/10 (min >= 40 train, >= 5 val,
   >= 5 test, total >= 50 natural images per class).
5. Runs `mobile_sam.pt` foreground segmentation to compute clean tight bounding
   boxes (0.05 <= bw*bh <= 0.85, fallback 0.500000 0.500000 0.820000 0.820000).
6. Writes `dataset.yaml` (POSIX forward slashes, nc: 233, names 0..232),
   verifies all dataset invariants, and writes `v6_build_report.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ultralytics import SAM
import yaml

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from collect_south_indian_classes_v6 import (  # noqa: E402
    NEW_CLASSES_V6,
    HashIndex,
    compute_dhash,
    compute_dhash_bilinear,
    compute_phash,
    decode_and_validate_bytes,
    file_md5,
)


ROOT_DIR = THIS_DIR.parents[2]
V5_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version5 Used Data"
RAW_V6_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version6_SouthIndian"
V6_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version6 Used Data"
MOBILE_SAM_PATH = ROOT_DIR / "mobile_sam.pt"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SAMPLE_TEST_IMAGES = (
    "test/v3_bananaleaf_0219.jpg",
    "val/v3_bananaleaf_0230.jpg",
    "test/v3_platter_0001.jpg",
    "val/v3_platter_0003.jpg",
)

FALLBACK_BOX = (0.500000, 0.500000, 0.820000, 0.820000)


def _is_same_or_child(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_safe_paths(v5_dir: Path, raw_v6_dir: Path, out_dir: Path) -> None:
    protected = [
        v5_dir,
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version3 Used Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version4 Used Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version4 Crop Classifier Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "Version5 Used Data",
        ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version1",
        ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version2",
        ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version3",
        ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version4_Appalam",
        ROOT_DIR / "Food_Detection" / "DataSet" / "RawData" / "Version4_Downloads",
    ]
    out_res = out_dir.resolve()
    for p in protected:
        p_res = p.resolve()
        if _is_same_or_child(out_res, p_res) or _is_same_or_child(p_res, out_res):
            raise ValueError(
                f"Unsafe output directory '{out_res}' overlaps protected path '{p_res}'."
            )
    if not (v5_dir / "dataset.yaml").exists():
        raise FileNotFoundError(f"V5 dataset.yaml not found at {v5_dir}")
    if not raw_v6_dir.exists():
        raise FileNotFoundError(f"Raw V6 directory not found at {raw_v6_dir}")


def extract_mask_box(mask_2d: np.ndarray, w: int, h: int) -> tuple[float, float, float, float] | None:
    m = cv2.resize(
        (mask_2d > 0.5).astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
    ys, xs = np.where(m > 0)
    if len(xs) < 16:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    area = bw * bh
    if not (0.05 <= area <= 0.85):
        return None
    if bw < 0.10 or bh < 0.10:
        return None
    if max(bw / max(bh, 1e-6), bh / max(bw, 1e-6)) > 5.0:
        return None
    xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / float(w)))
    yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / float(h)))
    return (round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6))


def get_sam_foreground_box(
    sam_model: SAM | None, img_path: Path
) -> tuple[tuple[float, float, float, float], bool]:
    """Return ((xc, yc, bw, bh), used_sam_bool) constrained to 0.05 <= bw*bh <= 0.85."""
    if sam_model is None:
        return FALLBACK_BOX, False
    img = cv2.imread(str(img_path))
    if img is None:
        return FALLBACK_BOX, False
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return FALLBACK_BOX, False

    prompts: list[dict[str, Any]] = [
        {"points": [[w // 2, h // 2]], "labels": [1]},
        {
            "points": [
                [w // 2, h // 2],
                [w * 3 // 8, h // 2],
                [w * 5 // 8, h // 2],
                [w // 2, h * 3 // 8],
                [w // 2, h * 5 // 8],
            ],
            "labels": [1, 1, 1, 1, 1],
        },
        {"bboxes": [[int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)]]},
    ]

    for pr in prompts:
        try:
            res = sam_model.predict(source=img, verbose=False, **pr)[0]
            if res.masks is None or len(res.masks.data) == 0:
                continue
            for m_tensor in res.masks.data:
                box = extract_mask_box(m_tensor.cpu().numpy(), w, h)
                if box is not None:
                    return box, True
        except Exception:
            continue

    return FALLBACK_BOX, False


def copy_v5_base(v5_dir: Path, v6_dir: Path) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        src_img_dir = v5_dir / "images" / split
        src_lbl_dir = v5_dir / "labels" / split
        dst_img_dir = v6_dir / "images" / split
        dst_lbl_dir = v6_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        copied_imgs = 0
        copied_lbls = 0
        for p in sorted(src_img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                shutil.copy2(p, dst_img_dir / p.name)
                copied_imgs += 1
        for lp in sorted(src_lbl_dir.glob("*.txt")):
            shutil.copy2(lp, dst_lbl_dir / lp.name)
            copied_lbls += 1
        stats[split] = {"images": copied_imgs, "labels": copied_lbls}
    return stats


def verify_v6_dataset(v6_dir: Path, nc: int) -> dict[str, Any]:
    split_summary: dict[str, Any] = {}
    class_box_counts: Counter[int] = Counter()
    class_image_counts: Counter[int] = Counter()

    for split in ("train", "val", "test"):
        img_dir = v6_dir / "images" / split
        lbl_dir = v6_dir / "labels" / split
        img_stems = {
            p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }
        lbl_stems = {p.stem: p for p in lbl_dir.glob("*.txt")}
        if set(img_stems.keys()) != set(lbl_stems.keys()):
            missing_lbl = sorted(set(img_stems) - set(lbl_stems))[:5]
            missing_img = sorted(set(lbl_stems) - set(img_stems))[:5]
            raise AssertionError(
                f"1:1 stem mismatch in {split}: missing_lbl={missing_lbl}, missing_img={missing_img}"
            )

        split_cls_imgs: Counter[int] = Counter()
        split_cls_boxes: Counter[int] = Counter()
        total_boxes = 0
        for stem, lp in sorted(lbl_stems.items()):
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                raise AssertionError(f"Empty label file: {lp}")
            present_cids: set[int] = set()
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    raise AssertionError(f"Corrupt label line in {lp}: '{ln}'")
                cid = int(parts[0])
                xc, yc, bw, bh = [float(x) for x in parts[1:5]]
                if not (
                    0 <= cid < nc
                    and all(math.isfinite(v) for v in (xc, yc, bw, bh))
                    and 0.0 <= xc <= 1.0
                    and 0.0 <= yc <= 1.0
                    and bw > 0.0
                    and bh > 0.0
                    and 0.002 <= (bw * bh) <= 0.85
                ):
                    raise AssertionError(f"Out-of-bounds label in {lp}: '{ln}'")
                split_cls_boxes[cid] += 1
                class_box_counts[cid] += 1
                present_cids.add(cid)
                total_boxes += 1
            for c in present_cids:
                split_cls_imgs[c] += 1
                class_image_counts[c] += 1

        split_summary[split] = {
            "images": len(img_stems),
            "boxes": total_boxes,
            "classes_present": len(split_cls_imgs),
            "new_class_image_counts": {
                str(sp.cid): split_cls_imgs[sp.cid] for sp in NEW_CLASSES_V6
            },
        }

    for rel in SAMPLE_TEST_IMAGES:
        split_name, fname = rel.split("/", 1)
        if not (v6_dir / "images" / split_name / fname).exists():
            raise AssertionError(f"Missing required sample image: {rel}")

    return {
        "splits": split_summary,
        "total_images": sum(split_summary[s]["images"] for s in ("train", "val", "test")),
        "total_boxes": sum(split_summary[s]["boxes"] for s in ("train", "val", "test")),
        "classes_present_total": len([c for c in range(nc) if class_image_counts[c] > 0]),
        "class_image_counts_total": {str(c): class_image_counts[c] for c in range(nc)},
        "class_box_counts_total": {str(c): class_box_counts[c] for c in range(nc)},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Food_Detection/DataSet/Version6 Used Data (233 classes)."
    )
    parser.add_argument("--v5-dir", type=Path, default=V5_DIR)
    parser.add_argument("--raw-v6-dir", type=Path, default=RAW_V6_DIR)
    parser.add_argument("--output-dir", type=Path, default=V6_DIR)
    parser.add_argument("--sam-weights", type=Path, default=MOBILE_SAM_PATH)
    parser.add_argument("--min-per-class", type=int, default=50)
    parser.add_argument("--hamming-thresh", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)
    validate_safe_paths(args.v5_dir, args.raw_v6_dir, args.output_dir)

    with open(args.v5_dir / "dataset.yaml", "r", encoding="utf-8") as f:
        v5_cfg = yaml.safe_load(f)
    v5_names = {int(k): str(v) for k, v in v5_cfg["names"].items()}
    assert len(v5_names) == 203, f"Expected 203 V5 classes, got {len(v5_names)}"

    names: dict[int, str] = dict(v5_names)
    seen_lower = {v.lower() for v in names.values()}
    for sp in NEW_CLASSES_V6:
        assert sp.cid == len(names), f"Class ID sequence mismatch at {sp}"
        assert sp.name.lower() not in seen_lower, f"Duplicate class name: {sp.name}"
        names[sp.cid] = sp.name
        seen_lower.add(sp.name.lower())
    nc = len(names)
    assert nc == 233

    # Pre-validate all 30 new classes from RawData before wiping output_dir
    hash_index = HashIndex(hamming_thresh=args.hamming_thresh)
    dedup_stats = {"md5": 0, "dhash": 0, "phash": 0, "invalid": 0}
    clean_by_cid: dict[int, list[Path]] = {}

    for sp in NEW_CLASSES_V6:
        cdir = args.raw_v6_dir / f"{sp.cid:03d}_{sp.slug}"
        if not cdir.exists():
            raise FileNotFoundError(f"Missing collected class folder: {cdir}")
        kept: list[Path] = []
        for p in sorted(cdir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            raw_bytes = p.read_bytes()
            rgb, _ = decode_and_validate_bytes(raw_bytes)
            if rgb is None:
                dedup_stats["invalid"] += 1
                continue
            m = file_md5(p)
            dh = compute_dhash(rgb)
            dh_bi = compute_dhash_bilinear(rgb)
            ph = compute_phash(rgb)
            dup = hash_index.is_duplicate(m, dh, ph, dh_bi)
            if dup is not None:
                dedup_stats[dup] += 1
                continue
            hash_index.add(m, dh, ph, dh_bi)
            kept.append(p)
        if len(kept) < args.min_per_class:
            raise RuntimeError(
                f"Class {sp.cid} ({sp.name}) has only {len(kept)} clean deduplicated images (< {args.min_per_class})."
            )
        clean_by_cid[sp.cid] = kept

    # Cleanly build output directory
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Copying read-only Version5 Used Data base into Version6 Used Data...")
    v5_copied = copy_v5_base(args.v5_dir, args.output_dir)
    print("    V5 copied:", v5_copied)

    print(f"2/4 Loading MobileSAM from {args.sam_weights}...")
    sam_model = SAM(str(args.sam_weights)) if args.sam_weights.exists() else None

    rng = random.Random(args.seed)
    new_class_report: list[dict[str, Any]] = []
    sam_used_total = 0
    fallback_used_total = 0

    print("3/4 Splitting (80/10/10) and MobileSAM-boxing 30 new classes...")
    for sp in NEW_CLASSES_V6:
        imgs = list(clean_by_cid[sp.cid])
        rng.shuffle(imgs)
        n = len(imgs)
        n_val = max(5, round(n * 0.10))
        n_test = max(5, round(n * 0.10))
        n_train = n - n_val - n_test
        if n_train < 40:
            raise RuntimeError(f"Class {sp.cid} ({sp.name}) train={n_train} < 40")

        split_map = {
            "train": imgs[:n_train],
            "val": imgs[n_train : n_train + n_val],
            "test": imgs[n_train + n_val :],
        }

        sam_cls = 0
        fb_cls = 0
        split_counts = {}
        for split_name, sp_imgs in split_map.items():
            img_out = args.output_dir / "images" / split_name
            lbl_out = args.output_dir / "labels" / split_name
            for p in sp_imgs:
                (xc, yc, bw, bh), used_sam = get_sam_foreground_box(sam_model, p)
                if used_sam:
                    sam_cls += 1
                    sam_used_total += 1
                else:
                    fb_cls += 1
                    fallback_used_total += 1
                stem = p.stem
                shutil.copy2(p, img_out / f"{stem}.jpg")
                (lbl_out / f"{stem}.txt").write_text(
                    f"{sp.cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
                    encoding="utf-8",
                )
            split_counts[split_name] = len(sp_imgs)

        new_class_report.append(
            {
                "cid": sp.cid,
                "name": sp.name,
                "total_natural": n,
                "train": split_counts["train"],
                "val": split_counts["val"],
                "test": split_counts["test"],
                "sam_boxed": sam_cls,
                "fallback_boxed": fb_cls,
            }
        )
        print(
            f"    {sp.cid} {sp.name:18s}: total={n:3d} "
            f"(tr={split_counts['train']}, va={split_counts['val']}, te={split_counts['test']}) "
            f"SAM={sam_cls}/{n}"
        )

    print("4/4 Writing dataset.yaml and verifying invariants...")
    yaml_obj = {
        "path": args.output_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": nc,
        "names": {int(k): str(v) for k, v in names.items()},
    }
    with open(args.output_dir / "dataset.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_obj, f, sort_keys=False, allow_unicode=True)

    verified = verify_v6_dataset(args.output_dir, nc=nc)

    build_report = {
        "version": "6.0",
        "nc": nc,
        "v5_base_copied": v5_copied,
        "new_classes_count": len(NEW_CLASSES_V6),
        "new_classes_total_images": sum(r["total_natural"] for r in new_class_report),
        "sam_boxed_total": sam_used_total,
        "fallback_boxed_total": fallback_used_total,
        "dedup_filtered_at_build": dedup_stats,
        "new_classes": new_class_report,
        "verified_dataset_summary": verified,
        "invariants_passed": True,
    }
    (args.output_dir / "v6_build_report.json").write_text(
        json.dumps(build_report, indent=2), encoding="utf-8"
    )

    print("=" * 72)
    print(
        f"Version 6 Dataset built: nc={nc}, "
        f"total_images={verified['total_images']}, total_boxes={verified['total_boxes']}, "
        f"SAM={sam_used_total}, fallback={fallback_used_total}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
