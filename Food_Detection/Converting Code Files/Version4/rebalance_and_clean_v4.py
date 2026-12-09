"""Rebalance and clean Version4 Used Data into Version5 Used Data (Option 2).

Implements:
- Safety & idempotency guards protecting Version3 and Version4 Used Data.
- Stage 1: Tiny (< min_area) and huge (> max_area) outlier box removal across train/val/test.
- Stage 2: Same-image overlap deduplication (same-class IoU >= dup_iou, cross-class
  collision logging + specificity hierarchy >= 0.85 / quarantine >= 0.90 in train)
  and top-13 confused-pair occurrence & co-occurrence audit across train/val.
- Stage 3: Rarity-first whole-image selection on train only (Phase A rare-class
  protection + Phase B cap-preserving fill) without ever dropping individual valid
  boxes from kept multi-dish images.
- Stage 4: Copy kept images, write cleaned labels, write dataset.yaml, and emit
  rebalance_audit_report.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Generic fallback -> more specific classes (used when cross-class IoU >= 0.85 in train)
SPECIFICITY_HIERARCHY: dict[str, set[str]] = {
    "Chutney": {
        "Coconut chutney",
        "Tomato chutney",
        "Mint chutney",
    },
    "Vegetable curry": {
        "Paneer butter masala",
        "Poriyal",
        "Vegetable pulao",
        "Avial",
        "Kurma",
        "Kootu",
        "Palak paneer",
        "Chana masala",
        "Mushroom curry",
        "Beetroot poriyal",
        "Carrot poriyal",
    },
    "Rice": {
        "Sambar rice",
        "Lemon rice",
        "Curd rice",
        "Tomato rice",
        "Rasam rice",
        "Pulao",
        "Vegetable pulao",
        "Vegetable fried rice",
        "Fried rice",
        "Chicken biryani",
        "Mutton biryani",
    },
}

# Top-13 confused pairs from implementation_plan.md
TOP_CONFUSED_PAIRS: list[tuple[str, str]] = [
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


@dataclass(frozen=True)
class YoloBox:
    cid: int
    xc: float
    yc: float
    bw: float
    bh: float
    area: float
    orig_idx: int


@dataclass
class ImageRecord:
    stem: str
    img_path: Path
    boxes: list[YoloBox]
    class_counts: Counter[int]
    is_v4_rot: bool


def _is_same_or_child(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_paths(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Resolve and validate input/output directories against protected Version3/4 paths."""
    in_resolved = input_dir.resolve()
    out_resolved = output_dir.resolve()

    if not in_resolved.exists() or not (in_resolved / "dataset.yaml").exists():
        raise FileNotFoundError(
            f"Input dataset directory or dataset.yaml not found: {in_resolved}"
        )

    repo_root = Path(__file__).resolve().parents[3]
    protected_dirs = [
        in_resolved,
        repo_root / "Food_Detection" / "DataSet" / "Version3 Used Data",
        repo_root / "Food_Detection" / "DataSet" / "Version4 Used Data",
        repo_root / "Food_Detection" / "Models" / "Food Detection" / "Version3",
        repo_root / "Incredient_Identification" / "DataSet" / "Version3 Used Data",
        repo_root / "Incredient_Identification" / "Models" / "Ingredient Identification" / "Version3",
    ]

    for p in protected_dirs:
        p_res = p.resolve()
        if _is_same_or_child(out_resolved, p_res):
            raise ValueError(
                f"Unsafe output_dir '{out_resolved}': resolves to or inside protected path '{p_res}'."
            )
        if _is_same_or_child(p_res, out_resolved):
            raise ValueError(
                f"Unsafe output_dir '{out_resolved}': contains protected path '{p_res}'."
            )

    return in_resolved, out_resolved


def compute_iou(b1: YoloBox, b2: YoloBox) -> float:
    x1_1, y1_1 = b1.xc - b1.bw / 2.0, b1.yc - b1.bh / 2.0
    x2_1, y2_1 = b1.xc + b1.bw / 2.0, b1.yc + b1.bh / 2.0
    x1_2, y1_2 = b2.xc - b2.bw / 2.0, b2.yc - b2.bh / 2.0
    x2_2, y2_2 = b2.xc + b2.bw / 2.0, b2.yc + b2.bh / 2.0

    ix1 = max(x1_1, x1_2)
    iy1 = max(y1_1, y1_2)
    ix2 = min(x2_1, x2_2)
    iy2 = min(y2_1, y2_2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = (x2_1 - x1_1) * (y2_1 - y1_1) + (x2_2 - x1_2) * (y2_2 - y1_2) - inter
    return inter / union if union > 0.0 else 0.0


def load_dataset_yaml(yaml_path: Path) -> tuple[int, dict[int, str]]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_names = cfg["names"]
    if isinstance(raw_names, list):
        names = {i: str(name) for i, name in enumerate(raw_names)}
    else:
        names = {int(k): str(v) for k, v in raw_names.items()}
    nc = int(cfg.get("nc", len(names)))
    return nc, names


def find_image_for_stem(images_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        cand = images_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def compute_confused_pair_audit(
    records: list[ImageRecord],
    names: dict[int, str],
) -> list[dict[str, Any]]:
    name_to_id = {v: k for k, v in names.items()}
    class_box_counts: Counter[int] = Counter()
    class_image_counts: Counter[int] = Counter()
    pair_cooccurrence_imgs: Counter[tuple[int, int]] = Counter()
    pair_cooccurrence_boxes: Counter[tuple[int, int]] = Counter()

    for rec in records:
        class_box_counts.update(rec.class_counts)
        present = set(rec.class_counts.keys())
        for c in present:
            class_image_counts[c] += 1
        for a_name, b_name in TOP_CONFUSED_PAIRS:
            ca = name_to_id.get(a_name)
            cb = name_to_id.get(b_name)
            if ca is None or cb is None:
                continue
            if ca in present and cb in present:
                key = (ca, cb)
                pair_cooccurrence_imgs[key] += 1
                pair_cooccurrence_boxes[key] += min(
                    rec.class_counts[ca], rec.class_counts[cb]
                )

    audit: list[dict[str, Any]] = []
    for a_name, b_name in TOP_CONFUSED_PAIRS:
        ca = name_to_id.get(a_name)
        cb = name_to_id.get(b_name)
        audit.append(
            {
                "pair": f"{a_name} <-> {b_name}",
                "class_a": a_name,
                "class_b": b_name,
                "class_a_boxes": class_box_counts.get(ca, 0) if ca is not None else 0,
                "class_b_boxes": class_box_counts.get(cb, 0) if cb is not None else 0,
                "class_a_images": class_image_counts.get(ca, 0) if ca is not None else 0,
                "class_b_images": class_image_counts.get(cb, 0) if cb is not None else 0,
                "cooccurring_images": (
                    pair_cooccurrence_imgs.get((ca, cb), 0)
                    if ca is not None and cb is not None
                    else 0
                ),
                "cooccurring_min_box_pairs": (
                    pair_cooccurrence_boxes.get((ca, cb), 0)
                    if ca is not None and cb is not None
                    else 0
                ),
            }
        )
    return audit


def process_split_stage1_stage2(
    split: str,
    input_dir: Path,
    nc: int,
    names: dict[int, str],
    min_area: float,
    max_area: float,
    dup_iou: float,
) -> tuple[list[ImageRecord], list[ImageRecord], dict[str, Any]]:
    """Run Stage 1 outlier removal and Stage 2 deduplication/audit on one split."""
    images_dir = input_dir / "images" / split
    labels_dir = input_dir / "labels" / split

    img_by_stem: dict[str, Path] = {}
    if images_dir.exists():
        for p in images_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                img_by_stem[p.stem] = p

    label_files = sorted(labels_dir.glob("*.txt")) if labels_dir.exists() else []

    raw_records: list[ImageRecord] = []
    cleaned_records: list[ImageRecord] = []
    cross_class_collisions: list[dict[str, Any]] = []

    raw_boxes_total = 0
    dropped_invalid = 0
    dropped_tiny = 0
    dropped_huge = 0
    dropped_zero_box_images = 0
    dropped_missing_image = 0
    dropped_same_class_dup = 0
    dropped_cross_class_specificity = 0
    dropped_cross_class_quarantine = 0

    for lp in label_files:
        stem = lp.stem
        img_path = img_by_stem.get(stem)
        if img_path is None:
            dropped_missing_image += 1
            continue

        raw_boxes: list[YoloBox] = []
        stage1_boxes: list[YoloBox] = []
        lines = lp.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            parts = line.strip().split()
            if not parts:
                continue
            raw_boxes_total += 1
            if len(parts) < 5:
                dropped_invalid += 1
                continue
            try:
                cid = int(parts[0])
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError:
                dropped_invalid += 1
                continue

            if not (
                0 <= cid < nc
                and 0.0 <= xc <= 1.0
                and 0.0 <= yc <= 1.0
                and bw > 0.0
                and bh > 0.0
            ):
                dropped_invalid += 1
                continue

            area = bw * bh
            box = YoloBox(cid=cid, xc=xc, yc=yc, bw=bw, bh=bh, area=area, orig_idx=idx)
            raw_boxes.append(box)

            if area < min_area:
                dropped_tiny += 1
                continue
            if area > max_area:
                dropped_huge += 1
                continue
            stage1_boxes.append(box)

        if raw_boxes:
            raw_records.append(
                ImageRecord(
                    stem=stem,
                    img_path=img_path,
                    boxes=raw_boxes,
                    class_counts=Counter(b.cid for b in raw_boxes),
                    is_v4_rot=stem.startswith("v4_rot_"),
                )
            )

        if not stage1_boxes:
            dropped_zero_box_images += 1
            continue

        # Stage 2a: Sort by (-area, orig_idx) for deterministic greedy deduplication
        stage1_boxes.sort(key=lambda b: (-b.area, b.orig_idx))
        after_same_class: list[YoloBox] = []
        for box in stage1_boxes:
            if any(
                box.cid == kb.cid and compute_iou(box, kb) >= dup_iou
                for kb in after_same_class
            ):
                dropped_same_class_dup += 1
                continue
            after_same_class.append(box)

        # Stage 2b: Cross-class overlap logging & train-only conflict resolution
        dropped_indices: set[int] = set()
        for i in range(len(after_same_class)):
            if i in dropped_indices:
                continue
            bi = after_same_class[i]
            for j in range(i + 1, len(after_same_class)):
                if j in dropped_indices:
                    continue
                bj = after_same_class[j]
                if bi.cid == bj.cid:
                    continue
                iou = compute_iou(bi, bj)
                if iou < dup_iou:
                    continue

                ni = names[bi.cid]
                nj = names[bj.cid]
                resolution = "logged_only"

                if split == "train" and iou >= 0.85:
                    if ni in SPECIFICITY_HIERARCHY and nj in SPECIFICITY_HIERARCHY[ni]:
                        dropped_indices.add(i)
                        dropped_cross_class_specificity += 1
                        resolution = f"dropped_generic:{ni}_kept_specific:{nj}"
                    elif nj in SPECIFICITY_HIERARCHY and ni in SPECIFICITY_HIERARCHY[nj]:
                        dropped_indices.add(j)
                        dropped_cross_class_specificity += 1
                        resolution = f"dropped_generic:{nj}_kept_specific:{ni}"
                    elif iou >= 0.90:
                        dropped_indices.add(j)
                        dropped_cross_class_quarantine += 1
                        resolution = f"quarantined:{nj}_kept_first:{ni}"

                cross_class_collisions.append(
                    {
                        "split": split,
                        "image": stem,
                        "class_a": ni,
                        "class_b": nj,
                        "iou": round(iou, 4),
                        "resolution": resolution,
                    }
                )

                if i in dropped_indices:
                    break

        final_boxes = [
            b for idx_b, b in enumerate(after_same_class) if idx_b not in dropped_indices
        ]
        # Restore original label ordering for clean output readability
        final_boxes.sort(key=lambda b: b.orig_idx)

        if not final_boxes:
            dropped_zero_box_images += 1
            continue

        cleaned_records.append(
            ImageRecord(
                stem=stem,
                img_path=img_path,
                boxes=final_boxes,
                class_counts=Counter(b.cid for b in final_boxes),
                is_v4_rot=stem.startswith("v4_rot_"),
            )
        )

    split_stats = {
        "raw_images": len(label_files),
        "raw_boxes": raw_boxes_total,
        "dropped_invalid_boxes": dropped_invalid,
        "dropped_tiny_boxes": dropped_tiny,
        "dropped_huge_boxes": dropped_huge,
        "dropped_missing_image": dropped_missing_image,
        "dropped_zero_box_images": dropped_zero_box_images,
        "dropped_same_class_dup_boxes": dropped_same_class_dup,
        "dropped_cross_class_specificity_boxes": dropped_cross_class_specificity,
        "dropped_cross_class_quarantine_boxes": dropped_cross_class_quarantine,
        "cleaned_images": len(cleaned_records),
        "cleaned_boxes": sum(len(r.boxes) for r in cleaned_records),
        "cross_class_collisions": cross_class_collisions,
    }
    return raw_records, cleaned_records, split_stats


def rebalance_train_images(
    records: list[ImageRecord],
    nc: int,
    max_per_class: int,
    min_protect: int,
) -> list[ImageRecord]:
    """Stage 3: Rarity-first whole-image selection on cleaned train images."""
    total_avail: Counter[int] = Counter()
    for rec in records:
        total_avail.update(rec.class_counts)

    cur: Counter[int] = Counter()
    selected_indices: set[int] = set()
    img_pool: set[int] = set(range(len(records)))

    # Phase A: Rare-Class Protection
    for c in sorted(range(nc), key=lambda cid: (total_avail[cid], cid)):
        while cur[c] < min_protect:
            cands = [i for i in img_pool if c in records[i].class_counts]
            if not cands:
                break
            cands.sort(
                key=lambda i: (
                    records[i].is_v4_rot,
                    sum(cur[oc] * cnt for oc, cnt in records[i].class_counts.items()),
                    sum(
                        total_avail[oc] * cnt
                        for oc, cnt in records[i].class_counts.items()
                    ),
                    records[i].stem,
                )
            )
            pick = cands[0]
            selected_indices.add(pick)
            img_pool.remove(pick)
            cur.update(records[pick].class_counts)

    # Phase B: Cap-Preserving Fill
    remaining = sorted(
        img_pool,
        key=lambda i: (
            records[i].is_v4_rot,
            min(cur[c] for c in records[i].class_counts),
            sum(cur[c] for c in records[i].class_counts),
            records[i].stem,
        ),
    )
    for i in remaining:
        if all(cur[c] + cnt <= max_per_class for c, cnt in records[i].class_counts.items()):
            selected_indices.add(i)
            cur.update(records[i].class_counts)

    kept = [records[i] for i in sorted(selected_indices, key=lambda idx: records[idx].stem)]
    return kept


def write_split_outputs(
    output_dir: Path,
    split: str,
    records: list[ImageRecord],
) -> None:
    img_out_dir = output_dir / "images" / split
    lbl_out_dir = output_dir / "labels" / split
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        shutil.copy2(rec.img_path, img_out_dir / rec.img_path.name)
        lines = [
            f"{b.cid} {b.xc:.6f} {b.yc:.6f} {b.bw:.6f} {b.bh:.6f}"
            for b in rec.boxes
        ]
        (lbl_out_dir / f"{rec.stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def summarize_class_balance(
    records: list[ImageRecord],
    nc: int,
    names: dict[int, str],
) -> dict[str, Any]:
    counts: Counter[int] = Counter()
    for rec in records:
        counts.update(rec.class_counts)
    present_vals = [counts[c] for c in range(nc) if counts[c] > 0]
    min_val = min(present_vals) if present_vals else 0
    max_val = max(present_vals) if present_vals else 0
    ratio = round(max_val / min_val, 4) if min_val > 0 else None
    rot_imgs = sum(1 for r in records if r.is_v4_rot)
    rot_boxes = sum(len(r.boxes) for r in records if r.is_v4_rot)

    return {
        "images": len(records),
        "boxes": sum(len(r.boxes) for r in records),
        "v4_rot_images": rot_imgs,
        "v4_rot_boxes": rot_boxes,
        "classes_present": len(present_vals),
        "nc": nc,
        "min_boxes_per_class": min_val,
        "max_boxes_per_class": max_val,
        "imbalance_ratio": ratio,
        "per_class_counts": {names[c]: counts.get(c, 0) for c in range(nc)},
    }


def write_dataset_yaml(output_dir: Path, nc: int, names: dict[int, str]) -> None:
    yaml_obj = {
        "path": output_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": nc,
        "names": {int(k): str(v) for k, v in names.items()},
    }
    with open(output_dir / "dataset.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_obj, f, sort_keys=False, allow_unicode=True)


def run_rebalance(
    input_dir: Path,
    output_dir: Path,
    min_area: float = 0.002,
    max_area: float = 0.85,
    max_per_class: int = 185,
    min_protect: int = 40,
    dup_iou: float = 0.80,
    seed: int = 42,
) -> dict[str, Any]:
    in_resolved, out_resolved = validate_paths(input_dir, output_dir)
    nc, names = load_dataset_yaml(in_resolved / "dataset.yaml")

    # Cleanly wipe and recreate output_dir
    if out_resolved.exists():
        shutil.rmtree(out_resolved)
    out_resolved.mkdir(parents=True, exist_ok=True)

    split_reports: dict[str, Any] = {}
    all_collisions: list[dict[str, Any]] = []
    raw_by_split: dict[str, list[ImageRecord]] = {}
    cleaned_by_split: dict[str, list[ImageRecord]] = {}

    for split in ("train", "val", "test"):
        raw_recs, clean_recs, stats = process_split_stage1_stage2(
            split=split,
            input_dir=in_resolved,
            nc=nc,
            names=names,
            min_area=min_area,
            max_area=max_area,
            dup_iou=dup_iou,
        )
        raw_by_split[split] = raw_recs
        cleaned_by_split[split] = clean_recs
        all_collisions.extend(stats.pop("cross_class_collisions"))
        split_reports[split] = stats

    final_train = rebalance_train_images(
        records=cleaned_by_split["train"],
        nc=nc,
        max_per_class=max_per_class,
        min_protect=min_protect,
    )
    final_by_split = {
        "train": final_train,
        "val": cleaned_by_split["val"],
        "test": cleaned_by_split["test"],
    }

    for split, recs in final_by_split.items():
        write_split_outputs(out_resolved, split, recs)

    write_dataset_yaml(out_resolved, nc, names)

    report = {
        "config": {
            "input_dir": in_resolved.as_posix(),
            "output_dir": out_resolved.as_posix(),
            "min_area": min_area,
            "max_area": max_area,
            "max_per_class": max_per_class,
            "min_protect": min_protect,
            "dup_iou": dup_iou,
            "seed": seed,
        },
        "stage1_stage2_splits": split_reports,
        "before_summary": {
            split: summarize_class_balance(raw_by_split[split], nc, names)
            for split in ("train", "val", "test")
        },
        "after_summary": {
            split: summarize_class_balance(final_by_split[split], nc, names)
            for split in ("train", "val", "test")
        },
        "cross_class_high_iou_collisions": all_collisions,
        "confused_pair_audit": {
            "train_before": compute_confused_pair_audit(raw_by_split["train"], names),
            "train_after": compute_confused_pair_audit(final_by_split["train"], names),
            "val_before": compute_confused_pair_audit(raw_by_split["val"], names),
            "val_after": compute_confused_pair_audit(final_by_split["val"], names),
        },
    }

    with open(out_resolved / "rebalance_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    default_input = repo_root / "Food_Detection" / "DataSet" / "Version4 Used Data"
    default_output = repo_root / "Food_Detection" / "DataSet" / "Version5 Used Data"

    parser = argparse.ArgumentParser(
        description="Rebalance and clean Version4 Used Data into Version5 Used Data."
    )
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--min-area", type=float, default=0.002)
    parser.add_argument("--max-area", type=float, default=0.85)
    parser.add_argument("--max-per-class", type=int, default=185)
    parser.add_argument("--min-protect", type=int, default=40)
    parser.add_argument("--dup-iou", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_rebalance(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            min_area=args.min_area,
            max_area=args.max_area,
            max_per_class=args.max_per_class,
            min_protect=args.min_protect,
            dup_iou=args.dup_iou,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    tr_before = report["before_summary"]["train"]
    tr_after = report["after_summary"]["train"]
    val_after = report["after_summary"]["val"]
    test_after = report["after_summary"]["test"]
    print(
        f"Completed Version5 rebalance:\n"
        f"  train: {tr_before['images']} -> {tr_after['images']} imgs, "
        f"{tr_before['boxes']} -> {tr_after['boxes']} boxes, "
        f"v4_rot {tr_before['v4_rot_images']} -> {tr_after['v4_rot_images']} imgs, "
        f"classes={tr_after['classes_present']}/{tr_after['nc']}, "
        f"min={tr_after['min_boxes_per_class']}, max={tr_after['max_boxes_per_class']}, "
        f"ratio={tr_after['imbalance_ratio']}x\n"
        f"  val:   {val_after['images']} imgs, {val_after['boxes']} boxes\n"
        f"  test:  {test_after['images']} imgs, {test_after['boxes']} boxes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
