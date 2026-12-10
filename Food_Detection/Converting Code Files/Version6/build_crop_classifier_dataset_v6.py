"""Build a balanced 224x224 Stage-2 dish crop classification dataset from Version6 Used Data.

Extracts bounding-box crops with 10% context padding, filters tiny (<0.2%) and huge (>85%)
outlier boxes, prioritizes non-rotated originals before v4_rot_* augmentations in train up to
--max-per-class, and outputs ImageFolder-compatible splits (233 classes) plus class_map.json
and stats.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def sanitize_class_folder(cid: int, name: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "", name.replace(" ", "_"))
    if not safe_name:
        safe_name = f"class_{cid}"
    return f"{cid:03d}_{safe_name}"


def load_dataset_yaml(dataset_dir: Path) -> tuple[int, dict[int, str]]:
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"dataset.yaml not found in {dataset_dir}")
    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_names = cfg.get("names")
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    elif isinstance(raw_names, list):
        names = {idx: str(v) for idx, v in enumerate(raw_names)}
    else:
        raise ValueError(f"Unsupported 'names' format in {yaml_path}")

    nc = int(cfg.get("nc", len(names)))
    if len(names) != nc:
        raise ValueError(f"dataset.yaml nc={nc} does not match len(names)={len(names)}")
    for cid in range(nc):
        if cid not in names:
            raise ValueError(f"Missing class id {cid} in dataset.yaml names")
    return nc, names


def validate_output_dir(dataset_dir: Path, output_dir: Path) -> None:
    resolved_in = dataset_dir.resolve()
    resolved_out = output_dir.resolve()

    if resolved_out == resolved_in or resolved_in in resolved_out.parents or resolved_out in resolved_in.parents:
        raise ValueError(
            f"Refusing to write output_dir={resolved_out} because it overlaps dataset_dir={resolved_in}"
        )

    protected_names = {
        "Version3 Used Data",
        "Version4 Used Data",
        "Version5 Used Data",
        "Version6 Used Data",
        "Version4 Crop Classifier Data",
    }
    for part in resolved_out.parts:
        if part in protected_names:
            raise ValueError(
                f"Refusing to overwrite or write inside protected directory '{part}': {resolved_out}"
            )

    repo_root = Path(__file__).resolve().parents[3]
    protected_paths = [
        repo_root / "Food_Detection" / "DataSet" / "Version3 Used Data",
        repo_root / "Food_Detection" / "DataSet" / "Version4 Used Data",
        repo_root / "Food_Detection" / "DataSet" / "Version4 Crop Classifier Data",
        repo_root / "Food_Detection" / "DataSet" / "Version5 Used Data",
        repo_root / "Food_Detection" / "DataSet" / "Version6 Used Data",
        repo_root / "Incredient_Identification" / "DataSet" / "Version3 Used Data",
        repo_root / "Incredient_Identification" / "DataSet" / "Version4 Used Data",
        repo_root / "Incredient_Identification" / "DataSet" / "Version6 Used Data",
    ]
    for p in protected_paths:
        rp = p.resolve()
        if resolved_out == rp or rp in resolved_out.parents or resolved_out in rp.parents:
            raise ValueError(f"Refusing to modify protected dataset path: {rp}")


def index_split_images(images_dir: Path) -> dict[str, Path]:
    if not images_dir.exists():
        return {}
    stem_to_path: dict[str, Path] = {}
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            stem_to_path[p.stem] = p
    return stem_to_path


def collect_split_candidates(
    dataset_dir: Path,
    split: str,
    nc: int,
    pad_frac: float,
    min_area: float,
    max_area: float,
) -> tuple[dict[int, list[dict]], dict[str, int]]:
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    stem_to_img = index_split_images(images_dir)

    candidates_by_cid: dict[int, list[dict]] = defaultdict(list)
    counters = {
        "raw_boxes": 0,
        "dropped_tiny": 0,
        "dropped_huge": 0,
        "dropped_invalid": 0,
    }

    if not labels_dir.exists():
        return candidates_by_cid, counters

    for lbl_path in sorted(labels_dir.glob("*.txt")):
        stem = lbl_path.stem
        img_path = stem_to_img.get(stem)
        if img_path is None:
            continue

        with Image.open(img_path) as im:
            img_w, img_h = im.size

        with lbl_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        for box_idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 5:
                counters["dropped_invalid"] += 1
                continue

            try:
                cid_f = float(parts[0])
                if not math.isfinite(cid_f):
                    counters["dropped_invalid"] += 1
                    continue
                cid = int(cid_f)
                xc, yc, bw, bh = map(float, parts[1:5])
            except (ValueError, OverflowError):
                counters["dropped_invalid"] += 1
                continue

            if (
                cid < 0
                or cid >= nc
                or not all(math.isfinite(v) for v in (xc, yc, bw, bh))
                or not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0)
                or bw <= 0.0
                or bh <= 0.0
            ):
                counters["dropped_invalid"] += 1
                continue

            counters["raw_boxes"] += 1
            area = bw * bh
            if area < min_area:
                counters["dropped_tiny"] += 1
                continue
            if area > max_area:
                counters["dropped_huge"] += 1
                continue

            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h
            pad_w = pad_frac * (x2 - x1)
            pad_h = pad_frac * (y2 - y1)

            cx1 = max(0, int(round(x1 - pad_w)))
            cy1 = max(0, int(round(y1 - pad_h)))
            cx2 = min(img_w, int(round(x2 + pad_w)))
            cy2 = min(img_h, int(round(y2 + pad_h)))

            if cx2 <= cx1 or cy2 <= cy1:
                counters["dropped_invalid"] += 1
                continue

            candidates_by_cid[cid].append(
                {
                    "img_path": img_path,
                    "stem": stem,
                    "box_idx": box_idx,
                    "crop_box": (cx1, cy1, cx2, cy2),
                    "cid": cid,
                }
            )

    return candidates_by_cid, counters


def select_candidates(
    candidates_by_cid: dict[int, list[dict]],
    split: str,
    nc: int,
    max_per_class: int,
    seed: int,
) -> dict[int, list[dict]]:
    selected_by_cid: dict[int, list[dict]] = {}
    for cid in range(nc):
        items = list(candidates_by_cid.get(cid, []))
        if split == "train" and max_per_class > 0:
            non_rot = [it for it in items if not it["stem"].startswith("v4_rot_")]
            rot = [it for it in items if it["stem"].startswith("v4_rot_")]
            rng = random.Random(seed + cid)
            rng.shuffle(non_rot)
            rng.shuffle(rot)
            chosen = non_rot[:max_per_class]
            if len(chosen) < max_per_class:
                chosen.extend(rot[: max_per_class - len(chosen)])
            selected_by_cid[cid] = chosen
        else:
            selected_by_cid[cid] = items
    return selected_by_cid


def write_split_crops(
    output_dir: Path,
    split: str,
    nc: int,
    yolo_id_to_folder: dict[int, str],
    selected_by_cid: dict[int, list[dict]],
    img_size: int,
) -> dict[int, int]:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    # ImageFolder requires no empty class directories in val/test; train always has all nc classes.
    if split == "train":
        for cid in range(nc):
            (split_dir / yolo_id_to_folder[cid]).mkdir(parents=True, exist_ok=True)

    by_image: dict[Path, list[dict]] = defaultdict(list)
    counts: dict[int, int] = {cid: 0 for cid in range(nc)}

    for cid, items in selected_by_cid.items():
        if not items:
            continue
        cls_dir = split_dir / yolo_id_to_folder[cid]
        cls_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            by_image[item["img_path"]].append(item)

    resampling = Image.Resampling.LANCZOS
    for img_path, items in sorted(by_image.items()):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            for item in items:
                cid = item["cid"]
                crop = rgb.crop(item["crop_box"]).resize((img_size, img_size), resampling)
                out_name = f"{item['stem']}_b{item['box_idx']:02d}.jpg"
                out_path = split_dir / yolo_id_to_folder[cid] / out_name
                crop.save(out_path, format="JPEG", quality=92)
                counts[cid] += 1

    return counts


def build_split_stats(
    counters: dict[str, int],
    counts: dict[int, int],
    names: dict[int, str],
) -> dict:
    nonzero_counts = [c for c in counts.values() if c > 0]
    min_c = min(nonzero_counts) if nonzero_counts else 0
    max_c = max(nonzero_counts) if nonzero_counts else 0
    imbalance = round(max_c / min_c, 4) if min_c > 0 else 0.0

    per_class_counts = {
        names[cid]: counts[cid] for cid in sorted(names.keys())
    }
    return {
        "raw_boxes": counters["raw_boxes"],
        "dropped_tiny": counters["dropped_tiny"],
        "dropped_huge": counters["dropped_huge"],
        "dropped_invalid": counters["dropped_invalid"],
        "kept_crops": sum(counts.values()),
        "num_classes_present": len(nonzero_counts),
        "min_per_class": min_c,
        "max_per_class": max_c,
        "imbalance_ratio": imbalance,
        "per_class_counts": per_class_counts,
    }


def build_crop_dataset(
    dataset_dir: Path,
    output_dir: Path,
    max_per_class: int = 250,
    img_size: int = 224,
    pad_frac: float = 0.10,
    min_area: float = 0.002,
    max_area: float = 0.85,
    seed: int = 42,
) -> dict:
    validate_output_dir(dataset_dir, output_dir)
    nc, names = load_dataset_yaml(dataset_dir)

    yolo_id_to_folder = {cid: sanitize_class_folder(cid, names[cid]) for cid in range(nc)}
    if len(set(yolo_id_to_folder.values())) != nc:
        raise ValueError("Sanitized class folder names collided!")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_map = {
        "nc": nc,
        "yolo_id_to_name": {str(cid): names[cid] for cid in range(nc)},
        "name_to_yolo_id": {names[cid]: cid for cid in range(nc)},
        "yolo_id_to_folder": {str(cid): yolo_id_to_folder[cid] for cid in range(nc)},
        "folder_to_yolo_id": {yolo_id_to_folder[cid]: cid for cid in range(nc)},
    }
    with (output_dir / "class_map.json").open("w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)

    stats: dict[str, dict] = {
        "config": {
            "dataset_dir": str(dataset_dir),
            "input_dir": str(dataset_dir),
            "output_dir": str(output_dir),
            "max_per_class": max_per_class,
            "img_size": img_size,
            "pad_frac": pad_frac,
            "min_area": min_area,
            "max_area": max_area,
            "seed": seed,
        },
        "splits": {},
    }

    for split in ("train", "val", "test"):
        candidates, counters = collect_split_candidates(
            dataset_dir=dataset_dir,
            split=split,
            nc=nc,
            pad_frac=pad_frac,
            min_area=min_area,
            max_area=max_area,
        )
        selected = select_candidates(
            candidates_by_cid=candidates,
            split=split,
            nc=nc,
            max_per_class=max_per_class,
            seed=seed,
        )
        counts = write_split_crops(
            output_dir=output_dir,
            split=split,
            nc=nc,
            yolo_id_to_folder=yolo_id_to_folder,
            selected_by_cid=selected,
            img_size=img_size,
        )
        split_stats = build_split_stats(counters, counts, names)
        stats["splits"][split] = split_stats
        print(
            f"[{split}] raw={split_stats['raw_boxes']} "
            f"tiny={split_stats['dropped_tiny']} huge={split_stats['dropped_huge']} "
            f"kept={split_stats['kept_crops']} classes={split_stats['num_classes_present']}/{nc} "
            f"min={split_stats['min_per_class']} max={split_stats['max_per_class']} "
            f"ratio={split_stats['imbalance_ratio']}"
        )

    with (output_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build balanced 224x224 Stage-2 dish crop dataset from YOLO Version6 Used Data."
    )
    parser.add_argument(
        "--dataset-dir",
        "--input-dir",
        dest="dataset_dir",
        type=Path,
        default=Path("Food_Detection/DataSet/Version6 Used Data"),
        help="Input YOLO dataset directory (default: Food_Detection/DataSet/Version6 Used Data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Food_Detection/DataSet/Version6 Crop Classifier Data"),
        help="Output crop ImageFolder directory (default: Food_Detection/DataSet/Version6 Crop Classifier Data)",
    )
    parser.add_argument("--max-per-class", type=int, default=250)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--pad-frac", type=float, default=0.10)
    parser.add_argument("--min-area", type=float, default=0.002)
    parser.add_argument("--max-area", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build_crop_dataset(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            max_per_class=args.max_per_class,
            img_size=args.img_size,
            pad_frac=args.pad_frac,
            min_area=args.min_area,
            max_area=args.max_area,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
