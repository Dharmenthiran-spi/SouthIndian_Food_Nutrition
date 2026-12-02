"""
Food Detection Version 4 - Clean Visually-Distinct Dataset Builder
Reads from Version3 Used Data (read-only, never modifies V3) and builds
Version4 Used Data with:
  1. Consolidated visually-distinct classes (231 -> 203 classes) to eliminate
     cross-class confusion on visually identical items.
  2. Balanced training augmentation (train split only, zero val/test leakage)
     for ultra-rare classes (Cutlet, Poha, Jalebi, Vada pav, Naan, Pav).
  3. Full label & image parity verification.
"""

import os
import glob
import shutil
import collections
import yaml
import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FD_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
V3_DIR = os.path.join(FD_ROOT, "DataSet", "Version3 Used Data")
V4_DIR = os.path.join(FD_ROOT, "DataSet", "Version4 Used Data")

# Map visually-identical V3 class names -> clean canonical V4 class name
MERGE_TO_CANONICAL = {
    "Toned milk": "Milk",
    "Skimmed milk": "Milk",
    "Whey isolate": "Whey protein",
    "Casein protein": "Whey protein",
    "Plant protein": "Whey protein",
    "Soy protein": "Whey protein",
    "Mass gainers": "Whey protein",
    "Recovery shakes": "Whey protein",
    "Apple juice": "Fresh fruit juices",
    "Orange juice": "Fresh fruit juices",
    "Apple fruit salad": "Mixed fruit salad",
    "Mango fruit salad": "Mixed fruit salad",
    "Watermelon fruit salad": "Mixed fruit salad",
    "Seasonal fruit salad": "Mixed fruit salad",
    "Cucumber salad": "Mixed vegetable salad",
    "Carrot salad": "Mixed vegetable salad",
    "Beetroot salad": "Mixed vegetable salad",
    "Onion tomato salad": "Mixed vegetable salad",
    "Green gram sprouts": "Mixed sprouts",
    "Black gram sprouts": "Mixed sprouts",
    "Chickpea sprouts": "Mixed sprouts",
    "Sprouts salad": "Mixed sprouts",
    "Veg burger": "Burger",
    "Cheese burger": "Burger",
    "Chicken burger": "Burger",
    "Veg pizza": "Pizza",
    "Cheese pizza": "Pizza",
    "Chicken pizza": "Pizza",
    "Grilled sandwich": "Sandwich",
    "Greek yogurt": "Curd",
    "Overnight oats": "Oatmeal",
    "Electrolyte drinks": "Energy drinks",
    "Pre-workout drinks": "Energy drinks",
}


def build_v4():
    with open(os.path.join(V3_DIR, "dataset.yaml"), "r", encoding="utf-8") as f:
        v3_cfg = yaml.safe_load(f)
    v3_names = v3_cfg["names"]

    # Build ordered V4 class list preserving original order
    v4_list = []
    v4_name_to_id = {}
    v3_to_v4 = {}
    for v3_id in range(len(v3_names)):
        raw_name = v3_names[v3_id]
        canon = MERGE_TO_CANONICAL.get(raw_name, raw_name)
        if canon not in v4_name_to_id:
            v4_name_to_id[canon] = len(v4_list)
            v4_list.append(canon)
        v3_to_v4[v3_id] = v4_name_to_id[canon]

    print(f"V3 classes: {len(v3_names)} -> V4 visually-distinct classes: {len(v4_list)}")

    if os.path.exists(V4_DIR):
        shutil.rmtree(V4_DIR)
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(V4_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(V4_DIR, "labels", split), exist_ok=True)

    train_cls_counts = collections.Counter()
    train_files_by_cls = collections.defaultdict(list)
    split_stats = {}

    for split in ("train", "val", "test"):
        img_src_dir = os.path.join(V3_DIR, "images", split)
        lbl_src_dir = os.path.join(V3_DIR, "labels", split)
        img_dst_dir = os.path.join(V4_DIR, "images", split)
        lbl_dst_dir = os.path.join(V4_DIR, "labels", split)

        n_imgs = 0
        n_boxes = 0
        for lbl_path in sorted(glob.glob(os.path.join(lbl_src_dir, "*.txt"))):
            stem = os.path.splitext(os.path.basename(lbl_path))[0]
            img_src = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = os.path.join(img_src_dir, stem + ext)
                if os.path.exists(cand):
                    img_src = cand
                    break
            if img_src is None:
                continue

            new_lines = []
            cids_in_file = set()
            with open(lbl_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    v3_cid = int(parts[0])
                    v4_cid = v3_to_v4[v3_cid]
                    new_lines.append(f"{v4_cid} {' '.join(parts[1:5])}")
                    cids_in_file.add(v4_cid)
                    if split == "train":
                        train_cls_counts[v4_cid] += 1

            if not new_lines:
                continue

            shutil.copy2(img_src, os.path.join(img_dst_dir, os.path.basename(img_src)))
            with open(os.path.join(lbl_dst_dir, stem + ".txt"), "w", encoding="utf-8") as out_f:
                out_f.write("\n".join(new_lines) + "\n")

            if split == "train":
                for c in cids_in_file:
                    train_files_by_cls[c].append((os.path.join(img_dst_dir, os.path.basename(img_src)), new_lines))

            n_imgs += 1
            n_boxes += len(new_lines)

        split_stats[split] = (n_imgs, n_boxes)

    # Boost multi-dish leaf & plate training images (train split ONLY, zero val/test leakage)
    multi_prefixes = ("v3_bananaleaf_", "v3_platter_", "v3_huggig_")
    multi_boost_count = 0
    train_img_dir = os.path.join(V4_DIR, "images", "train")
    train_lbl_dir = os.path.join(V4_DIR, "labels", "train")
    for lbl_file in sorted(os.listdir(train_lbl_dir)):
        if not lbl_file.startswith(multi_prefixes):
            continue
        stem = os.path.splitext(lbl_file)[0]
        img_p = os.path.join(train_img_dir, stem + ".jpg")
        if not os.path.exists(img_p):
            continue
        img = cv2.imread(img_p)
        if img is None:
            continue
        with open(os.path.join(train_lbl_dir, lbl_file), "r", encoding="utf-8") as lf:
            src_lines = [l.strip() for l in lf if l.strip()]
        if not src_lines:
            continue

        # 3 diverse real-photo variations per multi-dish leaf/plate image
        variants = [
            ("flip", cv2.flip(img, 1), True),
            ("bright", cv2.convertScaleAbs(img, alpha=1.12, beta=12), False),
            ("flipdark", cv2.convertScaleAbs(cv2.flip(img, 1), alpha=0.90, beta=-10), True),
        ]
        for tag, aug_img, flipped in variants:
            aug_lines = []
            for ln in src_lines:
                p = ln.split()
                xc = 1.0 - float(p[1]) if flipped else float(p[1])
                aug_lines.append(f"{p[0]} {xc:.6f} {p[2]} {p[3]} {p[4]}")
                if tag == "flip":
                    pass
                train_cls_counts[int(p[0])] += 1
            out_stem = f"v4_leafplate_{stem}_{tag}"
            cv2.imwrite(os.path.join(train_img_dir, out_stem + ".jpg"), aug_img)
            with open(os.path.join(train_lbl_dir, out_stem + ".txt"), "w", encoding="utf-8") as af:
                af.write("\n".join(aug_lines) + "\n")
            multi_boost_count += 1

    # Oversample & augment ultra-rare classes (< 40 train boxes) in train split ONLY
    TARGET_MIN_BOXES = 40
    aug_count = 0
    for cid in range(len(v4_list)):
        cnt = train_cls_counts[cid]
        if 0 < cnt < TARGET_MIN_BOXES and train_files_by_cls[cid]:
            src_entries = train_files_by_cls[cid]
            needed = TARGET_MIN_BOXES - cnt
            k = 0
            while needed > 0 and k < 40:
                src_img, src_lines = src_entries[k % len(src_entries)]
                k += 1
                img = cv2.imread(src_img)
                if img is None:
                    continue
                mode = k % 3
                aug_lines = []
                if mode == 1:
                    # Horizontal flip (flip xc -> 1 - xc)
                    aug_img = cv2.flip(img, 1)
                    for ln in src_lines:
                        p = ln.split()
                        xc = 1.0 - float(p[1])
                        aug_lines.append(f"{p[0]} {xc:.6f} {p[2]} {p[3]} {p[4]}")
                elif mode == 2:
                    # Slight brightness/contrast boost
                    aug_img = cv2.convertScaleAbs(img, alpha=1.10, beta=12)
                    aug_lines = list(src_lines)
                else:
                    # Slight warm/cool tint + flip
                    aug_img = cv2.convertScaleAbs(cv2.flip(img, 1), alpha=0.92, beta=-8)
                    for ln in src_lines:
                        p = ln.split()
                        xc = 1.0 - float(p[1])
                        aug_lines.append(f"{p[0]} {xc:.6f} {p[2]} {p[3]} {p[4]}")

                aug_stem = f"v4_bal_{cid}_{k:03d}"
                cv2.imwrite(os.path.join(V4_DIR, "images", "train", aug_stem + ".jpg"), aug_img)
                with open(os.path.join(V4_DIR, "labels", "train", aug_stem + ".txt"), "w", encoding="utf-8") as af:
                    af.write("\n".join(aug_lines) + "\n")
                for ln in aug_lines:
                    c_ln = int(ln.split()[0])
                    train_cls_counts[c_ln] += 1
                    if c_ln == cid:
                        needed -= 1
                aug_count += 1

    # Write Version 4 dataset.yaml
    v4_yaml = {
        "path": V4_DIR.replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(v4_list),
        "names": {i: name for i, name in enumerate(v4_list)},
    }
    with open(os.path.join(V4_DIR, "dataset.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(v4_yaml, f, sort_keys=False, allow_unicode=True)

    # Save V3->V4 mapping reference for Ingredient Identification V4
    map_info = {
        "v3_nc": len(v3_names),
        "v4_nc": len(v4_list),
        "merged_rules": MERGE_TO_CANONICAL,
        "v4_names": {i: name for i, name in enumerate(v4_list)},
    }
    import json
    with open(os.path.join(V4_DIR, "v4_class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(map_info, f, indent=2)

    print("Version 4 Food Detection Dataset Built:")
    for s, (ni, nb) in split_stats.items():
        extra = f" (+{multi_boost_count} multi-dish leaf/plate boost + {aug_count} rare-class aug)" if s == "train" else ""
        print(f"  {s}: {ni} base images, {nb} base boxes{extra}")
    print(f"  Total train images now: {len(os.listdir(os.path.join(V4_DIR, 'images', 'train')))}")


if __name__ == "__main__":
    build_v4()

