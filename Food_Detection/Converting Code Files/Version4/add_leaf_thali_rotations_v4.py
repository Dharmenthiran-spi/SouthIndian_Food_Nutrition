"""
Clean, fast Version 4 multi-dish augmentation (train split ONLY):
- Removes any redundant v4_leafplate_* and v4_rot_* files first.
- For Banana Leaf (v3_bananaleaf_*): creates 2 combined angle+lighting variations
  (90 deg CW + bright, 270 deg CW + dim) -> 3 angles & 3 lightings total with original.
- For Thali / Plate (v3_platter_*, v3_huggig_*): NO 90/270 rotation; creates 2
  lighting/mirror variations (horizontal flip + bright, warm/dim) -> 3 views total.
Keeps train fast (~13k images instead of 17.3k) with zero val/test leakage.
"""

import glob
import os
from pathlib import Path
import cv2
import yaml

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = THIS_DIR.parents[1] / "DataSet" / "Version4 Used Data"
TRAIN_IMG = V4_DIR / "images" / "train"
TRAIN_LBL = V4_DIR / "labels" / "train"

LEAF_PREFIX = "v3_bananaleaf_"
PLATE_PREFIXES = ("v3_platter_", "v3_huggig_")


def rotate_box(xc, yc, w, h, rot_deg):
    if rot_deg == 90:
        return 1.0 - yc, xc, h, w
    if rot_deg == 270:
        return yc, 1.0 - xc, h, w
    return xc, yc, w, h


def main():
    # 1. Clean previous v4_leafplate_* and v4_rot_* so we don't duplicate counts
    removed = 0
    for folder in (TRAIN_IMG, TRAIN_LBL):
        for pref in ("v4_leafplate_*", "v4_rot_*"):
            for p in folder.glob(pref):
                p.unlink()
                removed += 1

    leaf_added = 0
    plate_added = 0

    for lp in sorted(TRAIN_LBL.glob("*.txt")):
        stem = lp.stem
        is_leaf = stem.startswith(LEAF_PREFIX)
        is_plate = stem.startswith(PLATE_PREFIXES)
        if not (is_leaf or is_plate):
            continue

        img_p = TRAIN_IMG / f"{stem}.jpg"
        if not img_p.exists():
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        lines = [l.strip().split() for l in lp.read_text(encoding="utf-8").splitlines() if len(l.strip().split()) >= 5]
        if not lines:
            continue

        if is_leaf:
            # 2 combined rotation + lighting variants (3 angles + 3 lightings total with original)
            specs = [
                ("r90_bright", cv2.convertScaleAbs(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), alpha=1.12, beta=12), 90, False),
                ("r270_dim", cv2.convertScaleAbs(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), alpha=0.88, beta=-10), 270, False),
            ]
        else:
            # Plates/Thalis: NO 90/270 rotation; 2 lighting + flip variations (3 views total)
            specs = [
                ("flip_bright", cv2.convertScaleAbs(cv2.flip(img, 1), alpha=1.12, beta=12), 0, True),
                ("dim", cv2.convertScaleAbs(img, alpha=0.88, beta=-10), 0, False),
            ]

        for tag, out_img, deg, flipped in specs:
            out_stem = f"v4_rot_{stem}_{tag}"
            r_lines = []
            for p in lines:
                cid = p[0]
                xc, yc, bw, bh = map(float, p[1:5])
                if deg:
                    xc, yc, bw, bh = rotate_box(xc, yc, bw, bh, deg)
                if flipped:
                    xc = 1.0 - xc
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                bw = min(max(bw, 1e-4), 1.0)
                bh = min(max(bh, 1e-4), 1.0)
                r_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            cv2.imwrite(str(TRAIN_IMG / f"{out_stem}.jpg"), out_img)
            (TRAIN_LBL / f"{out_stem}.txt").write_text("\n".join(r_lines) + "\n", encoding="utf-8")
            if is_leaf:
                leaf_added += 1
            else:
                plate_added += 1

    nc = yaml.safe_load((V4_DIR / "dataset.yaml").read_text(encoding="utf-8"))["nc"]
    imgs = {p.stem for p in TRAIN_IMG.iterdir() if p.is_file()}
    lbls = {p.stem for p in TRAIN_LBL.iterdir() if p.is_file()}
    print(f"Cleaned old aug files: {removed}")
    print(f"Added combined leaf (angle+lighting): {leaf_added}")
    print(f"Added combined plate/thali (lighting+flip, no 90/270 rot): {plate_added}")
    print(f"V4 train total now: imgs={len(imgs)}, lbls={len(lbls)}, diff={len(imgs ^ lbls)}, nc={nc}")


if __name__ == "__main__":
    main()
