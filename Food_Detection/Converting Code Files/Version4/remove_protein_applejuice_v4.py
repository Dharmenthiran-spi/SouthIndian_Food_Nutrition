"""
Removes the Protein Powder class (Whey protein, ID 185 in V4) and all its images/boxes,
plus all Apple juice images (v2_apple_juice_*) from Food_Detection/DataSet/Version4 Used Data.
Re-indexes remaining classes cleanly (204 -> 203, IDs 0..202) with zero gaps.
"""

import os
import glob
import yaml
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = THIS_DIR.parents[1] / "DataSet" / "Version4 Used Data"


def main():
    yaml_path = V4_DIR / "dataset.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    old_names = cfg["names"]

    remove_cid = next((int(k) for k, v in old_names.items() if v == "Whey protein"), None)
    assert remove_cid is not None, "Whey protein not found in V4 dataset.yaml"

    # Build contiguous new IDs (204 -> 203)
    new_names = {}
    old_to_new = {}
    idx = 0
    for k in sorted(old_names.keys(), key=int):
        ki = int(k)
        if ki == remove_cid:
            continue
        new_names[idx] = old_names[k]
        old_to_new[ki] = idx
        idx += 1

    removed_files = 0
    removed_boxes = 0

    for split in ("train", "val", "test"):
        img_dir = V4_DIR / "images" / split
        lbl_dir = V4_DIR / "labels" / split

        # 1. Remove v2_apple_juice_* images & labels
        for img_p in list(img_dir.glob("v2_apple_juice_*")):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            img_p.unlink(missing_ok=True)
            lbl_p.unlink(missing_ok=True)
            removed_files += 1

        # 2. Filter out remove_cid boxes & remap remaining class IDs
        for lbl_p in sorted(lbl_dir.glob("*.txt")):
            lines = [l.strip().split() for l in lbl_p.read_text(encoding="utf-8").splitlines() if len(l.strip().split()) >= 5]
            kept = []
            for p in lines:
                old_c = int(p[0])
                if old_c == remove_cid:
                    removed_boxes += 1
                    continue
                kept.append(f"{old_to_new[old_c]} {' '.join(p[1:5])}")

            if not kept:
                # Remove image + empty label file
                lbl_p.unlink(missing_ok=True)
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    cand = img_dir / f"{lbl_p.stem}{ext}"
                    if cand.exists():
                        cand.unlink()
                        break
                removed_files += 1
            else:
                lbl_p.write_text("\n".join(kept) + "\n", encoding="utf-8")

    cfg["nc"] = len(new_names)
    cfg["names"] = new_names
    yaml_path.write_text(yaml.dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(f"Removed files: {removed_files}, removed Whey protein boxes: {removed_boxes}")
    print(f"New V4 nc: {cfg['nc']}")
    for split in ("train", "val", "test"):
        imgs = {p.stem for p in (V4_DIR / "images" / split).iterdir() if p.is_file()}
        lbls = {p.stem for p in (V4_DIR / "labels" / split).iterdir() if p.is_file()}
        print(f"  {split}: imgs={len(imgs)}, lbls={len(lbls)}, diff={len(imgs ^ lbls)}")


if __name__ == "__main__":
    main()

