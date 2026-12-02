"""
Adds 6 verified, clean classes to Version 4 Food Detection (198..203 -> 204 classes):
  198: Appalam          (from 32 visually-verified Wikimedia Commons photos)
  199: Beetroot poriyal (from local Version1 Used Data class 1)
  200: Carrot poriyal   (from local Version1 Used Data class 3)
  201: Coconut chutney  (from local Version1 Used Data class 27: Thengai chutney)
  202: Tomato chutney   (from local Version1 Used Data class 8: Kaara chutney)
  203: Mint chutney     (from local Version1 Used Data class 23: Puthina Chutney)
Never modifies Version 1 or Version 3.
"""

import os
import glob
import json
import random
import shutil
from pathlib import Path
import yaml
import cv2
import numpy as np
from ultralytics import SAM

THIS_DIR = Path(__file__).resolve().parent
FD_ROOT = THIS_DIR.parents[1]
V1_DIR = FD_ROOT / "DataSet" / "Version1 Used Data"
V4_DIR = FD_ROOT / "DataSet" / "Version4 Used Data"
RAW_APPALAM_DIR = FD_ROOT / "DataSet" / "RawData" / "Version4_Appalam"

VERIFIED_APPALAM_IDS = [
    3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20,
    22, 23, 24, 25, 32, 33, 34, 35, 41, 42, 43, 44, 46, 47, 48, 49
]

V1_IMPORT_MAP = {
    1: "Beetroot poriyal",
    3: "Carrot poriyal",
    27: "Coconut chutney",
    8: "Tomato chutney",
    23: "Mint chutney",
}


def get_tight_center_box(sam_model, img_path: Path):
    img = cv2.imread(str(img_path))
    if img is None:
        return 0.5, 0.5, 0.85, 0.85
    H, W = img.shape[:2]
    try:
        res = sam_model.predict(source=img, points=[[W // 2, H // 2]], labels=[1], verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            m = cv2.resize((res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(m > 0)
            if len(xs) > 0:
                x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                if 0.20 <= bw <= 0.96 and 0.20 <= bh <= 0.96:
                    return ((x1 + x2) / 2.0) / W, ((y1 + y2) / 2.0) / H, bw, bh
    except Exception:
        pass
    return 0.5, 0.5, 0.85, 0.85


def main():
    yaml_path = V4_DIR / "dataset.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        v4_cfg = yaml.safe_load(f)
    names = v4_cfg["names"]
    name_to_id = {v: int(k) for k, v in names.items()}

    for cname in ["Appalam", "Beetroot poriyal", "Carrot poriyal", "Coconut chutney", "Tomato chutney", "Mint chutney"]:
        if cname not in name_to_id:
            nid = len(name_to_id)
            name_to_id[cname] = nid
            names[nid] = cname

    v4_cfg["nc"] = len(names)
    v4_cfg["names"] = names
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(v4_cfg, f, sort_keys=False, allow_unicode=True)

    # 1. Remove unverified Appalam raw files so only verified ones remain
    keep_set = {f"appalam_{i:03d}.jpg" for i in VERIFIED_APPALAM_IDS}
    for p in list(RAW_APPALAM_DIR.glob("appalam_*.jpg")):
        if p.name not in keep_set:
            p.unlink()

    # 2. Add Appalam (80/10/10) with MobileSAM tight boxes + 1x flip aug in train
    sam_model = SAM(str(FD_ROOT.parent / "mobile_sam.pt"))
    app_imgs = sorted(RAW_APPALAM_DIR.glob("appalam_*.jpg"))
    random.seed(42)
    random.shuffle(app_imgs)
    n = len(app_imgs)
    n_tr, n_va = int(n * 0.80), int(n * 0.10)
    app_splits = {"train": app_imgs[:n_tr], "val": app_imgs[n_tr:n_tr + n_va], "test": app_imgs[n_tr + n_va:]}
    app_cid = name_to_id["Appalam"]

    app_counts = {}
    for sp, sp_imgs in app_splits.items():
        c = 0
        for p in sp_imgs:
            xc, yc, bw, bh = get_tight_center_box(sam_model, p)
            stem = f"v4_appalam_{p.stem}"
            shutil.copy2(p, V4_DIR / "images" / sp / f"{stem}.jpg")
            (V4_DIR / "labels" / sp / f"{stem}.txt").write_text(f"{app_cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
            c += 1
            if sp == "train":
                im = cv2.flip(cv2.imread(str(p)), 1)
                cv2.imwrite(str(V4_DIR / "images" / sp / f"{stem}_flip.jpg"), im)
                (V4_DIR / "labels" / sp / f"{stem}_flip.txt").write_text(f"{app_cid} {1.0 - xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
                c += 1
        app_counts[sp] = c
    print("Appalam added:", app_counts)

    # 3. Import the 5 local V1 Poriyal & Chutney classes directly into V4
    v1_counts = {name: 0 for name in V1_IMPORT_MAP.values()}
    for sp in ("train", "val", "test"):
        v1_lbl_dir = V1_DIR / "labels" / sp
        v1_img_dir = V1_DIR / "images" / sp
        for lp in sorted(v1_lbl_dir.glob("*.txt")):
            lines = [l.strip().split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
            matched = [(V1_IMPORT_MAP[int(p[0])], p[1:5]) for p in lines if int(p[0]) in V1_IMPORT_MAP]
            if not matched:
                continue
            stem = lp.stem
            img_src = next((v1_img_dir / f"{stem}{ext}" for ext in (".jpg", ".jpeg", ".png") if (v1_img_dir / f"{stem}{ext}").exists()), None)
            if img_src is None:
                continue
            out_stem = f"v4_v1imp_{stem}"
            shutil.copy2(img_src, V4_DIR / "images" / sp / f"{out_stem}{img_src.suffix}")
            out_lines = [f"{name_to_id[cname]} {' '.join(coords)}" for cname, coords in matched]
            (V4_DIR / "labels" / sp / f"{out_stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            for cname, _ in matched:
                v1_counts[cname] += 1

    print("Imported from V1:", v1_counts)
    print(f"Total V4 classes now: {len(names)}")


if __name__ == "__main__":
    main()

