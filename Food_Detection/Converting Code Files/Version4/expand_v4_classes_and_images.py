"""
Version 4 Class & Image Expander
1. Adds 8 new classes to Version 4 Food Detection (198..205 -> 206 classes):
   Appalam, Beetroot poriyal, Carrot poriyal, Beans poriyal, Cabbage poriyal,
   Coconut chutney, Tomato chutney, Mint chutney.
2. Downloads real internet images via Bing for the 8 new classes AND the key
   confusion pairs (Poori, Kootu, Avial, Idiyappam, Payasam, Dal, Chapati, Naan).
3. Computes tight bounding boxes using MobileSAM center-region mask (fallback 0.86)
   and splits 80/10/10 into Version4 Used Data (never touches Version 3).
"""

import os
import json
import time
import socket
import shutil
import random
import hashlib
socket.setdefaulttimeout(5)
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import yaml
import cv2
import numpy as np
from PIL import Image
from bing_image_downloader import downloader
from ultralytics import SAM

THIS_DIR = Path(__file__).resolve().parent
FD_ROOT = THIS_DIR.parents[1]
V4_DIR = FD_ROOT / "DataSet" / "Version4 Used Data"
RAW_V4_DIR = FD_ROOT / "DataSet" / "RawData" / "Version4_Downloads"
TMP_DIR = RAW_V4_DIR / "_tmp"

NEW_CLASSES = [
    "Appalam",
    "Beetroot poriyal",
    "Carrot poriyal",
    "Beans poriyal",
    "Cabbage poriyal",
    "Coconut chutney",
    "Tomato chutney",
    "Mint chutney",
]

CLASS_QUERIES = {
    "Appalam": (["south indian appalam pappadam", "fried papadum indian crispy", "urad dal papad fried"], 55),
    "Beetroot poriyal": (["beetroot poriyal south indian", "beetroot stir fry coconut", "beetroot thoran kerala"], 50),
    "Carrot poriyal": (["carrot poriyal south indian", "carrot stir fry coconut", "carrot thoran kerala"], 50),
    "Beans poriyal": (["beans poriyal south indian", "green beans poriyal tamil", "beans thoran kerala"], 50),
    "Cabbage poriyal": (["cabbage poriyal south indian", "cabbage thoran kerala", "cabbage stir fry indian"], 50),
    "Coconut chutney": (["south indian coconut chutney bowl", "white thengai chutney", "coconut chutney idli dosa"], 50),
    "Tomato chutney": (["south indian tomato kara chutney", "red tomato chutney dosa", "onion tomato chutney tamil"], 50),
    "Mint chutney": (["green mint pudina chutney bowl", "coriander mint chutney indian", "pudina chutney restaurant"], 50),
    "Poori": (["indian poori puffed fried bread", "poori masala indian breakfast"], 45),
    "Kootu": (["south indian kootu bowl", "chow chow kootu tamil", "vegetable kootu dal"], 45),
    "Avial": (["kerala avial south indian", "avial curry sadya", "mixed veg avial coconut"], 45),
    "Idiyappam": (["idiyappam string hoppers south indian", "idiyappam coconut milk"], 45),
    "Payasam": (["semiya payasam bowl south indian", "vermicelli payasam kheer"], 45),
    "Dal": (["indian dal tadka fry bowl", "yellow dal tarka indian"], 45),
    "Chapati": (["indian chapati roti flatbread", "soft wheat chapati plate"], 45),
    "Naan": (["indian butter garlic naan tandoori", "tandoori naan flatbread"], 45),
}


def is_valid_image(img_path: Path, min_size=200):
    try:
        if img_path.stat().st_size < 6000:
            return False
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            w, h = im.size
            if w < min_size or h < min_size:
                return False
            if max(w / h, h / w) > 2.5:
                return False
        return True
    except Exception:
        return False


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def get_tight_center_box(sam_model, img_path: Path):
    """Uses MobileSAM center-point prompt to get a tight dish box, with safe fallback."""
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
                x1, x2 = xs.min(), xs.max()
                y1, y2 = ys.min(), ys.max()
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                if 0.20 <= bw <= 0.96 and 0.20 <= bh <= 0.96:
                    xc = ((x1 + x2) / 2.0) / W
                    yc = ((y1 + y2) / 2.0) / H
                    return xc, yc, bw, bh
    except Exception:
        pass
    return 0.5, 0.5, 0.86, 0.86


def main():
    yaml_path = V4_DIR / "dataset.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        v4_cfg = yaml.safe_load(f)

    names = v4_cfg["names"]
    name_to_id = {v: int(k) for k, v in names.items()}
    for nc_name in NEW_CLASSES:
        if nc_name not in name_to_id:
            nid = len(name_to_id)
            name_to_id[nc_name] = nid
            names[nid] = nc_name

    v4_cfg["nc"] = len(names)
    v4_cfg["names"] = names
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(v4_cfg, f, sort_keys=False, allow_unicode=True)

    # Update v4_class_mapping.json if present
    map_p = V4_DIR / "v4_class_mapping.json"
    if map_p.exists():
        with open(map_p, "r", encoding="utf-8") as f:
            mp = json.load(f)
        mp["v4_nc"] = len(names)
        mp["v4_names"] = names
        with open(map_p, "w", encoding="utf-8") as f:
            json.dump(mp, f, indent=2)

    RAW_V4_DIR.mkdir(parents=True, exist_ok=True)
    sam_path = FD_ROOT.parent / "mobile_sam.pt"
    sam_model = SAM(str(sam_path))

    def download_one_class(cls_name, queries, target_n):
        cls_raw_dir = RAW_V4_DIR / cls_name.lower().replace(" ", "_")
        cls_raw_dir.mkdir(parents=True, exist_ok=True)
        existing = [p for p in cls_raw_dir.glob("*.jpg") if is_valid_image(p)]
        local_hashes = {file_md5(p) for p in existing}
        cls_tmp = TMP_DIR / cls_name.lower().replace(" ", "_")

        for q in queries:
            if len(existing) >= target_n:
                break
            if cls_tmp.exists():
                shutil.rmtree(cls_tmp, ignore_errors=True)
            cls_tmp.mkdir(parents=True, exist_ok=True)
            try:
                downloader.download(
                    q,
                    limit=max(25, target_n - len(existing) + 10),
                    output_dir=str(cls_tmp),
                    adult_filter_off=False,
                    force_replace=False,
                    timeout=6,
                    verbose=False,
                )
            except Exception as e:
                print(f"  Download warning ({q}): {e}")
                continue
            for img_f in cls_tmp.rglob("*"):
                if not img_f.is_file() or not is_valid_image(img_f):
                    continue
                h = file_md5(img_f)
                if h in local_hashes:
                    continue
                local_hashes.add(h)
                dst_f = cls_raw_dir / f"v4_web_{cls_name.lower().replace(' ', '_')}_{len(existing)+1:03d}.jpg"
                with Image.open(img_f) as im:
                    im.convert("RGB").save(dst_f, "JPEG", quality=92)
                existing.append(dst_f)
                if len(existing) >= target_n:
                    break
        if cls_tmp.exists():
            shutil.rmtree(cls_tmp, ignore_errors=True)
        return cls_name, len(existing)

    # Parallel downloads across 4 workers with 5s socket timeout
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_one_class, cn, qs, tn) for cn, (qs, tn) in CLASS_QUERIES.items()]
        for fut in as_completed(futs):
            cn, cnt = fut.result()
            print(f"Downloaded {cn}: {cnt} valid images")

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    random.seed(42)
    total_added = 0
    for cls_name in CLASS_QUERIES:
        cid = name_to_id[cls_name]
        cls_raw_dir = RAW_V4_DIR / cls_name.lower().replace(" ", "_")
        imgs = sorted(cls_raw_dir.glob("*.jpg"))
        random.shuffle(imgs)
        n = len(imgs)
        n_tr = int(n * 0.80)
        n_va = int(n * 0.10)
        splits = {
            "train": imgs[:n_tr],
            "val": imgs[n_tr:n_tr + n_va],
            "test": imgs[n_tr + n_va:],
        }

        added_cls = 0
        for sp, sp_imgs in splits.items():
            img_out = V4_DIR / "images" / sp
            lbl_out = V4_DIR / "labels" / sp
            for img_p in sp_imgs:
                stem = img_p.stem
                dst_img = img_out / f"{stem}.jpg"
                dst_lbl = lbl_out / f"{stem}.txt"
                if dst_img.exists():
                    continue
                xc, yc, bw, bh = get_tight_center_box(sam_model, img_p)
                shutil.copy2(img_p, dst_img)
                with open(dst_lbl, "w", encoding="utf-8") as lf:
                    lf.write(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                added_cls += 1
        total_added += added_cls
        print(f"Class {cid:3d} ({cls_name:18s}): raw={n}, added_to_V4={added_cls}")

    print(f"\nDone! Total new real web images added to Version 4: {total_added}, total nc={len(names)}")


if __name__ == "__main__":
    main()

