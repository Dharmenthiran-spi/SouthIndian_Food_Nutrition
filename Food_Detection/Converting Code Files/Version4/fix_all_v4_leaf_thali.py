"""
Fixes Version 4 leaf & thali annotations across all splits (train, val, test):
1. Removes non-meal infographic/banner images (v3_bananaleaf_0239, v3_bananaleaf_0240).
2. Applies exact visually-verified fixes for:
   - val/v3_bananaleaf_0230 (14 dishes)
   - val/v3_bananaleaf_0250 (Payasam & Chutney fixes)
   - test/v3_bananaleaf_0219 (7 dishes)
   - test/v3_bananaleaf_0237 (17 dishes)
   - train/v3_bananaleaf_0737 (10 dishes)
   - train/v3_bananaleaf_0220 (6 dishes)
3. Runs a numbered-box visual audit + missing-dish pass on all remaining base
   leaf/thali images so mislabeled existing boxes (e.g. Dal vs Payasam, Kurma vs
   Tomato chutney, Chutney vs Rasam) are corrected and missed dishes are added.
"""

import os
import io
import json
import time
import base64
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import yaml
import requests
from PIL import Image, ImageDraw, ImageFont

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = THIS_DIR.parents[1] / "DataSet" / "Version4 Used Data"
YAML_PATH = V4_DIR / "dataset.yaml"
DONE_LOG = THIS_DIR / "_v4_leaf_thali_audit_done.txt"

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODELS = ["gemini-3.1-flash-lite", "gemini-2.5-flash"]

MEAL_CLASS_NAMES = [
    "Idli", "Dosa", "Masala dosa", "Ragi dosa", "Pongal", "Upma", "Appam", "Puttu",
    "Idiyappam", "Adai", "Chapati", "Parotta", "Rice", "Lemon rice", "Curd rice",
    "Tomato rice", "Sambar rice", "Rasam rice", "Pulao", "Kichadi", "Sambar",
    "Rasam", "Dal", "Kootu", "Poriyal", "Avial", "Kurma", "Paneer butter masala",
    "Palak paneer", "Chana masala", "Rajma", "Vegetable curry", "Mushroom curry",
    "Vegetable pulao", "Vegetable fried rice", "Mixed vegetable salad", "Mixed sprouts",
    "Boiled chickpeas", "Sundal", "Chicken curry", "Chicken 65", "Chicken fry",
    "Chicken biryani", "Tandoori chicken", "Chicken tikka", "Chicken kebab",
    "Mutton curry", "Mutton biryani", "Fish curry", "Fish fry", "Grilled fish",
    "Prawn masala", "Prawn fry", "Crab curry", "Egg boiled", "Egg omelette",
    "Egg bhurji", "Egg dosa", "Onion", "Tomato", "Potato", "Brinjal", "Banana",
    "Curd", "Butter", "Ghee", "Samosa", "Vada", "Bajji", "Bonda", "Murukku",
    "Payasam", "Halwa", "Laddu", "Gulab jamun", "Rasgulla", "Kheer", "Poori",
    "Chutney", "Naan", "Appalam", "Beetroot poriyal", "Carrot poriyal",
    "Coconut chutney", "Tomato chutney", "Mint chutney", "Cutlet", "Poha",
]

PROTECTED_STEMS = {
    "v3_bananaleaf_0213",
    "v3_bananaleaf_0358",
    "v3_bananaleaf_0230",
    "v3_bananaleaf_0250",
    "v3_bananaleaf_0219",
    "v3_bananaleaf_0237",
    "v3_bananaleaf_0737",
    "v3_bananaleaf_0220",
}


def to_yolo(name, ymin, xmin, ymax, xmax, name_to_id):
    cid = name_to_id[name]
    xc = max(0.0, min(1.0, (xmin + xmax) / 2000.0))
    yc = max(0.0, min(1.0, (ymin + ymax) / 2000.0))
    bw = max(0.01, min(1.0, (xmax - xmin) / 1000.0))
    bh = max(0.01, min(1.0, (ymax - ymin) / 1000.0))
    return cid, xc, yc, bw, bh


def write_yolo(lbl_path: Path, rows):
    lbl_path.write_text(
        "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows) + "\n",
        encoding="utf-8",
    )


def remove_non_meals():
    removed = 0
    for split, stem in [("train", "v3_bananaleaf_0239"), ("test", "v3_bananaleaf_0240")]:
        for sub, ext in [("images", ".jpg"), ("labels", ".txt")]:
            p = V4_DIR / sub / split / f"{stem}{ext}"
            if p.exists():
                p.unlink()
                removed += 1
    print(f"Removed non-meal banner/infographic files: {removed}")


def apply_verified_fixes(name_to_id):
    fixes = {
        ("val", "v3_bananaleaf_0230"): [
            ("Payasam", 160, 160, 300, 258),
            ("Curd", 199, 253, 341, 344),
            ("Chana masala", 261, 341, 405, 437),
            ("Poriyal", 325, 427, 469, 521),
            ("Sambar", 386, 513, 534, 608),
            ("Laddu", 336, 175, 429, 236),
            ("Poriyal", 366, 234, 509, 326),
            ("Vegetable curry", 433, 318, 577, 412),
            ("Poriyal", 498, 404, 643, 500),
            ("Poriyal", 573, 488, 718, 583),
            ("Rice", 459, 575, 659, 756),
            ("Coconut chutney", 662, 578, 738, 631),
            ("Poori", 637, 642, 813, 773),
            ("Appalam", 575, 735, 825, 895),
        ],
        ("val", "v3_bananaleaf_0250"): [
            ("Payasam", 46, 47, 307, 279),
            ("Chutney", 327, 281, 414, 363),
            ("Vada", 291, 355, 396, 452),
            ("Avial", 210, 459, 381, 580),
            ("Poriyal", 124, 572, 313, 725),
            ("Poriyal", 220, 703, 398, 882),
            ("Chutney", 583, 78, 667, 152),
            ("Chutney", 525, 131, 598, 211),
            ("Poriyal", 548, 192, 651, 306),
            ("Bajji", 419, 173, 528, 294),
            ("Vada", 464, 316, 581, 388),
            ("Kootu", 381, 405, 535, 543),
            ("Poriyal", 322, 567, 473, 704),
            ("Appalam", 582, 165, 984, 476),
            ("Sambar rice", 483, 415, 854, 792),
            ("Rasam", 474, 822, 660, 983),
        ],
        ("test", "v3_bananaleaf_0219"): [
            ("Vegetable curry", 173, 0, 369, 232),
            ("Tomato chutney", 117, 275, 279, 571),
            ("Mixed vegetable salad", 171, 456, 307, 738),
            ("Poriyal", 97, 611, 236, 907),
            ("Rice", 333, 51, 868, 954),
            ("Dal", 372, 58, 641, 469),
            ("Chicken curry", 376, 389, 636, 860),
        ],
        ("test", "v3_bananaleaf_0237"): [
            ("Fish curry", 269, 110, 548, 299),
            ("Kootu", 210, 277, 361, 384),
            ("Poriyal", 172, 388, 323, 497),
            ("Sambar", 157, 505, 310, 617),
            ("Poriyal", 124, 620, 275, 725),
            ("Poriyal", 112, 728, 263, 833),
            ("Rasam", 351, 316, 505, 427),
            ("Kurma", 312, 444, 466, 557),
            ("Mutton curry", 287, 585, 455, 713),
            ("Chicken curry", 275, 722, 448, 853),
            ("Curd", 554, 85, 709, 189),
            ("Poriyal", 562, 205, 752, 335),
            ("Rice", 501, 345, 866, 594),
            ("Fish fry", 682, 610, 898, 749),
            ("Appalam", 469, 681, 689, 855),
            ("Rasam", 662, 790, 780, 872),
            ("Payasam", 787, 759, 910, 842),
        ],
        ("train", "v3_bananaleaf_0737"): [
            ("Upma", 5, 58, 285, 265),
            ("Halwa", 306, 0, 581, 180),
            ("Masala dosa", 0, 89, 838, 616),
            ("Dosa", 213, 350, 720, 667),
            ("Bonda", 0, 606, 86, 717),
            ("Bonda", 76, 681, 219, 783),
            ("Bonda", 81, 554, 211, 664),
            ("Bonda", 186, 614, 341, 731),
            ("Bonda", 216, 743, 372, 832),
            ("Bonda", 310, 656, 457, 768),
            ("Vada", 679, 257, 909, 586),
            ("Idli", 434, 535, 909, 818),
            ("Sambar", 0, 876, 392, 1000),
            ("Tomato chutney", 427, 888, 682, 1000),
            ("Coconut chutney", 690, 826, 909, 1000),
        ],
        ("train", "v3_bananaleaf_0220"): [
            ("Rice", 66, 17, 970, 900),
            ("Dal", 104, 1, 650, 501),
            ("Poriyal", 26, 360, 405, 884),
            ("Egg boiled", 325, 249, 574, 599),
            ("Egg boiled", 502, 109, 709, 452),
            ("Cutlet", 650, 274, 868, 598),
            ("Chicken curry", 326, 513, 817, 999),
        ],
    }
    for (split, stem), items in fixes.items():
        rows = [to_yolo(n, y1, x1, y2, x2, name_to_id) for n, y1, x1, y2, x2 in items]
        write_yolo(V4_DIR / "labels" / split / f"{stem}.txt", rows)
    print(f"Applied exact visual fixes to {len(fixes)} leaf images.")


def draw_numbered_boxes(img: Image.Image, rows, id_to_name):
    im = img.copy()
    im.thumbnail((1024, 1024))
    draw = ImageDraw.Draw(im)
    w, h = im.size
    try:
        font = ImageFont.truetype("arialbd.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    existing_desc = []
    for idx, (cid, xc, yc, bw, bh) in enumerate(rows):
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        draw.rectangle([x1, y1, x2, y2], outline="#00FF66", width=3)
        tag = f"[{idx}] {id_to_name[cid]}"
        draw.rectangle([x1, max(0, y1 - 18), x1 + len(tag) * 8 + 6, max(0, y1 - 18) + 18], fill="#00FF66")
        draw.text((x1 + 3, max(0, y1 - 17)), tag, fill="black", font=font)
        existing_desc.append(f"[{idx}]={id_to_name[cid]}")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8"), ", ".join(existing_desc)


def audit_one(img_path: Path, lbl_path: Path, name_to_id, id_to_name):
    if not lbl_path.exists():
        return 0, 0
    rows = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if len(p) == 5:
            rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    if not rows:
        return 0, 0

    with Image.open(img_path) as im:
        im = im.convert("RGB")
        b64, existing_desc = draw_numbered_boxes(im, rows, id_to_name)

    prompt = (
        f"You are auditing food detection boxes on a South Indian banana leaf / thali meal.\n"
        f"Current numbered boxes: {existing_desc}\n"
        f"Allowed class names: {', '.join(MEAL_CLASS_NAMES)}.\n"
        "Tasks:\n"
        "1) Return `relabel` as a dict of box index string -> corrected class name ONLY for boxes whose current label is clearly wrong "
        "(e.g. Payasam labeled Dal, Tomato chutney labeled Kurma, Rasam labeled Chutney, Appalam labeled Poori, Beetroot poriyal labeled Poriyal). Omit correct boxes.\n"
        "2) Return `add` as a list of {label, box_2d:[ymin,xmin,ymax,xmax]} (0-1000) ONLY for clearly visible, distinct dishes that have NO box yet.\n"
        'Return strict JSON: {"relabel": {"0": "Payasam"}, "add": [{"label": "Appalam", "box_2d": [500, 100, 800, 350]}]}.'
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }

    data = None
    for model in MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={API_KEY}"
        for attempt in range(2):
            try:
                r = requests.post(url, json=payload, timeout=45)
                if r.status_code == 200:
                    txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    data = json.loads(txt)
                    break
                elif r.status_code == 429:
                    time.sleep(2 * (attempt + 1))
                else:
                    break
            except Exception:
                time.sleep(1)
        if data is not None:
            break

    if not isinstance(data, dict):
        return 0, 0

    relabeled = 0
    added = 0
    relabel_map = data.get("relabel") or {}
    if isinstance(relabel_map, dict):
        for k, new_lbl in relabel_map.items():
            try:
                idx = int(k)
            except Exception:
                continue
            if 0 <= idx < len(rows) and new_lbl in name_to_id:
                old_c, xc, yc, bw, bh = rows[idx]
                new_c = name_to_id[new_lbl]
                if new_c != old_c:
                    rows[idx] = (new_c, xc, yc, bw, bh)
                    relabeled += 1

    add_list = data.get("add") or []
    if isinstance(add_list, list):
        for item in add_list:
            if not isinstance(item, dict):
                continue
            lbl = item.get("label")
            b = item.get("box_2d")
            if lbl not in name_to_id or not isinstance(b, list) or len(b) != 4:
                continue
            ymin, xmin, ymax, xmax = [float(v) for v in b]
            if xmax <= xmin or ymax <= ymin:
                continue
            nc, nxc, nyc, nbw, nbh = to_yolo(lbl, ymin, xmin, ymax, xmax, name_to_id)
            # Check IoU against existing boxes
            dup = False
            nx1, ny1, nx2, ny2 = nxc - nbw / 2, nyc - nbh / 2, nxc + nbw / 2, nyc + nbh / 2
            for _, xc, yc, bw, bh in rows:
                ox1, oy1, ox2, oy2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
                ix1, iy1, ix2, iy2 = max(nx1, ox1), max(ny1, oy1), min(nx2, ox2), min(ny2, oy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    union = nbw * nbh + bw * bh - inter
                    if union > 0 and inter / union > 0.35:
                        dup = True
                        break
            if not dup:
                rows.append((nc, nxc, nyc, nbw, nbh))
                added += 1

    if relabeled or added:
        write_yolo(lbl_path, rows)
    return relabeled, added


def main():
    with open(YAML_PATH, encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    id_to_name = {int(k): v for k, v in names.items()}
    name_to_id = {v: int(k) for k, v in names.items()}

    remove_non_meals()
    apply_verified_fixes(name_to_id)

    done = set()
    if DONE_LOG.exists():
        done = {line.strip() for line in DONE_LOG.read_text(encoding="utf-8").splitlines() if line.strip()}

    targets = []
    for split in ["val", "test", "train"]:
        for p in sorted((V4_DIR / "images" / split).iterdir()):
            fn = p.name.lower()
            if "v4_rot_" in fn:
                continue
            if "leaf" in fn or "thali" in fn:
                if p.stem in PROTECTED_STEMS:
                    continue
                key = f"{split}/{p.stem}"
                if key not in done:
                    targets.append((split, p, V4_DIR / "labels" / split / f"{p.stem}.txt", key))

    print(f"Auditing {len(targets)} remaining leaf/thali images...")
    lock = threading.Lock()
    tot_relabel, tot_add, processed = 0, 0, 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(audit_one, p, lbl, name_to_id, id_to_name): key for _, p, lbl, key in targets}
        for fut in as_completed(futs):
            key = futs[fut]
            rel, add = fut.result()
            with lock:
                tot_relabel += rel
                tot_add += add
                processed += 1
                with open(DONE_LOG, "a", encoding="utf-8") as df:
                    df.write(key + "\n")
                if processed % 50 == 0 or processed == len(targets):
                    print(f"Progress {processed}/{len(targets)} | relabeled={tot_relabel}, added={tot_add}")

    print(f"Audit complete! Total relabeled={tot_relabel}, added={tot_add}")


if __name__ == "__main__":
    main()

