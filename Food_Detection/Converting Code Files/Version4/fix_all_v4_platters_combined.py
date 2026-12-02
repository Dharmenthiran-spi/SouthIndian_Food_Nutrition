"""
Fixes Version 4 thali/platter (v3_platter_*) and combined-dish (v3_huggig_*, etc.)
annotations across all splits (train, val, test):
1. Applies exact visually-verified fixes to the 5 reviewed thalis:
   - val/v3_platter_0003
   - val/v3_platter_0013
   - test/v3_platter_0001
   - test/v3_platter_0044
   - train/v3_platter_0002
2. Runs numbered-box visual audit + missing-dish detection across all remaining
   base `v3_platter_*` and `v3_huggig_*` (and any other >=2-box non-leaf base images)
   so mislabeled bowls/compartments are corrected and missed dishes are added.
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
DONE_LOG = THIS_DIR / "_v4_platter_combined_audit_done.txt"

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
    "v3_platter_0003",
    "v3_platter_0013",
    "v3_platter_0001",
    "v3_platter_0044",
    "v3_platter_0002",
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


def apply_verified_thali_fixes(name_to_id):
    fixes = {
        ("val", "v3_platter_0003"): [
            ("Dal", 254, 48, 439, 329),
            ("Chapati", 117, 330, 437, 782),
            ("Rice", 484, 96, 849, 476),
            ("Onion", 469, 495, 725, 686),
            ("Poriyal", 385, 684, 650, 946),
        ],
        ("val", "v3_platter_0013"): [
            ("Chicken curry", 203, 125, 349, 315),
            ("Paneer butter masala", 373, 99, 570, 340),
            ("Payasam", 585, 96, 783, 307),
            ("Chicken 65", 168, 326, 452, 687),
            ("Curd", 197, 701, 360, 913),
            ("Kurma", 381, 678, 574, 914),
            ("Dal", 590, 703, 786, 927),
            ("Parotta", 453, 344, 821, 646),
            ("Rice", 433, 313, 820, 698),
        ],
        ("test", "v3_platter_0001"): [
            ("Dal", 302, 134, 520, 355),
            ("Chana masala", 214, 348, 362, 558),
            ("Poriyal", 137, 518, 255, 689),
            ("Rice", 234, 598, 502, 899),
            ("Chapati", 328, 396, 654, 631),
            ("Mixed vegetable salad", 531, 249, 824, 512),
        ],
        ("test", "v3_platter_0044"): [
            ("Chapati", 117, 464, 434, 780),
            ("Rice", 275, 381, 531, 704),
            ("Appalam", 265, 675, 681, 956),
            ("Onion", 171, 260, 405, 459),
            ("Poriyal", 319, 155, 501, 353),
            ("Dal", 467, 178, 777, 442),
            ("Kurma", 527, 431, 825, 697),
        ],
        ("train", "v3_platter_0002"): [
            ("Onion", 172, 232, 331, 378),
            ("Chapati", 124, 326, 466, 630),
            ("Vegetable pulao", 198, 616, 439, 879),
            ("Vegetable curry", 303, 81, 567, 347),
            ("Vegetable curry", 462, 229, 862, 646),
            ("Dal", 441, 636, 730, 913),
        ],
    }
    for (split, stem), items in fixes.items():
        rows = [to_yolo(n, y1, x1, y2, x2, name_to_id) for n, y1, x1, y2, x2 in items]
        write_yolo(V4_DIR / "labels" / split / f"{stem}.txt", rows)
    print(f"Applied exact visual fixes to {len(fixes)} reviewed thali images.", flush=True)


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
    rows = []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            p = line.strip().split()
            if len(p) == 5:
                rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))

    with Image.open(img_path) as im:
        im = im.convert("RGB")
        b64, existing_desc = draw_numbered_boxes(im, rows, id_to_name)

    prompt = (
        f"You are auditing food detection boxes on an Indian thali / platter / combined meal.\n"
        f"Current numbered boxes: {existing_desc if existing_desc else 'NONE'}\n"
        f"Allowed class names: {', '.join(MEAL_CLASS_NAMES)}.\n"
        "Tasks:\n"
        "1) Return `relabel` as a dict of box index string -> corrected class name ONLY for boxes whose current label is clearly wrong "
        "(e.g. yellow Dal labeled Chutney, Paneer butter masala labeled Vegetable curry, Chapati labeled Naan or vice versa, Payasam labeled Dal, Rasam labeled Chutney). Omit correct boxes.\n"
        "2) Return `add` as a list of {label, box_2d:[ymin,xmin,ymax,xmax]} (0-1000) ONLY for clearly visible, distinct food items/bowls/compartments that have NO box yet.\n"
        'Return strict JSON: {"relabel": {"0": "Dal"}, "add": [{"label": "Chana masala", "box_2d": [210, 350, 360, 560]}]}.'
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

    apply_verified_thali_fixes(name_to_id)

    done = set()
    if DONE_LOG.exists():
        done = {line.strip() for line in DONE_LOG.read_text(encoding="utf-8").splitlines() if line.strip()}

    targets = []
    for split in ["val", "test", "train"]:
        for p in sorted((V4_DIR / "images" / split).iterdir()):
            fn = p.name.lower()
            if "v4_rot_" in fn or "bananaleaf" in fn:
                continue
            if p.stem in PROTECTED_STEMS:
                continue
            lbl = V4_DIR / "labels" / split / f"{p.stem}.txt"
            is_combined = fn.startswith("v3_platter_") or fn.startswith("v3_huggig_")
            if not is_combined and lbl.exists():
                n_boxes = sum(1 for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip())
                if n_boxes >= 2 and (fn.startswith("v4_bal_") or fn.startswith("v4_v1imp_")):
                    is_combined = True
            if is_combined:
                key = f"{split}/{p.stem}"
                if key not in done:
                    targets.append((split, p, lbl, key))

    print(f"Auditing {len(targets)} platter/combined-dish images...", flush=True)
    lock = threading.Lock()
    tot_relabel, tot_add, processed = 0, 0, 0
    with ThreadPoolExecutor(max_workers=8) as ex:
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
                    print(f"Progress {processed}/{len(targets)} | relabeled={tot_relabel}, added={tot_add}", flush=True)

    print(f"Platter/combined audit complete! Total relabeled={tot_relabel}, added={tot_add}", flush=True)


if __name__ == "__main__":
    main()

