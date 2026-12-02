"""
Upgrades Version 4 multi-dish labels:
1. Applies exact visually-verified fixes to v3_bananaleaf_0213 (11 items) and
   v3_bananaleaf_0358 (19 items, inverse-rotated to 0 deg base).
2. Re-runs Gemini Vision (gemini-3.1-flash-lite) with an exhaustive bowl-counting
   prompt on all val/test leaf+platter plates (193) and train plates with <= 4 boxes (89),
   adding any newly discovered bowls/dishes without touching Version 3.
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
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = THIS_DIR.parents[1] / "DataSet" / "Version4 Used Data"
YAML_PATH = V4_DIR / "dataset.yaml"

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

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
    "Coconut chutney", "Tomato chutney", "Mint chutney",
]


def inv_r270_box(xc, yc, w, h):
    # Inverse of rot270 (yc, 1-xc, h, w) is rot90 -> (1-yc, xc, h, w)
    return 1.0 - yc, xc, h, w


def apply_manual_fixes():
    # Fix v3_bananaleaf_0213 (train)
    p213 = V4_DIR / "labels" / "train" / "v3_bananaleaf_0213.txt"
    preds_213 = [
        (22, 0.2655, 0.2130, 0.1470, 0.1960),
        (21, 0.4330, 0.1600, 0.1460, 0.1960),
        (23, 0.6130, 0.1500, 0.1480, 0.1980),
        (144, 0.7705, 0.2000, 0.1490, 0.1960),
        (160, 0.2105, 0.4850, 0.1490, 0.1920),
        (198, 0.4625, 0.4680, 0.1570, 0.1720),
        (25, 0.6515, 0.4800, 0.1530, 0.1960),
        (188, 0.8420, 0.4780, 0.0850, 0.0950),
        (197, 0.2610, 0.7055, 0.2320, 0.3030),
        (17, 0.5250, 0.7680, 0.1750, 0.3140),
        (13, 0.6880, 0.7680, 0.1750, 0.3140),
    ]
    p213.write_text("\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in preds_213) + "\n", encoding="utf-8")

    # Fix v3_bananaleaf_0358 (train) using inverse of our verified 19-item r270 predictions
    p358 = V4_DIR / "labels" / "train" / "v3_bananaleaf_0358.txt"
    preds_358_r270 = [
        (102, 0.1625, 0.8285, 0.1150, 0.1810),
        (102, 0.2225, 0.0490, 0.1450, 0.0980),
        (102, 0.7375, 0.8925, 0.1550, 0.1350),
        (14, 0.3800, 0.8275, 0.1500, 0.1550),
        (21, 0.5310, 0.8380, 0.1420, 0.1400),
        (25, 0.2860, 0.7215, 0.1520, 0.1470),
        (27, 0.2100, 0.5720, 0.1400, 0.1400),
        (32, 0.1960, 0.4185, 0.1520, 0.1530),
        (48, 0.2850, 0.2550, 0.1600, 0.1600),
        (13, 0.4365, 0.1600, 0.1630, 0.1700),
        (197, 0.5700, 0.1875, 0.2160, 0.1950),
        (85, 0.7360, 0.2615, 0.1320, 0.1070),
        (51, 0.4560, 0.4615, 0.2480, 0.2130),
        (50, 0.4735, 0.7015, 0.1370, 0.1270),
        (200, 0.6435, 0.6165, 0.1630, 0.1570),
        (162, 0.7100, 0.4000, 0.1500, 0.1500),
        (23, 0.7850, 0.6650, 0.1340, 0.1260),
        (24, 0.7885, 0.5300, 0.1470, 0.1440),
        (32, 0.6660, 0.7760, 0.1400, 0.1400),
    ]
    base_lines = []
    for c, x, y, w, h in preds_358_r270:
        bx, by, bw, bh = inv_r270_box(x, y, w, h)
        base_lines.append(f"{c} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}")
    p358.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
    print("Applied verified fixes to v3_bananaleaf_0213 (11) & v3_bananaleaf_0358 (19).")


def iou(b1, b2):
    x1, y1 = max(b1[0] - b1[2]/2, b2[0] - b2[2]/2), max(b1[1] - b1[3]/2, b2[1] - b2[3]/2)
    x2, y2 = min(b1[0] + b1[2]/2, b2[0] + b2[2]/2), min(b1[1] + b1[3]/2, b2[1] + b2[3]/2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = b1[2]*b1[3] + b2[2]*b2[3] - inter
    return inter / u if u > 0 else 0.0


def encode_b64(p: Path):
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > 1024:
            s = 1024.0 / max(w, h)
            rgb = rgb.resize((int(w*s), int(h*s)), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def query_gemini(img_p: Path, menu: str, valid_ids: set):
    prompt = f"""Inspect EVERY SINGLE bowl, cup, rice mound, bread, fruit, sweet, and side dish in this Indian meal image. Do NOT skip any small bowl!
Return ONLY a JSON array of objects with "class_id" (int) and "box_2d" ([ymin, xmin, ymax, xmax] 0..1000).

Allowed class_ids:
{menu}

Disambiguation:
- Appalam (thin crispy papadum) vs Poori (puffed golden bread).
- Beetroot poriyal (pink/red) vs Carrot poriyal (orange) vs Poriyal (green/yellow veg).
- Coconut chutney (white) vs Tomato chutney (red/orange) vs Mint chutney (green) vs Curd (plain white yogurt) vs Payasam (sweet creamy dessert).
- Kurma (creamy spiced veg gravy) vs Sambar (orange-brown tamarind lentil) vs Dal (yellow lentil) vs Kootu (thick lentil+veg) vs Avial (thick white coconut veg).
- Do NOT label empty leaf, plate rim, or spoons."""
    b64 = encode_b64(img_p)
    headers = {"Content-Type": "application/json", "X-goog-api-key": API_KEY}
    payload = {"contents": [{"parts": [{"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1}}
    for m in MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=40)
            if r.status_code == 200:
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if txt.startswith("```"):
                    txt = txt.strip("`").replace("json", "", 1).strip()
                out = []
                for it in json.loads(txt):
                    cid = int(it["class_id"])
                    if cid not in valid_ids:
                        continue
                    y1, x1, y2, x2 = [max(0.0, min(float(v)/1000.0, 1.0)) for v in it["box_2d"]]
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 0.025 or bh < 0.025 or (bw > 0.94 and bh > 0.94):
                        continue
                    out.append((cid, (x1+x2)/2, (y1+y2)/2, bw, bh))
                return out
            elif r.status_code in (429, 503):
                time.sleep(2.0)
        except Exception:
            continue
    return []


def main():
    apply_manual_fixes()
    names = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))["names"]
    name_to_id = {v: int(k) for k, v in names.items()}
    menu = "\n".join(f"{name_to_id[n]}: {n}" for n in MEAL_CLASS_NAMES if n in name_to_id)
    valid_ids = {int(k) for k in names.keys()}

    targets = []
    for sp in ("val", "test", "train"):
        img_dir = V4_DIR / "images" / sp
        lbl_dir = V4_DIR / "labels" / sp
        for img_p in sorted(list(img_dir.glob("v3_bananaleaf_*.jpg")) + list(img_dir.glob("v3_platter_*.jpg"))):
            if img_p.stem in ("v3_bananaleaf_0213", "v3_bananaleaf_0358"):
                continue
            lp = lbl_dir / f"{img_p.stem}.txt"
            cur = [l.strip().split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
            if sp in ("val", "test") or len(cur) <= 4:
                targets.append((sp, img_p, lp, cur))

    print(f"Upgrading {len(targets)} plates (val+test + <=4-box train)...", flush=True)
    lock = threading.Lock()
    upgraded, added_boxes = 0, 0

    def work(item):
        nonlocal upgraded, added_boxes
        sp, img_p, lp, cur = item
        cur_boxes = [(int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])) for p in cur]
        new_boxes = query_gemini(img_p, menu, valid_ids)
        if not new_boxes:
            return
        # Add any newly discovered bowls/items that don't overlap existing boxes (IoU < 0.35),
        # or replace if cur had <= 3 boxes and new_boxes found >= 4
        if len(cur_boxes) <= 3 and len(new_boxes) >= 4:
            final_boxes = new_boxes
            diff = len(new_boxes) - len(cur_boxes)
        else:
            final_boxes = list(cur_boxes)
            diff = 0
            for nb in new_boxes:
                if not any(iou(nb[1:], cb[1:]) >= 0.35 for cb in cur_boxes):
                    final_boxes.append(nb)
                    diff += 1
        if diff > 0 or (len(cur_boxes) <= 3 and len(new_boxes) >= 4):
            lp.write_text("\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in final_boxes) + "\n", encoding="utf-8")
            with lock:
                upgraded += 1
                added_boxes += max(0, diff)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(work, it) for it in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if i % 50 == 0 or i == len(targets):
                print(f"  Progress: {i}/{len(targets)} | Upgraded plates: {upgraded} | Added missed boxes: {added_boxes}", flush=True)

    print(f"Upgrade complete! Upgraded {upgraded} plates, added {added_boxes} previously missed boxes.", flush=True)


if __name__ == "__main__":
    main()

