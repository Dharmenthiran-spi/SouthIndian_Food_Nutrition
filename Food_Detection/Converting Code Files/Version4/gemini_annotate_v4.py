"""
Food Detection Version 4 - Gemini Vision Precision Multi-Dish Re-Annotator
Re-annotates all Banana Leaf (v3_bananaleaf_*) and Assorted Platter (v3_platter_*)
images in Version4 Used Data using Gemini Vision with all 203 V4 classes
(including Appalam, Beetroot/Carrot poriyal, Coconut/Tomato/Mint chutney).
Never modifies Version 3.
"""

import os
import io
import json
import time
import base64
import yaml
import requests
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[3]
V4_USED_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version4 Used Data"
YAML_PATH = V4_USED_DIR / "dataset.yaml"

MODELS_CASCADE = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]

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


def load_class_menu():
    names = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))["names"]
    name_to_id = {v: int(k) for k, v in names.items()}
    menu_lines = [f"{name_to_id[n]}: {n}" for n in MEAL_CLASS_NAMES if n in name_to_id]
    return "\n".join(menu_lines), names


def encode_image_b64(img_path: Path, max_side=1024) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def annotate_with_gemini(api_key: str, img_path: Path, class_menu: str, valid_ids: set):
    prompt = f"""Detect EVERY visible food dish, rice mound, curry bowl, chutney, bread, sweet, or side item in this Indian meal image.
Return ONLY a JSON array of objects, each with:
- "class_id": integer from the allowed list below
- "box_2d": [ymin, xmin, ymax, xmax] normalized from 0 to 1000

Allowed class_ids:
{class_menu}

Important Disambiguation Rules:
- Appalam vs Poori: Appalam is thin crispy fried/roasted papadum (often flat/crinkled/white-pale); Poori is thick puffed golden wheat bread.
- Poriyal types: Use Beetroot poriyal (bright pink/red) or Carrot poriyal (bright orange) when clearly beetroot/carrot; use Poriyal for green/cabbage/mixed vegetable stir-fries.
- Chutney types vs Curd: White coconut chutney -> Coconut chutney; red/orange spicy chutney -> Tomato chutney; green chutney -> Mint chutney; plain white yogurt/raita -> Curd.
- Stew/Curry types: Kootu (thick lentil+veg), Avial (mixed veg in thick white coconut-curd gravy), Sambar (thin orange-brown tamarind lentil), Dal (plain yellow lentil).
- Idiyappam (steamed white string-hopper nests) vs Payasam (sweet creamy dessert in cup/bowl).
- Chapati (thin brown whole-wheat roti) vs Naan (thick tandoori flatbread with blisters) vs Parotta (flaky layered).
- Only label real food items/bowls. Do NOT label empty leaf, steel rim, spoons, or tables.
- Draw tight bounding boxes around each individual food item or bowl.
- Output pure JSON array only."""

    b64_img = encode_image_b64(img_path)
    headers = {"Content-Type": "application/json", "X-goog-api-key": api_key}
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
            ]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }

    last_err = None
    for model_name in MODELS_CASCADE:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=40)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text.startswith("```"):
                    text = text.strip("`").replace("json", "", 1).strip()
                items = json.loads(text)
                yolo_lines = []
                for item in items:
                    cid = int(item["class_id"])
                    if cid not in valid_ids:
                        continue
                    ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in item["box_2d"]]
                    ymin, ymax = max(0.0, min(ymin, 1.0)), max(0.0, min(ymax, 1.0))
                    xmin, xmax = max(0.0, min(xmin, 1.0)), max(0.0, min(xmax, 1.0))
                    bw, bh = xmax - xmin, ymax - ymin
                    if bw < 0.025 or bh < 0.025 or (bw > 0.94 and bh > 0.94):
                        continue
                    xc, yc = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
                    yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                return yolo_lines
            elif resp.status_code in (429, 503):
                last_err = f"{model_name} HTTP {resp.status_code}"
                time.sleep(2.0)
                continue
            else:
                last_err = f"{model_name} HTTP {resp.status_code}: {resp.text[:150]}"
        except Exception as e:
            last_err = f"{model_name} exc: {e}"
            continue

    raise RuntimeError(last_err or "All Gemini models failed")


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    class_menu, names = load_class_menu()
    valid_ids = {int(k) for k in names.keys()}

    done_log = ROOT_DIR / "Food_Detection" / "Converting Code Files" / "Version4" / "_v4_gemini_done.txt"
    already_done = set(done_log.read_text(encoding="utf-8").splitlines()) if done_log.exists() else set()

    lock = threading.Lock()
    stats = {"done": 0, "boxes": 0}

    def process_one(img_p: Path, lbl_dir: Path):
        for attempt in range(3):
            try:
                lines = annotate_with_gemini(api_key, img_p, class_menu, valid_ids)
                if lines:
                    (lbl_dir / f"{img_p.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                with lock:
                    if lines:
                        stats["done"] += 1
                        stats["boxes"] += len(lines)
                    with open(done_log, "a", encoding="utf-8") as df:
                        df.write(img_p.stem + "\n")
                    already_done.add(img_p.stem)
                return
            except Exception as e:
                err_s = str(e)
                if "429" in err_s or "503" in err_s:
                    time.sleep(6 * (attempt + 1))
                else:
                    time.sleep(1.0)
                    return

    for sp in ("val", "test", "train"):
        img_dir = V4_USED_DIR / "images" / sp
        lbl_dir = V4_USED_DIR / "labels" / sp
        all_targets = sorted(list(img_dir.glob("v3_bananaleaf_*.jpg")) + list(img_dir.glob("v3_platter_*.jpg")))
        pending = [p for p in all_targets if p.stem not in already_done]
        print(f"[{sp}] Total leaf+platter: {len(all_targets)} | Pending: {len(pending)}", flush=True)

        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = [ex.submit(process_one, img_p, lbl_dir) for img_p in pending]
            for i, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if i % 50 == 0 or i == len(pending):
                    print(f"  [{sp}] {i}/{len(pending)} | Updated: {stats['done']} | Boxes: {stats['boxes']}", flush=True)

    print(f"Done! Updated {stats['done']} multi-dish images with {stats['boxes']} boxes.", flush=True)


if __name__ == "__main__":
    main()

