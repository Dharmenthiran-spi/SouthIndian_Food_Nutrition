"""Build and verify Version8_Final_Training_Data (258 classes, multi-dish balanced, 0 leakage).

Starts from Version7_Final_Training_Data (read-only), restores all non-leaking
Version4 multi-dish bananaleaf/platter images into train, adds safe horizontal-flip
augmentations for v7_real_combo_* train images, and runs a full verification audit.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from pathlib import Path

import yaml
from PIL import Image, ImageEnhance, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[3]
V4_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version4 Used Data"
V7_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version7_Final_Training_Data"
V8_DIR = ROOT_DIR / "Food_Detection" / "DataSet" / "Version8_Final_Training_Data"
AUDIT_DIR = ROOT_DIR / "audit_v8_final"


def stem_key(name: str) -> str:
    s = Path(name).stem
    s = re.sub(r"^(v4_rot_|v8_aug_flip_|v8_aug_bright_)", "", s)
    s = re.sub(r"(_r90|_r180|_r270|_flip|_dim|_bright)+$", "", s)
    return s


def validate_yolo_label(lbl_path: Path, nc: int = 258) -> list[str]:
    valid_lines = []
    for raw in lbl_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        if 0 <= cid < nc and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
            valid_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return valid_lines


def flip_yolo_lines(lines: list[str]) -> list[str]:
    out = []
    for line in lines:
        parts = line.split()
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        out.append(f"{cid} {1.0 - xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return out


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if V8_DIR.exists():
        print(f"Removing previous {V8_DIR}...")
        shutil.rmtree(V8_DIR)

    print(f"1/4 Copying {V7_DIR.name} -> {V8_DIR.name} ...")
    shutil.copytree(V7_DIR, V8_DIR)

    # Collect protected val/test stems & MD5s
    val_test_stems: set[str] = set()
    val_test_md5: set[str] = set()
    for sp in ("val", "test"):
        for img_p in (V8_DIR / "images" / sp).glob("*"):
            val_test_stems.add(stem_key(img_p.name))
            val_test_md5.add(md5_file(img_p))

    v8_train_imgs = V8_DIR / "images" / "train"
    v8_train_lbls = V8_DIR / "labels" / "train"
    existing_train_names = {p.name for p in v8_train_imgs.glob("*")}

    # 2. Restore safe non-leaking V4 bananaleaf & platter multi-dish images into V8 train
    print("2/4 Restoring safe non-leaking V4 bananaleaf & platter images into V8 train...")
    added_v4 = 0
    skipped_leak = 0
    for sp in ("train", "val", "test"):
        for img_p in (V4_DIR / "images" / sp).glob("*"):
            if "bananaleaf" not in img_p.name and "platter" not in img_p.name:
                continue
            if img_p.name in existing_train_names:
                continue
            if stem_key(img_p.name) in val_test_stems or md5_file(img_p) in val_test_md5:
                skipped_leak += 1
                continue
            lbl_p = V4_DIR / "labels" / sp / (img_p.stem + ".txt")
            if not lbl_p.exists():
                continue
            lines = validate_yolo_label(lbl_p, nc=258)
            if not lines:
                continue
            shutil.copy2(img_p, v8_train_imgs / img_p.name)
            (v8_train_lbls / f"{img_p.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            existing_train_names.add(img_p.name)
            added_v4 += 1
    print(f"    Added V4 multi-dish: {added_v4} | Skipped for val/test protection: {skipped_leak}")

    # 3. Add flip + brightness augmentations for v7_real_combo_* train images
    print("3/4 Augmenting v7_real_combo_* train images for Chinese multi-dish balance...")
    added_combo_aug = 0
    for img_p in sorted(v8_train_imgs.glob("v7_real_combo_*")):
        lbl_p = v8_train_lbls / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        lines = validate_yolo_label(lbl_p, nc=258)
        if not lines:
            continue
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            # Horizontal flip
            flip_im = ImageOps.mirror(rgb)
            flip_name = f"v8_aug_flip_{img_p.stem}.jpg"
            flip_im.save(v8_train_imgs / flip_name, quality=92)
            (v8_train_lbls / f"v8_aug_flip_{img_p.stem}.txt").write_text(
                "\n".join(flip_yolo_lines(lines)) + "\n", encoding="utf-8"
            )
            # Brightness-adjusted flip
            br_im = ImageEnhance.Brightness(flip_im).enhance(1.12)
            br_name = f"v8_aug_bright_{img_p.stem}.jpg"
            br_im.save(v8_train_imgs / br_name, quality=92)
            (v8_train_lbls / f"v8_aug_bright_{img_p.stem}.txt").write_text(
                "\n".join(flip_yolo_lines(lines)) + "\n", encoding="utf-8"
            )
            added_combo_aug += 2
    print(f"    Added Chinese multi-dish augmentations: {added_combo_aug}")

    # Update dataset.yaml
    yaml_path = V8_DIR / "dataset.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    cfg["path"] = V8_DIR.as_posix()
    cfg["train"] = "images/train"
    cfg["val"] = "images/val"
    cfg["test"] = "images/test"
    yaml_path.write_text(yaml.dump(cfg, sort_keys=False), encoding="utf-8")

    # 4. Complete verification audit
    print("4/4 Running complete Version 8 verification audit...")
    split_stats = {}
    split_stems: dict[str, set[str]] = {}
    split_md5s: dict[str, set[str]] = {}
    ann_errors = 0
    pair_errors = 0

    for sp in ("train", "val", "test"):
        imgs = list((V8_DIR / "images" / sp).glob("*"))
        lbls = {p.stem: p for p in (V8_DIR / "labels" / sp).glob("*.txt")}
        cls_seen: set[int] = set()
        stems: set[str] = set()
        md5s: set[str] = set()
        boxes = 0
        bl_cnt = 0
        pl_cnt = 0
        combo_cnt = 0
        for img_p in imgs:
            stems.add(stem_key(img_p.name))
            md5s.add(md5_file(img_p))
            if "bananaleaf" in img_p.name:
                bl_cnt += 1
            if "platter" in img_p.name:
                pl_cnt += 1
            if "v7_real_combo" in img_p.name:
                combo_cnt += 1
            lp = lbls.get(img_p.stem)
            if lp is None:
                pair_errors += 1
                continue
            for raw in lp.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                parts = raw.split()
                if len(parts) < 5:
                    ann_errors += 1
                    continue
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                if not (0 <= cid < 258 and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    ann_errors += 1
                    continue
                cls_seen.add(cid)
                boxes += 1
        if len(lbls) != len(imgs):
            pair_errors += abs(len(lbls) - len(imgs))
        split_stems[sp] = stems
        split_md5s[sp] = md5s
        split_stats[sp] = {
            "images": len(imgs),
            "boxes": boxes,
            "classes": len(cls_seen),
            "bananaleaf": bl_cnt,
            "platter": pl_cnt,
            "combo": combo_cnt,
        }

    stem_leak = (
        len(split_stems["train"] & split_stems["val"])
        + len(split_stems["train"] & split_stems["test"])
        + len(split_stems["val"] & split_stems["test"])
    )
    md5_leak = (
        len(split_md5s["train"] & split_md5s["val"])
        + len(split_md5s["train"] & split_md5s["test"])
        + len(split_md5s["val"] & split_md5s["test"])
    )

    tr = split_stats["train"]
    multi_tot = tr["bananaleaf"] + tr["platter"] + tr["combo"]
    multi_pct = 100.0 * multi_tot / max(1, tr["images"])
    elapsed = time.time() - t0

    report = f"""# Version 8 Final Training Data — Audit Report

**Created:** {time.strftime("%Y-%m-%d %H:%M:%S")} (`{elapsed:.1f}s`)
**Dataset Path:** `Food_Detection/DataSet/Version8_Final_Training_Data/`

## 1. Multi-Dish Enhancement Summary
- **Restored safe non-leaking V4 `bananaleaf` + `platter` train images:** `{added_v4}` (`{skipped_leak}` skipped to protect `val`/`test`)
- **Added Chinese `v7_real_combo_*` train augmentations:** `{added_combo_aug}`
- **Train multi-dish share (`bananaleaf` + `platter` + `combo`):** `{multi_tot} / {tr['images']}` (`{multi_pct:.1f}%`, up from `~2.3%` in V7)

## 2. Split Statistics & Verification
| Split | Images | Boxes | Classes | Banana Leaf | Platter | Chinese Combo |
|---|---:|---:|---:|---:|---:|---:|
| **train** | {split_stats['train']['images']} | {split_stats['train']['boxes']} | {split_stats['train']['classes']}/258 | {split_stats['train']['bananaleaf']} | {split_stats['train']['platter']} | {split_stats['train']['combo']} |
| **val** | {split_stats['val']['images']} | {split_stats['val']['boxes']} | {split_stats['val']['classes']}/258 | {split_stats['val']['bananaleaf']} | {split_stats['val']['platter']} | {split_stats['val']['combo']} |
| **test** | {split_stats['test']['images']} | {split_stats['test']['boxes']} | {split_stats['test']['classes']}/258 | {split_stats['test']['bananaleaf']} | {split_stats['test']['platter']} | {split_stats['test']['combo']} |

- **Invalid Annotations:** `{ann_errors}`
- **Image-Label Pairing Errors:** `{pair_errors}`
- **Cross-Split Source Stem Leakage:** `{stem_leak}`
- **Cross-Split Exact MD5 Leakage:** `{md5_leak}`
"""
    report_path = AUDIT_DIR / "version8_dataset_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s! stem_leak={stem_leak} | md5_leak={md5_leak} | ann_err={ann_errors} | pair_err={pair_errors}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

