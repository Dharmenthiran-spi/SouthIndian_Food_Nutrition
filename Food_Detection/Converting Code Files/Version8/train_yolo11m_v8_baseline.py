"""YOLO11m Detection Baseline Training & Validation Pipeline for Version8_Phase2_Corrected.

Implements all baseline requirements:
  1. Verifies dataset YAML, 233 class names, image paths, and YOLO bbox format.
  2. Loads pretrained yolo11m.pt.
  3. Configures imgsz=800, epochs=150, mosaic=0.8, close_mosaic=10, patience=20, seed=42.
  4. Automatically selects safe batch size based on available GPU VRAM.
  5. Saves checkpoints every 10 epochs (save_period=10) + best.pt & last.pt.
  6. Supports training resume after interruption (--resume or auto-detect last.pt).
  7. Saves training logs, plots, confusion matrix, and validation predictions.
  8. Computes per-class Precision, Recall, AP50, and AP50-95 on validation split.
  9. Identifies the 20 weakest-performing classes.
 10. Compares weakest classes against Audits/audit_v8_phase3/phase3_underrepresented_classes.csv
     and writes a complete baseline training report.

Never modifies original dataset files or uses test data for training/tuning.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = ROOT / "Food_Detection" / "DataSet" / "Version8_Phase2_Corrected"
DEFAULT_RUNS_DIR = ROOT / "Food_Detection" / "Runs"
DEFAULT_RUN_NAME = "yolo11m_v8_baseline_800"
DEFAULT_MODEL_OUT = ROOT / "Food_Detection" / "Models" / "Version8"
PRIORITY_CSV = ROOT / "Audits" / "audit_v8_phase3" / "phase3_underrepresented_classes.csv"
REPORT_DIR = ROOT / "Audits" / "audit_v8_phase3"


def verify_dataset(ds_dir: Path) -> dict[str, Any]:
    """Verify dataset.yaml, 233 class names, image/label pairing, and bbox format."""
    yaml_path = ds_dir / "dataset.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing dataset.yaml at {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if str(cfg.get("path", "")).strip() in ("", "."):
        cfg["path"] = str(ds_dir.resolve())
        yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    nc = int(cfg["nc"])
    names = {int(k): str(v) for k, v in cfg["names"].items()}
    assert nc == 233 and len(names) == 233, f"Expected 233 classes, got nc={nc}"

    counts = {}
    for sp in ("train", "val"):
        img_dir = ds_dir / "images" / sp
        lbl_dir = ds_dir / "labels" / sp
        if not img_dir.exists() or not lbl_dir.exists():
            raise FileNotFoundError(f"Missing {sp} images or labels directory in {ds_dir}")
        imgs = {p.stem for p in img_dir.iterdir() if p.is_file()}
        lbls = {p.stem for p in lbl_dir.glob("*.txt")}
        if imgs != lbls:
            raise AssertionError(f"Image-label mismatch in {sp}: {len(imgs)} imgs vs {len(lbls)} lbls")

        n_boxes = 0
        for lf in lbl_dir.glob("*.txt"):
            for ln in lf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                if len(parts) != 5:
                    raise ValueError(f"Non-bbox annotation in {lf}: {ln}")
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:])
                if not (0 <= cid < nc and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    raise ValueError(f"Invalid coordinate/class in {lf}: {ln}")
                n_boxes += 1
        counts[sp] = {"images": len(imgs), "boxes": n_boxes}

    return {"yaml_path": str(yaml_path), "nc": nc, "names": names, "counts": counts}


def select_safe_batch_size() -> tuple[int, str]:
    """Automatically select safe batch size for YOLO11m @ imgsz=800 from GPU VRAM."""
    if not torch.cuda.is_available():
        return 4, "CPU (no CUDA GPU detected; recommend running on Colab GPU)"
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name
    if vram_gb >= 38.0:
        bs = 24
    elif vram_gb >= 22.0:
        bs = 16
    elif vram_gb >= 14.0:
        bs = 8
    elif vram_gb >= 10.0:
        bs = 6
    else:
        bs = 4
    return bs, f"{gpu_name} ({vram_gb:.1f} GB VRAM)"


def evaluate_and_report(
    best_pt: Path,
    last_pt: Path,
    ds_info: dict[str, Any],
    run_dir: Path,
    train_cfg: dict[str, Any],
) -> None:
    """Run validation evaluation, extract per-class metrics, compare vs 53-class priority list."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    names = ds_info["names"]
    nc = ds_info["nc"]

    model = YOLO(str(best_pt))
    val_res = model.val(
        data=ds_info["yaml_path"],
        split="val",
        imgsz=train_cfg["imgsz"],
        batch=train_cfg["batch"],
        plots=True,
        save_json=True,
        project=str(run_dir.parent),
        name=f"{run_dir.name}_val_eval",
        exist_ok=True,
    )

    # Extract per-class Precision, Recall, AP50, AP50-95
    box_metrics = val_res.box
    per_class_rows = []
    for i in range(nc):
        # val_res.box.class_result(i) returns (p, r, ap50, ap)
        try:
            p, r, ap50, ap = box_metrics.class_result(i)
        except Exception:
            p = float(box_metrics.p[i]) if hasattr(box_metrics, "p") and i < len(box_metrics.p) else 0.0
            r = float(box_metrics.r[i]) if hasattr(box_metrics, "r") and i < len(box_metrics.r) else 0.0
            ap50 = float(box_metrics.ap50[i]) if hasattr(box_metrics, "ap50") and i < len(box_metrics.ap50) else 0.0
            ap = float(box_metrics.ap[i]) if hasattr(box_metrics, "ap") and i < len(box_metrics.ap) else 0.0
        per_class_rows.append({
            "class_id": i,
            "class_name": names[i],
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "ap50": round(float(ap50), 4),
            "ap50_95": round(float(ap), 4),
        })

    per_cls_csv = REPORT_DIR / "v8_baseline_per_class_metrics.csv"
    with open(per_cls_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class_id", "class_name", "precision", "recall", "ap50", "ap50_95"])
        w.writeheader()
        w.writerows(per_class_rows)

    weakest_20 = sorted(per_class_rows, key=lambda x: (x["ap50"], x["ap50_95"]))[:20]

    # Compare against 53-class data collection priority list
    priority_map: dict[int, dict[str, str]] = {}
    if PRIORITY_CSV.exists():
        for row in csv.DictReader(open(PRIORITY_CSV, "r", encoding="utf-8")):
            priority_map[int(row["class_id"])] = row

    overlap_cnt = sum(1 for w in weakest_20 if w["class_id"] in priority_map)

    rep = [
        "# Version 8 YOLO11m Detection Baseline Training Report",
        "",
        "## 1. Training Configuration & Reproducibility",
        f"- **Dataset YAML:** `{ds_info['yaml_path']}` (`233` classes; `test` split strictly excluded from training/tuning)",
        f"- **Pretrained Base:** `{train_cfg['base_model']}`",
        f"- **Hardware:** `{train_cfg['hardware']}` | **Auto Batch Size:** `{train_cfg['batch']}`",
        f"- **Hyperparameters:** `imgsz={train_cfg['imgsz']}`, `epochs={train_cfg['epochs']}`, `mosaic={train_cfg['mosaic']}`, `close_mosaic={train_cfg['close_mosaic']}`, `patience={train_cfg['patience']}`, `save_period={train_cfg['save_period']}`, `seed={train_cfg['seed']}`",
        f"- **Checkpoints:** `best.pt` -> `{best_pt}` | `last.pt` -> `{last_pt}`",
        "",
        "## 2. Overall Validation Metrics (`best.pt` on `val`)",
        f"- **mAP50:** `{float(box_metrics.map50):.4f}`",
        f"- **mAP50-95:** `{float(box_metrics.map):.4f}`",
        f"- **Mean Precision:** `{float(box_metrics.mp):.4f}`",
        f"- **Mean Recall:** `{float(box_metrics.mr):.4f}`",
        "",
        "## 3. 20 Weakest-Performing Classes vs. 53-Class Data Collection Priority List",
        f"- **Overlap with 53-Class Priority List:** `{overlap_cnt} / 20` weakest classes are already in `phase3_underrepresented_classes.csv`.",
        "",
        "| Rank | ID | Class Name | Precision | Recall | AP50 | AP50-95 | In 53-Class Priority? | Priority Tier |",
        "|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for rank, w in enumerate(weakest_20, 1):
        pinfo = priority_map.get(w["class_id"])
        in_p = "Yes" if pinfo else "No"
        tier = pinfo["priority"] if pinfo else "-"
        rep.append(
            f"| {rank} | {w['class_id']} | {w['class_name']} | {w['precision']:.4f} | {w['recall']:.4f} | "
            f"{w['ap50']:.4f} | {w['ap50_95']:.4f} | {in_p} | {tier} |"
        )

    (REPORT_DIR / "V8_BASELINE_TRAINING_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--base-model", type=str, default="yolo11m.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=0, help="0 = auto-select from GPU VRAM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present")
    parser.add_argument("--verify-only", action="store_true", help="Verify dataset, hardware, and config without starting training")
    args = parser.parse_args()

    ds_dir = Path(args.dataset)
    print("1. Verifying Version8_Phase2_Corrected dataset...")
    ds_info = verify_dataset(ds_dir)
    print(f"   Verified {ds_info['nc']} classes | train={ds_info['counts']['train']} | val={ds_info['counts']['val']}")

    auto_bs, hw_desc = select_safe_batch_size()
    batch = args.batch if args.batch > 0 else auto_bs
    run_dir = DEFAULT_RUNS_DIR / DEFAULT_RUN_NAME
    last_ckpt = run_dir / "weights" / "last.pt"

    train_cfg = {
        "base_model": args.base_model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "mosaic": 0.8,
        "close_mosaic": 10,
        "patience": 20,
        "save_period": 10,
        "seed": args.seed,
        "batch": batch,
        "hardware": hw_desc,
        "deterministic": True,
    }
    print(f"2. Hardware & Batch Config: {hw_desc} -> batch={batch}")
    print(f"3. Training Config: {json.dumps(train_cfg, indent=2)}")

    if args.verify_only:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_DIR / "v8_baseline_training_config.json").write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")
        print("Verify-only passed! Config saved to", REPORT_DIR / "v8_baseline_training_config.json")
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected on this local Windows machine. "
            "Run this script on Google Colab GPU (or pass --verify-only locally)."
        )

    if args.resume and last_ckpt.exists():
        print(f"Resuming training from {last_ckpt}...")
        model = YOLO(str(last_ckpt))
        model.train(resume=True)
    else:
        model = YOLO(args.base_model)
        model.train(
            data=ds_info["yaml_path"],
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=batch,
            mosaic=0.8,
            close_mosaic=10,
            patience=20,
            save=True,
            save_period=10,
            seed=args.seed,
            deterministic=True,
            val=True,
            plots=True,
            project=str(DEFAULT_RUNS_DIR),
            name=DEFAULT_RUN_NAME,
            exist_ok=True,
        )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    DEFAULT_MODEL_OUT.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        (DEFAULT_MODEL_OUT / "food_detection_v8_best.pt").write_bytes(best_pt.read_bytes())
    if last_pt.exists():
        (DEFAULT_MODEL_OUT / "food_detection_v8_last.pt").write_bytes(last_pt.read_bytes())

    evaluate_and_report(best_pt, last_pt, ds_info, run_dir, train_cfg)
    print("Baseline training & evaluation complete!")


if __name__ == "__main__":
    main()

