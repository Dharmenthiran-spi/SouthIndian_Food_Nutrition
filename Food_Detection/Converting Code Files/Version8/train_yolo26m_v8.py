"""YOLO26m Detection Training & Validation Pipeline for Version8_YOLO26m_Training_Data.

Completely separate from the YOLO11m baseline:
  - Dataset: Food_Detection/DataSet/Version8_YOLO26m_Training_Data (233 classes)
  - Runs:    Food_Detection/Runs/yolo26m_v8_800
  - Models:  Food_Detection/Models/Version8_YOLO26m/
  - Reports: Audits/audit_v8_yolo26m/
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import train_yolo11m_v8_baseline as base

YOLO26M_DATASET = ROOT / "Food_Detection" / "DataSet" / "Version8_Improved" / "yolo_detection"
YOLO26M_RUN_NAME = "yolo26m_v8_800"
YOLO26M_MODEL_OUT = ROOT / "Food_Detection" / "Models" / "Version8_YOLO26m"
YOLO26M_REPORT_DIR = ROOT / "Audits" / "audit_v8_yolo26m"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=str(YOLO26M_DATASET))
    parser.add_argument("--base-model", type=str, default="yolo26m.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=0, help="0 = auto-select from GPU VRAM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    # Point shared evaluator report output to the separate YOLO26m audit folder
    base.REPORT_DIR = YOLO26M_REPORT_DIR

    ds_dir = Path(args.dataset)
    print("1. Verifying Version8_YOLO26m_Training_Data...")
    ds_info = base.verify_dataset(ds_dir)
    print(f"   Verified {ds_info['nc']} classes | train={ds_info['counts']['train']} | val={ds_info['counts']['val']}")

    auto_bs, hw_desc = base.select_safe_batch_size()
    batch = args.batch if args.batch > 0 else auto_bs
    run_dir = base.DEFAULT_RUNS_DIR / YOLO26M_RUN_NAME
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

    if args.verify_only:
        YOLO26M_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (YOLO26M_REPORT_DIR / "v8_yolo26m_training_config.json").write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")
        print("Verify-only passed! Config saved to", YOLO26M_REPORT_DIR / "v8_yolo26m_training_config.json")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected locally. Run on Google Colab GPU.")

    if args.resume and last_ckpt.exists():
        print(f"Resuming YOLO26m training from {last_ckpt}...")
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
            project=str(base.DEFAULT_RUNS_DIR),
            name=YOLO26M_RUN_NAME,
            exist_ok=True,
        )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    YOLO26M_MODEL_OUT.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, YOLO26M_MODEL_OUT / "food_detection_v8_yolo26m_best.pt")
    if last_pt.exists():
        shutil.copy2(last_pt, YOLO26M_MODEL_OUT / "food_detection_v8_yolo26m_last.pt")

    base.evaluate_and_report(best_pt, last_pt, ds_info, run_dir, train_cfg)
    print("YOLO26m training & evaluation complete!")


if __name__ == "__main__":
    main()

