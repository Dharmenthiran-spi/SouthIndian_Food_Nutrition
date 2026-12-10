"""CLI trainer for the Stage-2 224x224 Dish Crop Classifier (Version 6, 233 classes).

Supports torchvision (default) and optional timm backbones, WeightedRandomSampler,
label smoothing, CosineAnnealingLR, post-training temperature scaling, and a
production guard preventing unconverged or dry-run weights from overwriting
either Version 6 or Version 4 production checkpoints.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Food_Detection.stage2_crop_classifier import build_classifier_model  # noqa: E402

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
DEFAULT_OUTPUT = REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version6" / "food_crop_classifier_v6_best.pt"
V4_PROD_OUTPUT = REPO_ROOT / "Food_Detection" / "Models" / "Food Detection" / "Version4" / "food_crop_classifier_v4_best.pt"
DEFAULT_DATA_DIR = REPO_ROOT / "Food_Detection" / "DataSet" / "Version6 Crop Classifier Data"


class YoloMappedImageFolder(Dataset):
    """Wraps ImageFolder so targets always match canonical YOLO class IDs (0..nc-1)."""

    def __init__(self, root_dir: Path, folder_to_yolo_id: dict[str, int], transform=None) -> None:
        self.base = datasets.ImageFolder(str(root_dir), transform=transform)
        missing = [name for name in self.base.class_to_idx if name not in folder_to_yolo_id]
        if missing:
            raise ValueError(f"Folders missing from class_map.json: {missing[:5]}")
        self.idx_map = {
            folder_idx: int(folder_to_yolo_id[folder_name])
            for folder_name, folder_idx in self.base.class_to_idx.items()
        }
        self.targets = [self.idx_map[t] for t in self.base.targets]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        img, local_target = self.base[index]
        return img, self.idx_map[local_target]


def resolve_backend(requested: str, arch: str) -> str:
    req = requested.strip().lower()
    if req in {"torchvision", "timm"}:
        return req
    if req != "auto":
        raise ValueError(f"Unsupported backend option: {requested!r}")
    timm_available = importlib.util.find_spec("timm") is not None
    if timm_available and ("." in arch or arch.startswith("tf_")):
        return "timm"
    return "torchvision"


def is_production_output(output_path: Path) -> bool:
    resolved_out = output_path.resolve()
    return (
        resolved_out == DEFAULT_OUTPUT.resolve()
        or resolved_out == V4_PROD_OUTPUT.resolve()
        or resolved_out.name in {"food_crop_classifier_v6_best.pt", "food_crop_classifier_v4_best.pt"}
    )


def calibrate_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    if logits.numel() == 0:
        return 1.0
    criterion = nn.CrossEntropyLoss()
    grid = np.linspace(0.5, 2.5, 41)
    best_t = min(grid, key=lambda t: float(criterion(logits / float(t), targets).item()))
    log_t = torch.nn.Parameter(torch.tensor([np.log(best_t)], dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=30)

    def closure():
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_t), min=0.1, max=5.0)
        loss = criterion(logits / temp, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.clamp(torch.exp(log_t.detach()), min=0.1, max=5.0).item())


def atomic_save_checkpoint(ckpt: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(ckpt, str(tmp_path))
    os.replace(tmp_path, output_path)


def train(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = args.data_dir.resolve()
    class_map_path = data_dir / "class_map.json"
    if not class_map_path.exists():
        raise FileNotFoundError(f"class_map.json not found in {data_dir}")

    with class_map_path.open("r", encoding="utf-8") as f:
        class_map = json.load(f)

    nc = int(class_map["nc"])
    class_names = [str(class_map["yolo_id_to_name"][str(i)]) for i in range(nc)]
    folder_to_yolo_id = {str(k): int(v) for k, v in class_map["folder_to_yolo_id"].items()}
    idx_to_yolo_cls = {i: i for i in range(nc)}

    backend = resolve_backend(args.backend, args.arch)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    train_ds = YoloMappedImageFolder(data_dir / "train", folder_to_yolo_id, transform=train_transform)
    val_ds = YoloMappedImageFolder(data_dir / "val", folder_to_yolo_id, transform=val_transform)

    max_steps = args.max_steps
    epochs = args.epochs
    if args.dry_run:
        if max_steps <= 0:
            max_steps = 2
        epochs = min(epochs, 1)

    if max_steps > 0:
        cap_train = min(len(train_ds), max_steps * args.batch_size)
        cap_val = min(len(val_ds), max_steps * args.batch_size)
        train_indices = list(range(cap_train))
        val_indices = list(range(cap_val))
        train_subset = Subset(train_ds, train_indices)
        val_subset = Subset(val_ds, val_indices)
        train_loader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
    else:
        counts = np.bincount(np.array(train_ds.targets, dtype=np.int64), minlength=nc)
        weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
        sample_weights = torch.as_tensor([weights[y] for y in train_ds.targets], dtype=torch.double)
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    use_pretrained = args.pretrained and not args.dry_run
    model = build_classifier_model(
        backend=backend,
        arch=args.arch,
        num_classes=nc,
        pretrained=use_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_epoch = 0
    best_state_dict = None
    best_val_logits = None
    best_val_targets = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for step_idx, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = imgs.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_total += bs

            if max_steps > 0 and step_idx >= max_steps:
                break

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        epoch_logits = []
        epoch_targets = []
        with torch.no_grad():
            for step_idx, (imgs, targets) in enumerate(val_loader, start=1):
                imgs = imgs.to(device, non_blocking=True)
                targets_dev = targets.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, targets_dev)
                bs = imgs.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == targets_dev).sum().item())
                val_total += bs
                epoch_logits.append(logits.detach().cpu())
                epoch_targets.append(targets.detach().cpu())

                if max_steps > 0 and step_idx >= max_steps:
                    break

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = torch.cat(epoch_logits, dim=0) if epoch_logits else torch.empty((0, nc))
            best_val_targets = torch.cat(epoch_targets, dim=0) if epoch_targets else torch.empty((0,), dtype=torch.long)

    output_path = args.output
    prod_target = is_production_output(output_path)

    if prod_target and (args.dry_run or best_val_acc < args.min_val_acc):
        print(
            f"REFUSING to overwrite production checkpoint {output_path}: "
            f"dry_run={args.dry_run}, val_acc={best_val_acc:.4f}, --min-val-acc={args.min_val_acc:.4f}.",
            file=sys.stderr,
        )
        return 2

    if not args.dry_run and best_val_acc < args.min_val_acc:
        print(
            f"REFUSING to save checkpoint to {output_path}: "
            f"val_acc={best_val_acc:.4f} < --min-val-acc={args.min_val_acc:.4f}.",
            file=sys.stderr,
        )
        return 2

    temperature = 1.0
    if args.calibrate_temp and best_val_logits is not None and best_val_logits.numel() > 0:
        temperature = calibrate_temperature(best_val_logits, best_val_targets)

    ckpt = {
        "format_version": 1,
        "backend": backend,
        "arch": args.arch,
        "state_dict": best_state_dict,
        "num_classes": nc,
        "class_names": class_names,
        "idx_to_yolo_cls": idx_to_yolo_cls,
        "img_size": args.img_size,
        "norm_mean": list(NORM_MEAN),
        "norm_std": list(NORM_STD),
        "temperature": float(temperature),
        "val_acc": float(best_val_acc),
        "epoch": int(best_epoch),
    }

    atomic_save_checkpoint(ckpt, output_path)
    print(
        f"Saved Stage-2 checkpoint to {output_path} "
        f"(backend={backend}, arch={args.arch}, val_acc={best_val_acc:.4f}, temp={temperature:.4f})"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage-2 224x224 Food Crop Classifier (V6, 233 classes).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--backend", choices=["torchvision", "timm", "auto"], default="torchvision")
    parser.add_argument("--arch", type=str, default="convnext_small")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--max-steps", type=int, default=0, help="Cap batches per epoch (0 = full epoch)")
    parser.add_argument("--dry-run", action="store_true", help="Fast smoke test (1 epoch, <=2 steps, random init)")
    parser.add_argument("--min-val-acc", type=float, default=0.50)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calibrate-temp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
