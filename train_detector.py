#!/usr/bin/env python3
"""Fine-tune a YOLO detector on the auto-labelled road dataset.

Defaults match the requested setup:
  - base model: yolo11n.pt
  - dataset:    yolo_dataset/data.yaml
  - epochs:     25
  - image size: 512
  - device:     mps (falls back to CPU if MPS is unavailable)

The best checkpoint is copied to ./road_detector.pt.
"""

import argparse
import os
import shutil
import warnings
from pathlib import Path

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
from ultralytics import YOLO

DATA_YAML = Path("yolo_dataset/data.yaml")
OUTPUT_WEIGHTS = Path("road_detector.pt")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on the road dataset.")
    parser.add_argument("--model", default="yolo11n.pt", help="Base model checkpoint")
    parser.add_argument("--data", default=str(DATA_YAML), help="Dataset YAML")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=512, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="auto", help="Device: auto, mps, cuda, or cpu")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--project", default="runs/detect", help="Ultralytics project directory")
    parser.add_argument("--name", default="road_detector", help="Ultralytics run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset YAML not found: {data_path}")

    device = choose_device(args.device)
    print(f"Base model: {args.model}")
    print(f"Dataset: {data_path.resolve()}")
    print(f"Epochs: {args.epochs} | imgsz: {args.imgsz} | batch: {args.batch}")
    print(f"Device: {device}")
    if device == "cpu" and args.device == "auto":
        print("MPS unavailable; falling back to CPU.")

    model = YOLO(args.model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        pretrained=True,
        verbose=True,
    )

    # Ultralytics stores the best checkpoint under the run directory.
    best_path = None
    trainer = getattr(model, "trainer", None)
    if trainer is not None and getattr(trainer, "best", None):
        candidate = Path(trainer.best)
        if candidate.exists():
            best_path = candidate

    if best_path is None:
        candidate = Path(args.project) / args.name / "weights" / "best.pt"
        if candidate.exists():
            best_path = candidate

    if best_path is None:
        raise SystemExit("Training finished, but best.pt could not be located.")

    shutil.copy2(best_path, OUTPUT_WEIGHTS)
    print(f"\nBest checkpoint: {best_path.resolve()}")
    print(f"Copied best weights to: {OUTPUT_WEIGHTS.resolve()}")


if __name__ == "__main__":
    main()
