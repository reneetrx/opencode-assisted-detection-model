#!/usr/bin/env python3
"""Auto-label road-scene images with YOLO-World and build a YOLO dataset.

Detects open-vocabulary classes:
    - speed bump
    - traffic light
    - zebra crossing

Outputs:
    yolo_dataset/train/images/
    yolo_dataset/train/labels/
    yolo_dataset/val/images/
    yolo_dataset/val/labels/
    yolo_dataset/data.yaml

Each label file uses normalized YOLO format:
    <class_id> <x_center> <y_center> <width> <height>
"""

import argparse
import os
import shutil
import warnings
from collections import Counter
from pathlib import Path

# Make torchvision / ultralytics downloads work on python.org Python installs
# that do not bundle a CA certificate store.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torchvision
import yaml
from ultralytics import YOLO

DATASET_DIR = Path("dataset")
YOLO_DIR = Path("yolo_dataset")
MODEL_NAME = "yolov8s-worldv2.pt"

TARGET_CLASSES = ["speed bump", "traffic light", "zebra crossing"]

# YOLO-World is open-vocabulary, so synonyms can substantially improve recall.
# Every prompt below is mapped back to one of TARGET_CLASSES before writing.
PROMPT_ALIASES = {
    "speed bump": ["speed bump", "speed hump"],
    "traffic light": ["traffic light"],
    "zebra crossing": ["zebra crossing", "pedestrian crossing", "crosswalk"],
}

CONF_THRESHOLD = 0.02
NMS_IOU = 0.5
IMAGE_SIZE = 640


def choose_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_prompt_mapping():
    prompt_names = []
    prompt_to_target = []
    for target_idx, target_name in enumerate(TARGET_CLASSES):
        for prompt in PROMPT_ALIASES[target_name]:
            if prompt in prompt_names:
                continue
            prompt_names.append(prompt)
            prompt_to_target.append(target_idx)
    return prompt_names, prompt_to_target


def list_images(split_dir: Path):
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(
        p for p in split_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in suffixes
    )


def prepare_output_dirs():
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            out_dir = YOLO_DIR / split / sub
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)


def write_data_yaml():
    data = {
        "path": str(YOLO_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": len(TARGET_CLASSES),
        "names": {i: name for i, name in enumerate(TARGET_CLASSES)},
    }
    with (YOLO_DIR / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def labels_for_result(result, prompt_to_target):
    """Convert one ultralytics result into normalized YOLO label lines."""
    if result.boxes is None or len(result.boxes) == 0:
        return [], Counter()

    boxes_xyxy = result.boxes.xyxy.detach().cpu()
    boxes_xywhn = result.boxes.xywhn.detach().cpu()
    scores = result.boxes.conf.detach().cpu()
    classes = result.boxes.cls.detach().cpu().long()

    lines = []
    counts = Counter()

    for target_idx, target_name in enumerate(TARGET_CLASSES):
        prompt_indices = [
            i for i, mapped_idx in enumerate(prompt_to_target)
            if mapped_idx == target_idx
        ]
        if not prompt_indices:
            continue

        mask = torch.isin(
            classes,
            torch.tensor(prompt_indices, dtype=torch.long),
        )
        if not mask.any():
            continue

        selected_boxes = boxes_xyxy[mask]
        selected_scores = scores[mask]
        keep = torchvision.ops.nms(selected_boxes, selected_scores, NMS_IOU)
        selected_xywhn = boxes_xywhn[mask][keep]

        for x, y, w, h in selected_xywhn.tolist():
            # Keep coordinates safely inside the normalized image bounds.
            x = min(max(x, 0.0), 1.0)
            y = min(max(y, 0.0), 1.0)
            w = min(max(w, 0.0), 1.0)
            h = min(max(h, 0.0), 1.0)
            if w <= 0.0 or h <= 0.0:
                continue
            lines.append(f"{target_idx} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            counts[target_name] += 1

    return lines, counts


def process_split(model, split, prompt_to_target, device, conf, imgsz):
    src_dir = DATASET_DIR / split
    images = list_images(src_dir)
    if not images:
        print(f"  {split}: no images found under {src_dir}")
        return Counter(), 0, 0

    out_images = YOLO_DIR / split / "images"
    out_labels = YOLO_DIR / split / "labels"

    split_counts = Counter()
    processed = 0
    empty = 0

    # Run one image at a time. This avoids ultralytics' NMS time limit being
    # triggered on large batches of images with many open-vocabulary detections.
    for src_path in images:
        result = model.predict(
            source=str(src_path),
            conf=conf,
            iou=NMS_IOU,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]
        label_lines, counts = labels_for_result(result, prompt_to_target)

        dst_image = out_images / src_path.name
        shutil.copy2(src_path, dst_image)

        label_path = out_labels / f"{src_path.stem}.txt"
        label_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )

        split_counts.update(counts)
        processed += 1
        if not label_lines:
            empty += 1

        if processed % 50 == 0:
            print(f"  processed {processed}/{len(images)} images")

    return split_counts, processed, empty


def main():
    parser = argparse.ArgumentParser(description="Auto-label images with YOLO-World.")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Inference image size")
    args = parser.parse_args()

    conf = args.conf
    imgsz = args.imgsz

    if not (DATASET_DIR / "train").exists() or not (DATASET_DIR / "val").exists():
        raise SystemExit("Expected dataset/train and dataset/val to exist.")

    prepare_output_dirs()

    prompt_names, prompt_to_target = build_prompt_mapping()
    device = choose_device()

    print(f"Loading {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)
    model.set_classes(prompt_names)
    print(f"Device: {device}")
    print(f"Target classes: {TARGET_CLASSES}")
    print(f"Prompt aliases: {PROMPT_ALIASES}")
    print(f"Confidence threshold: {conf} | NMS IoU: {NMS_IOU} | imgsz: {imgsz}")

    totals = Counter()
    split_stats = {}

    for split in ("train", "val"):
        print(f"\nProcessing {split}...")
        counts, processed, empty = process_split(
            model, split, prompt_to_target, device, conf, imgsz
        )
        split_stats[split] = {
            "processed": processed,
            "empty": empty,
            "counts": counts,
        }
        totals.update(counts)

    write_data_yaml()

    print("\nBounding boxes detected per class:")
    for split in ("train", "val"):
        stats = split_stats[split]
        print(
            f"  {split}: {stats['processed']} images "
            f"({stats['empty']} with no detections)"
        )
        for class_name in TARGET_CLASSES:
            print(f"    {class_name}: {stats['counts'][class_name]}")

    print("\nTotal across train + val:")
    for class_name in TARGET_CLASSES:
        print(f"  {class_name}: {totals[class_name]}")
    print(f"  all classes: {sum(totals.values())}")

    print(f"\nYOLO dataset written to: {YOLO_DIR.resolve()}")
    print(f"Data config: {(YOLO_DIR / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
