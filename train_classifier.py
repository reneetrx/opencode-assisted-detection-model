#!/usr/bin/env python3
"""Fine-tune a pretrained ResNet-18 on the road-scene dataset.

Usage:
    python3 train_classifier.py

The script uses Apple Silicon MPS when available, otherwise CPU. It trains on
dataset/train, validates on dataset/val, saves the best weights to
road_classifier.pth, and prints a confusion matrix summary for the best model.
"""

import os
import random
import time
from pathlib import Path

# Ensure torchvision's pretrained-weight download can verify TLS certificates
# on python.org Python installations that do not bundle a CA store.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

# Allow unsupported MPS ops to fall back to CPU instead of erroring.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DATASET_DIR = Path("dataset")
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
MODEL_PATH = Path("road_classifier.pth")
SEED = 42
EPOCHS = 10
BATCH_SIZE = 16
NUM_WORKERS = 2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_loaders():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1,
            saturation=0.1,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)

    if train_dataset.classes != val_dataset.classes:
        raise SystemExit(
            "Train and validation class folders do not match:\n"
            f"  train: {train_dataset.classes}\n"
            f"  val:   {val_dataset.classes}"
        )

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        persistent_workers=NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=NUM_WORKERS > 0,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, all_labels, all_preds


def print_confusion_matrix(y_true, y_pred, class_names):
    n = len(class_names)
    matrix = [[0 for _ in range(n)] for _ in range(n)]
    for true_idx, pred_idx in zip(y_true, y_pred):
        matrix[true_idx][pred_idx] += 1

    print("\nConfusion matrix (rows = true label, columns = predicted label):")
    header = "true \\ pred".ljust(22) + "".join(f"{name[:14]:>16}" for name in class_names)
    print(header)
    print("-" * len(header))
    for i, name in enumerate(class_names):
        row = name.ljust(22) + "".join(f"{matrix[i][j]:>16}" for j in range(n))
        print(row)

    print("\nPer-class summary:")
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(n))
    for i, name in enumerate(class_names):
        support = sum(matrix[i])
        predicted = sum(matrix[j][i] for j in range(n))
        recall = matrix[i][i] / support if support else 0.0
        precision = matrix[i][i] / predicted if predicted else 0.0
        print(
            f"  {name:>16}: precision={precision:.3f}, "
            f"recall={recall:.3f}, support={support}"
        )

    overall = correct / total if total else 0.0
    print(f"\nOverall validation accuracy: {overall:.4f} ({correct}/{total})")


def main():
    set_seed(SEED)
    device = choose_device()
    print(f"Using device: {device}")
    if device.type == "mps":
        print("Apple Silicon MPS acceleration enabled.")
    elif device.type == "cpu":
        print("MPS unavailable; running on CPU.")

    train_dataset, val_dataset, train_loader, val_loader = build_loaders()
    class_names = train_dataset.classes
    print(f"Classes: {class_names}")
    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    print(f"Train batches/epoch: {len(train_loader)} | Val batches: {len(val_loader)}")

    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    best_epoch = 0

    print(f"\nTraining for {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.time() - start

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_PATH)

        marker = " *best*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} | "
            f"{elapsed:.1f}s{marker}"
        )

    print(f"\nBest validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Saved best weights to: {MODEL_PATH.resolve()}")

    if MODEL_PATH.exists():
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)

    _, best_acc, y_true, y_pred = evaluate(model, val_loader, criterion, device)
    print(f"\nEvaluating saved best model on validation set (accuracy={best_acc:.4f})")
    print_confusion_matrix(y_true, y_pred, class_names)


if __name__ == "__main__":
    main()
