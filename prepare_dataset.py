#!/usr/bin/env python3
"""Clean, balance, and split the downloaded image dataset.

Steps:
  1. Print image counts per category in dataset/images/.
  2. Remove corrupted and blank/solid-color images.
  3. Balance categories down to the smallest category's count.
  4. Split 80/20 into dataset/train/<category>/ and dataset/val/<category>/
     using a fixed random seed, and update dataset/metadata.csv with a
     `split` column.
"""

import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import imagehash
from PIL import Image, ImageStat

DATASET_DIR = Path("dataset")
IMAGES_DIR = DATASET_DIR / "images"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
METADATA_CSV = DATASET_DIR / "metadata.csv"
DEFAULT_SEED = 42

METADATA_FIELDS = [
    "filename",
    "filepath",
    "label",
    "width",
    "height",
    "source_url",
    "phash",
    "split",
]


def label_from_slug(slug: str) -> str:
    return slug.replace("_", " ")


def category_dirs() -> list[Path]:
    if not IMAGES_DIR.exists():
        return []
    return sorted(p for p in IMAGES_DIR.iterdir() if p.is_dir())


def load_metadata() -> list[dict]:
    if not METADATA_CSV.exists():
        return []
    with METADATA_CSV.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_metadata(rows: list[dict]) -> None:
    with METADATA_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in METADATA_FIELDS})


def check_image(path: Path) -> tuple[bool, str]:
    """Return (is_bad, reason) for corrupted or blank/solid-color images."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            rgb = img.convert("RGB")
            gray = rgb.convert("L")
            stddev = ImageStat.Stat(gray).stddev[0]
            colors = rgb.getcolors(maxcolors=100_000)
            unique_colors = len(colors) if colors is not None else 100_001

        if stddev < 2.5:
            return True, f"blank/solid (stddev={stddev:.2f})"
        if unique_colors <= 2:
            return True, f"blank/solid ({unique_colors} unique colors)"
        return False, ""
    except Exception as exc:
        return True, f"corrupted ({type(exc).__name__}: {exc})"


def image_info(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as img:
        img.load()
        rgb = img.convert("RGB")
        width, height = rgb.size
        phash = str(imagehash.phash(rgb))
    return width, height, phash


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, balance, and split the image dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for balancing and splitting")
    args = parser.parse_args()

    dirs = category_dirs()
    if not dirs:
        raise SystemExit(f"No category directories found under {IMAGES_DIR}")

    # Map original file paths to existing metadata so source URLs/hashes survive the move.
    metadata_rows = load_metadata()
    metadata_by_path = {
        Path(row["filepath"]).as_posix(): row
        for row in metadata_rows
        if row.get("filepath")
    }

    # 1) Report the final download counts.
    print("Image counts in dataset/images/ before cleanup:")
    files_by_category: dict[str, list[Path]] = {}
    for cat_dir in dirs:
        slug = cat_dir.name
        files = sorted(cat_dir.glob("*.jpg"))
        files_by_category[slug] = files
        print(f"  {label_from_slug(slug)}: {len(files)}")

    # 2) Delete corrupted and blank/solid-color images.
    print("\nRemoving corrupted or blank/solid-color images:")
    removed_bad = 0
    for slug, files in list(files_by_category.items()):
        kept: list[Path] = []
        for path in files:
            bad, reason = check_image(path)
            if bad:
                print(f"  removed {path.name}: {reason}")
                path.unlink(missing_ok=True)
                removed_bad += 1
            else:
                kept.append(path)
        files_by_category[slug] = kept
    print(f"  removed {removed_bad} bad image(s)")

    # 3) Balance all categories down to the smallest count.
    smallest = min(len(files) for files in files_by_category.values())
    print(f"\nBalancing to {smallest} image(s) per category (smallest category count).")
    rng = random.Random(args.seed)
    for slug in sorted(files_by_category):
        files = files_by_category[slug]
        if len(files) > smallest:
            keep = set(rng.sample(files, smallest))
            removed = 0
            for path in files:
                if path not in keep:
                    path.unlink(missing_ok=True)
                    removed += 1
            files_by_category[slug] = sorted(keep)
            print(f"  {label_from_slug(slug)}: removed {removed}, kept {smallest}")
        else:
            print(f"  {label_from_slug(slug)}: kept {len(files)}")

    # 4) Split 80/20 into train/val using a fixed seed.
    print(f"\nSplitting 80/20 with seed={args.seed}:")
    if TRAIN_DIR.exists():
        shutil.rmtree(TRAIN_DIR)
    if VAL_DIR.exists():
        shutil.rmtree(VAL_DIR)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    split_rows: list[dict] = []
    for slug in sorted(files_by_category):
        files = files_by_category[slug]
        # Independent deterministic shuffle per category.
        cat_rng = random.Random(f"{args.seed}:{slug}")
        shuffled = files[:]
        cat_rng.shuffle(shuffled)

        n_val = max(1, round(len(shuffled) * 0.2)) if len(shuffled) > 1 else len(shuffled)
        n_val = min(n_val, len(shuffled))
        val_files = set(shuffled[:n_val])

        train_count = 0
        val_count = 0
        for path in shuffled:
            split = "val" if path in val_files else "train"
            dest_dir = (VAL_DIR if split == "val" else TRAIN_DIR) / slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / path.name
            dest.unlink(missing_ok=True)
            shutil.move(str(path), str(dest))

            original = metadata_by_path.get(path.as_posix(), {})
            try:
                width, height, phash = image_info(dest)
            except Exception:
                width, height, phash = 512, 512, original.get("phash", "")

            split_rows.append({
                "filename": dest.name,
                "filepath": dest.as_posix(),
                "label": original.get("label") or label_from_slug(slug),
                "width": str(width),
                "height": str(height),
                "source_url": original.get("source_url", ""),
                "phash": original.get("phash") or phash,
                "split": split,
            })

            if split == "val":
                val_count += 1
            else:
                train_count += 1

        print(f"  {label_from_slug(slug)}: train={train_count}, val={val_count}")

    # Update metadata to match the moved files and include the split column.
    write_metadata(split_rows)

    # Clean up now-empty source directories.
    for cat_dir in dirs:
        try:
            cat_dir.rmdir()
        except OSError:
            pass
    try:
        IMAGES_DIR.rmdir()
    except OSError:
        pass

    counts = Counter(row["split"] for row in split_rows)
    print("\nFinal split totals:")
    print(f"  train: {counts.get('train', 0)}")
    print(f"  val:   {counts.get('val', 0)}")
    print(f"  total: {len(split_rows)}")
    print(f"\nUpdated metadata: {METADATA_CSV} ({len(split_rows)} rows, includes 'split' column)")


if __name__ == "__main__":
    main()
