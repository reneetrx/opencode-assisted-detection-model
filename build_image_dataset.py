#!/usr/bin/env python3
import argparse
import csv
import hashlib
import io
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import imagehash
import requests
from PIL import Image

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception as e:
        raise SystemExit(f"Could not import DDGS from ddgs or duckduckgo_search: {e}")


CATEGORIES = ["traffic lights", "zebra crossings", "speed bumps"]
QUERY_VARIANTS = {
    "traffic lights": [
        "traffic lights", "traffic light signal", "stoplight street",
        "traffic signal intersection", "red traffic light", "green traffic light",
        "pedestrian traffic light", "traffic lights city road",
    ],
    "zebra crossings": [
        "zebra crossings", "zebra crossing crosswalk", "pedestrian crossing road",
        "crosswalk street", "zebra crossing intersection", "pedestrian zebra crossing city",
    ],
    "speed bumps": [
        "speed bumps", "speed bump road", "speed hump street",
        "road speed bump", "parking lot speed bump", "speed bump traffic calming",
    ],
}
TARGET_SIZE = (512, 512)
DEFAULT_PER_CATEGORY = 200
TEST_PER_CATEGORY = 10
DEFAULT_DELAY = 1.5
DATASET_DIR = Path("dataset")
IMAGES_DIR = DATASET_DIR / "images"
METADATA_CSV = DATASET_DIR / "metadata.csv"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def ensure_dirs():
    for cat in CATEGORIES:
        (IMAGES_DIR / slugify(cat)).mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)


def search_images(query: str, max_results: int):
    """Search for image URLs using multiple query variants to get enough unique results."""
    variants = QUERY_VARIANTS.get(query, [query])
    results = []
    seen_urls = set()
    # Request extra results to account for download/validation/dedupe failures.
    fetch_n = max(max_results * 6, max_results + 30)
    for q in variants:
        if len(results) >= fetch_n:
            break
        last_err = None
        for attempt in range(3):
            try:
                with DDGS() as ddgs:
                    batch = list(ddgs.images(
                        query=q,
                        region="wt-wt",
                        safesearch="moderate",
                        max_results=200,
                    ))
                for r in batch:
                    url = r.get("image") or r.get("thumbnail")
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    results.append({"url": url, "title": r.get("title", "")})
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        if last_err:
            print(f"  search warning for '{q}': {last_err}")
        time.sleep(0.5)
    return results


def download_image(url: str, timeout: int = 15) -> bytes | None:
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
            stream=True,
        )
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if content_type and "image" not in content_type and "octet-stream" not in content_type:
            return None
        data = resp.content
        if not data or len(data) < 1024:
            return None
        # Basic size cap to avoid huge files
        if len(data) > 15 * 1024 * 1024:
            return None
        return data
    except Exception:
        return None


def validate_and_process(data: bytes):
    """Verify with Pillow, convert to RGB 512x512 JPG bytes, return (img, jpg_bytes, phash, width, height)."""
    with Image.open(io.BytesIO(data)) as img:
        img.verify()
    # Reopen after verify
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        width, height = img.size
        # Convert to RGB
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            background = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            background.paste(rgba, mask=rgba.split()[-1])
            rgb = background
        else:
            rgb = img.convert("RGB")
        # Perceptual hash on resized-to-target image for consistency
        resized = rgb.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
        phash = str(imagehash.phash(resized))
        out = io.BytesIO()
        resized.save(out, format="JPEG", quality=95, optimize=True)
        jpg_bytes = out.getvalue()
    return jpg_bytes, phash, width, height


def existing_hashes(metadata_path: Path) -> set[str]:
    hashes = set()
    if not metadata_path.exists():
        return hashes
    try:
        with metadata_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                h = row.get("phash")
                if h:
                    hashes.add(h)
    except Exception:
        pass
    return hashes


def load_existing_metadata(metadata_path: Path):
    rows = []
    if not metadata_path.exists():
        return rows
    with metadata_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def write_metadata(rows, metadata_path: Path):
    fieldnames = ["filename", "filepath", "label", "width", "height", "source_url", "phash"]
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def next_index(category_dir: Path, label_slug: str) -> int:
    pattern = re.compile(rf"^{re.escape(label_slug)}_(\d+)\.jpg$")
    max_n = 0
    for p in category_dir.glob(f"{label_slug}_*.jpg"):
        m = pattern.match(p.name)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return max_n + 1


def build_dataset(per_category: int, test_mode: bool = False, delay: float = DEFAULT_DELAY):
    ensure_dirs()
    metadata_rows = load_existing_metadata(METADATA_CSV)
    seen_hashes = set()
    # Seed seen hashes from existing files listed in metadata and from files on disk
    for row in metadata_rows:
        if row.get("phash"):
            seen_hashes.add(row["phash"])
    # Also scan existing images to avoid duplicates not in metadata
    for cat in CATEGORIES:
        cat_dir = IMAGES_DIR / slugify(cat)
        for p in cat_dir.glob("*.jpg"):
            try:
                with Image.open(p) as img:
                    phash = str(imagehash.phash(img.convert("RGB")))
                    seen_hashes.add(phash)
            except Exception:
                pass

    summary = {}
    for category in CATEGORIES:
        label_slug = slugify(category)
        cat_dir = IMAGES_DIR / label_slug
        target = per_category
        existing_count = len(list(cat_dir.glob("*.jpg")))
        needed = max(0, target - 0) if test_mode else max(0, target - 0)
        # In test mode, we want exactly target images total in this run? 
        # User asked to run small test batch of 10 per category first so they can verify.
        # We'll download up to target for this run, skipping duplicates; if files already exist, we still aim to have target new/total? 
        # Simpler: aim to collect `target` valid unique images for this category during this run, saved as additional files.
        print(f"\n== {category} == (target {target})")
        results = search_images(category, target)
        print(f"  search results: {len(results)}")
        saved = 0
        attempts = 0
        idx = next_index(cat_dir, label_slug)
        for r in results:
            if saved >= target:
                break
            attempts += 1
            url = r["url"]
            data = download_image(url)
            if not data:
                continue
            try:
                jpg_bytes, phash, width, height = validate_and_process(data)
            except Exception:
                continue
            if phash in seen_hashes:
                continue
            filename = f"{label_slug}_{idx:04d}.jpg"
            filepath = cat_dir / filename
            try:
                with filepath.open("wb") as f:
                    f.write(jpg_bytes)
                # Verify saved file is valid image using Pillow
                with Image.open(filepath) as img:
                    img.verify()
                with Image.open(filepath) as img:
                    img.load()
                    final_w, final_h = img.size
                    final_mode = img.mode
                if (final_w, final_h) != TARGET_SIZE or final_mode != "RGB":
                    # enforce spec
                    with Image.open(filepath) as img:
                        fixed = img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)
                        fixed.save(filepath, format="JPEG", quality=95, optimize=True)
                    final_w, final_h = TARGET_SIZE
            except Exception:
                if filepath.exists():
                    filepath.unlink(missing_ok=True)
                continue

            seen_hashes.add(phash)
            rel_path = filepath.as_posix()
            metadata_rows.append({
                "filename": filename,
                "filepath": rel_path,
                "label": category,
                "width": str(TARGET_SIZE[0]),
                "height": str(TARGET_SIZE[1]),
                "source_url": url,
                "phash": phash,
            })
            saved += 1
            idx += 1
            print(f"  [{saved}/{target}] {filename}")
            time.sleep(delay)

        summary[category] = {"saved": saved, "target": target, "attempts": attempts, "search_results": len(results)}
        if saved < target:
            print(f"  WARNING: only saved {saved}/{target} for '{category}'")

    # Deduplicate metadata rows by filepath (keep last) and write
    dedup = {}
    for row in metadata_rows:
        dedup[row["filepath"]] = row
    write_metadata(list(dedup.values()), METADATA_CSV)

    print("\nSummary:")
    for cat, s in summary.items():
        print(f"  {cat}: {s['saved']}/{s['target']} saved (attempts {s['attempts']}, search {s['search_results']})")
    print(f"Metadata: {METADATA_CSV} ({len(dedup)} rows)")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build an image dataset by searching and downloading images.")
    parser.add_argument("--per-category", type=int, default=DEFAULT_PER_CATEGORY, help="Images per category")
    parser.add_argument("--test", action="store_true", help=f"Run small test batch ({TEST_PER_CATEGORY} per category)")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="Delay in seconds between requests")
    args = parser.parse_args()
    per_category = TEST_PER_CATEGORY if args.test else args.per_category
    build_dataset(per_category=per_category, test_mode=args.test, delay=args.delay)


if __name__ == "__main__":
    main()
