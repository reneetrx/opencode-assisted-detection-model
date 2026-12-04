#!/usr/bin/env python3
"""Download an image URL, run road_detector.pt, and save an annotated image.

Example:
    python3 detect_from_url.py "https://example.com/road.jpg" --conf 0.25

The annotated JPEG is written to ./detections/ by default. Use --show to open
it with the system image viewer.
"""

import argparse
import io
import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "road_detector.pt"
DEFAULT_OUTPUT_DIR = BASE_DIR / "detections"
DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 512
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024
MAX_DRAW_DIMENSION = 2048

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Sec-Fetch-Dest": "image",
    "Sec-Fetch-Mode": "no-cors",
    "Sec-Fetch-Site": "cross-site",
    "Sec-Ch-Ua": '"Chromium";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"macOS"',
    "Upgrade-Insecure-Requests": "1",
}

DISPLAY_NAMES = {
    "speed bump": "speed_bump",
    "traffic light": "traffic_light",
    "zebra crossing": "zebra_crossing",
}

CLASS_COLORS = {
    "speed bump": (220, 53, 69),       # red
    "traffic light": (25, 135, 84),    # green
    "zebra crossing": (13, 110, 253),  # blue
}

FALLBACK_COLORS = [
    (220, 53, 69),
    (25, 135, 84),
    (13, 110, 253),
    (255, 153, 0),
    (111, 66, 193),
]

_MODEL = None


def get_model() -> YOLO:
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        _MODEL = YOLO(str(MODEL_PATH))
    return _MODEL


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def download_image(url: str, timeout: int = 25) -> Image.Image:
    """Download an image using browser-like headers and return a PIL RGB image."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://")

    headers = dict(BROWSER_HEADERS)
    headers["Referer"] = f"{parsed.scheme}://{parsed.netloc}/"

    try:
        with requests.get(
            url,
            headers=headers,
            timeout=timeout,
            stream=True,
            allow_redirects=True,
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if content_type and not content_type.startswith("image/") and content_type not in (
                "application/octet-stream",
                "binary/octet-stream",
            ):
                raise ValueError(
                    f"URL did not return an image (Content-Type: {content_type})"
                )

            chunks = []
            total = 0
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Image is larger than the 25 MB limit")
                chunks.append(chunk)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not download image: {exc}") from exc

    data = b"".join(chunks)
    if not data:
        raise ValueError("Downloaded file is empty")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                background = Image.new("RGB", img.size, (255, 255, 255))
                rgba = img.convert("RGBA")
                background.paste(rgba, mask=rgba.split()[-1])
                image = background
            else:
                image = img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Downloaded file is not a valid image: {exc}") from exc

    return image


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _color_for_class(class_name: str, class_id: int):
    if class_name in CLASS_COLORS:
        return CLASS_COLORS[class_name]
    return FALLBACK_COLORS[class_id % len(FALLBACK_COLORS)]


def annotate_image(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Draw crisp boxes and filled top-left label tags on a copy of the image."""
    width, height = image.size
    scale = 2 if max(width, height) <= MAX_DRAW_DIMENSION else 1

    canvas = (
        image.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
        if scale > 1
        else image.copy()
    )
    draw = ImageDraw.Draw(canvas)

    line_width = max(2, round(min(width, height) * 0.004)) * scale
    font_size = max(14, round(min(width, height) * 0.026)) * scale
    font = _load_font(font_size)
    padding = max(4, round(font_size * 0.28))

    for det in detections:
        class_name = det["class_name"]
        class_id = det["class_id"]
        confidence = det["confidence"]
        x1, y1, x2, y2 = det["box"]

        x1 = max(0.0, min(float(x1), width))
        y1 = max(0.0, min(float(y1), height))
        x2 = max(0.0, min(float(x2), width))
        y2 = max(0.0, min(float(y2), height))
        if x2 <= x1 or y2 <= y1:
            continue

        color = _color_for_class(class_name, class_id)
        sx1, sy1, sx2, sy2 = (
            round(x1 * scale),
            round(y1 * scale),
            round(x2 * scale),
            round(y2 * scale),
        )
        draw.rectangle(
            [sx1, sy1, sx2, sy2],
            outline=color,
            width=max(1, line_width),
        )

        display_name = DISPLAY_NAMES.get(class_name, class_name.replace(" ", "_"))
        label = f"{display_name} {confidence * 100:.1f}%"
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        tag_w = text_w + padding * 2
        tag_h = text_h + padding * 2

        tag_x = max(0, min(sx1, width * scale - tag_w))
        tag_y = sy1 - tag_h
        if tag_y < 0:
            tag_y = min(sy1, height * scale - tag_h)
        tag_y = max(0, tag_y)

        draw.rounded_rectangle(
            [tag_x, tag_y, tag_x + tag_w, tag_y + tag_h],
            radius=max(2, padding // 2),
            fill=color,
        )
        draw.text(
            (tag_x + padding - text_bbox[0], tag_y + padding - text_bbox[1]),
            label,
            font=font,
            fill=(255, 255, 255),
        )

    if scale > 1:
        canvas = canvas.resize((width, height), Image.Resampling.LANCZOS)
    return canvas


def _safe_stem(url: str) -> str:
    stem = Path(urlparse(url).path).stem or "image"
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")
    return (stem or "image")[:60]


def save_annotated(
    image: Image.Image,
    source_url: str,
    output_path: str | Path | None = None,
) -> Path:
    if output_path is None:
        out_dir = DEFAULT_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{_safe_stem(source_url)}_annotated_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    else:
        out_path = Path(output_path)
        if not out_path.is_absolute():
            out_path = BASE_DIR / out_path
        if out_path.suffix.lower() not in (".jpg", ".jpeg"):
            out_path = out_path.with_suffix(".jpg")
        out_path.parent.mkdir(parents=True, exist_ok=True)

    image.save(out_path, format="JPEG", quality=95, optimize=True)
    return out_path


def detect_from_url(
    url: str,
    conf: float = DEFAULT_CONF,
    output_path: str | Path | None = None,
) -> tuple[Image.Image, list[dict], Path]:
    """Download an image, run the detector, annotate it, and save the result."""
    image = download_image(url)
    model = get_model()
    device = get_device()

    results = model.predict(
        source=image,
        conf=float(conf),
        imgsz=DEFAULT_IMGSZ,
        device=device,
        verbose=False,
    )
    result = results[0]

    detections = []
    if result.boxes is not None and len(result.boxes):
        xyxy = result.boxes.xyxy.detach().cpu().tolist()
        scores = result.boxes.conf.detach().cpu().tolist()
        classes = result.boxes.cls.detach().cpu().tolist()
        for box, score, cls_id in zip(xyxy, scores, classes):
            cls_id = int(cls_id)
            class_name = model.names.get(cls_id, str(cls_id))
            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": float(score),
                "box": [float(v) for v in box],
            })

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    annotated = annotate_image(image, detections)
    saved_path = save_annotated(annotated, url, output_path)
    return annotated, detections, saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect road objects in an image URL.")
    parser.add_argument("url", help="Image URL to download and analyse")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold")
    parser.add_argument("--output", default=None, help="Output JPEG path")
    parser.add_argument("--show", action="store_true", help="Open the annotated image after saving")
    args = parser.parse_args()

    try:
        annotated, detections, saved_path = detect_from_url(
            args.url,
            conf=args.conf,
            output_path=args.output,
        )
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print(f"Saved annotated image: {saved_path}")
    print(f"Detections: {len(detections)}")
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        display_name = DISPLAY_NAMES.get(
            det["class_name"], det["class_name"].replace(" ", "_")
        )
        print(
            f"  {display_name}: {det['confidence'] * 100:.1f}% "
            f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )
    if not detections:
        print("  No road objects detected above the confidence threshold.")

    if args.show:
        annotated.show()


if __name__ == "__main__":
    main()
