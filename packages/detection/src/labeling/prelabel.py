"""
YOLO model-assisted pre-labeling for AoE2 screenshots.

Runs the existing v1 YOLO model on raw screenshots and exports
predictions as YOLO-format annotations for import into CVAT.

Usage:
    python -m detection.labeling.prelabel [options]

    # Pre-label all raw screenshots
    python -m detection.labeling.prelabel

    # Custom confidence threshold (lower = more boxes to review)
    python -m detection.labeling.prelabel --conf 0.15

CVAT Import Workflow:
    1. Create a CVAT project with labels from output/prelabeled/classes.txt
    2. Create a task, upload images from output/prelabeled/images/
    3. Import annotations: upload labels/ folder as "YOLO 1.1" format
    4. Review and correct pre-filled annotations
    5. Export corrected annotations as "YOLO 1.1" for training
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from detection.inference._ultralytics_results import yolo_boxes_to_lists

if TYPE_CHECKING:
    from collections.abc import Callable

    from .open_vocab import OpenVocabBackend

try:
    from PIL import Image, ImageDraw
except ImportError:
    print("ERROR: Pillow is required. Install with: pip install Pillow")
    sys.exit(1)

from .class_mapping import load_classes_yaml, write_classes_txt
from .open_vocab_mapping import build_class_prompts, map_open_vocab_label


class RawDetection(TypedDict):
    """A single detection from any backend, before mapping to the output schema."""

    bbox: tuple[float, float, float, float]
    class_id: int
    confidence: float
    img_size: tuple[int, int]


class PreviewDetection(TypedDict):
    """A mapped detection carrying its class name, for preview rendering."""

    bbox: tuple[float, float, float, float]
    class_name: str
    confidence: float


class PrelabelSummary(TypedDict):
    """Run summary written to summary.json and returned by `prelabel`."""

    total_images: int
    total_detections: int
    avg_detections_per_image: float
    confidence_threshold: float
    per_class: dict[str, int]


# Paths
_DETECTION_DIR = Path(__file__).parent.parent
_DEFAULT_MODEL = _DETECTION_DIR / "inference" / "models" / "aoe2_yolo_v6.pt"
_DEFAULT_RAW_DIR = _DETECTION_DIR / "real_screenshots" / "raw"
_DEFAULT_OUTPUT_DIR = _DETECTION_DIR / "labeling" / "output" / "prelabeled"

# Colors for preview visualization (one per category)
_CATEGORY_COLORS = {
    "resource": (34, 139, 34),  # green
    "building": (65, 105, 225),  # blue
    "unit": (220, 20, 60),  # red
    "animal": (255, 165, 0),  # orange
    "defense": (148, 0, 211),  # purple
    "special": (255, 215, 0),  # gold
}

# Map class names to categories for coloring
_CLASS_CATEGORIES = {}
_RESOURCE_CLASSES = {"tree", "gold_mine", "stone_mine", "berry_bush", "relic"}
_ANIMAL_CLASSES = {"sheep", "deer", "boar", "wolf"}
_BUILDING_CLASSES = {
    "town_center",
    "house",
    "lumber_camp",
    "mining_camp",
    "mill",
    "market",
    "dock",
    "farm",
    "barracks",
    "archery_range",
    "stable",
    "blacksmith",
    "siege_workshop",
    "monastery",
    "castle",
    "university",
}
_DEFENSE_CLASSES = {"gate", "wall", "tower", "wonder", "krepost"}


def _get_color(class_name: str) -> tuple[int, int, int]:
    """Get visualization color for a class name."""
    if class_name in _RESOURCE_CLASSES:
        return _CATEGORY_COLORS["resource"]
    if class_name in _ANIMAL_CLASSES:
        return _CATEGORY_COLORS["animal"]
    if class_name in _BUILDING_CLASSES:
        return _CATEGORY_COLORS["building"]
    if class_name in _DEFENSE_CLASSES:
        return _CATEGORY_COLORS["defense"]
    return _CATEGORY_COLORS["unit"]


def _find_labeled_stems(training_dir: Path | None = None) -> set[str]:
    """Find image stems that already have manual annotations in training data.

    Scans training_data_v*/train/labels/ and val/labels/ for real_*.txt files
    and extracts the original image stems.
    """
    labeled = set()
    if training_dir is None:
        # Auto-detect: find all training_data_v* directories
        detection_dir = Path(__file__).parent.parent
        training_dirs = sorted(detection_dir.glob("training_data_v*"))
    else:
        training_dirs = [Path(training_dir)]

    for td in training_dirs:
        for split in ("train", "val"):
            labels_dir = td / split / "labels"
            if not labels_dir.exists():
                continue
            for f in labels_dir.glob("real_*.txt"):
                # Strip "real_" prefix to get original image stem
                stem = f.stem.removeprefix("real_")
                labeled.add(stem)

    return labeled


def _run_standard_detection(
    model: object,
    img_path: Path,
    conf_threshold: float,
) -> list[RawDetection]:
    """Run standard YOLO inference on a single image."""
    results = cast(
        "list[object]",
        cast("Callable[..., object]", model)(str(img_path), conf=conf_threshold, verbose=False),
    )

    boxes_attr: object | None = getattr(results[0], "boxes", None)
    if boxes_attr is None or len(cast("list[object]", boxes_attr)) == 0:
        return []

    orig_shape = getattr(results[0], "orig_shape", (0, 0))
    img_h = int(cast("int", orig_shape[0]))
    img_w = int(cast("int", orig_shape[1]))

    bboxes, classes, confidences = yolo_boxes_to_lists(boxes_attr)
    return [
        {
            "bbox": (box[0], box[1], box[2], box[3]),
            "class_id": int(cls_id),
            "confidence": conf,
            "img_size": (img_w, img_h),
        }
        for box, cls_id, conf in zip(bboxes, classes, confidences, strict=True)
    ]


def _run_sahi_detection(
    sahi_model: object,
    img_path: Path,
    conf_threshold: float,
) -> list[RawDetection]:
    """Run SAHI sliced inference on a single image."""
    from sahi.predict import get_sliced_prediction

    result = get_sliced_prediction(
        str(img_path),
        sahi_model,
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        verbose=0,
    )

    if not result.object_prediction_list:
        return []

    img = Image.open(img_path)
    img_w, img_h = img.size

    detections: list[RawDetection] = []
    for pred in result.object_prediction_list:
        bbox = pred.bbox
        detections.append(
            {
                "bbox": (bbox.minx, bbox.miny, bbox.maxx, bbox.maxy),
                "class_id": pred.category.id,
                "confidence": float(pred.score.value),
                "img_size": (img_w, img_h),
            }
        )
    return detections


def _run_open_vocab_detection(
    backend: OpenVocabBackend,
    img_path: Path,
    prompts: dict[int, tuple[str, ...]],
    conf_threshold: float,
) -> list[RawDetection]:
    """Run an open-vocab backend and map its labels to classes.yaml IDs."""
    all_prompts = [phrase for phrases in prompts.values() for phrase in phrases]
    detections: list[RawDetection] = []
    for det in backend.detect(img_path, all_prompts):
        if det.confidence < conf_threshold:
            continue
        class_id = map_open_vocab_label(det.label)
        if class_id is None:
            continue
        detections.append(
            {
                "bbox": det.bbox,
                "class_id": class_id,
                "confidence": det.confidence,
                "img_size": det.img_size,
            }
        )
    return detections


def prelabel(
    model_path: str | Path = _DEFAULT_MODEL,
    screenshots_dir: str | Path = _DEFAULT_RAW_DIR,
    output_dir: str | Path = _DEFAULT_OUTPUT_DIR,
    conf_threshold: float = 0.25,
    save_preview: bool = True,
    skip_labeled: bool = False,
    use_sahi: bool = False,
    open_vocab_backend: OpenVocabBackend | None = None,
) -> PrelabelSummary:
    """Run YOLO model on screenshots and export YOLO-format labels.

    Args:
        model_path: Path to YOLO .pt model.
        screenshots_dir: Directory with raw screenshots.
        output_dir: Where to write labels, images, previews.
        conf_threshold: Minimum confidence for detections.
        save_preview: Whether to save annotated preview images.
        skip_labeled: Skip images that already have manual annotations.
        use_sahi: Use SAHI sliced inference for better small object detection.

    Returns:
        Summary dict with per-class detection counts.
    """
    model_path = Path(model_path)
    screenshots_dir = Path(screenshots_dir)
    output_dir = Path(output_dir)

    if not screenshots_dir.exists():
        print(f"ERROR: Screenshots directory not found: {screenshots_dir}")
        sys.exit(1)

    output_classes = load_classes_yaml()
    prompts: dict[int, tuple[str, ...]] = {}
    model = None
    sahi_model = None

    if open_vocab_backend is not None:
        # Open-vocab backends emit classes.yaml IDs directly; no YOLO model.
        use_sahi = False
        prompts = build_class_prompts()
        print(f"Open-vocab pre-labeling with prompts for {len(prompts)} classes")
    else:
        try:
            from detection._ultralytics_compat import YOLO
        except ImportError:
            print("ERROR: ultralytics is required. Install with: pip install ultralytics")
            sys.exit(1)

        if not model_path.exists():
            print(f"ERROR: Model not found: {model_path}")
            sys.exit(1)

        if use_sahi:
            try:
                from sahi import AutoDetectionModel

                sahi_model = AutoDetectionModel.from_pretrained(
                    model_type="yolov8",
                    model_path=str(model_path),
                    confidence_threshold=conf_threshold,
                    device="cpu",
                )
                print("SAHI sliced inference enabled (640x640 tiles, 20% overlap)")
            except ImportError:
                print("WARNING: sahi not installed. Install with: pip install sahi")
                print("Falling back to standard inference.")
                use_sahi = False

        print(f"Loading model: {model_path}")
        model = YOLO(str(model_path))

    # Create output directories
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    preview_dir = output_dir / "preview"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    if save_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    # Write classes.txt for CVAT
    write_classes_txt(output_dir / "classes.txt")
    print("Wrote classes.txt")

    # Find all screenshots
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    images = sorted([p for p in screenshots_dir.iterdir() if p.suffix.lower() in image_extensions])
    print(f"Found {len(images)} screenshots in {screenshots_dir}")

    # Skip already-labeled images if requested
    if skip_labeled:
        labeled_stems = _find_labeled_stems()
        before = len(images)
        images = [img for img in images if img.stem not in labeled_stems]
        print(f"Skipping {before - len(images)} already-labeled images, {len(images)} remaining")

    # Process each image
    summary: dict[str, int] = {}
    total_detections = 0

    for i, img_path in enumerate(images):
        # Run detection (open-vocab, SAHI, or standard)
        if open_vocab_backend is not None:
            raw_detections = _run_open_vocab_detection(
                open_vocab_backend, img_path, prompts, conf_threshold
            )
        elif use_sahi and sahi_model is not None:
            raw_detections = _run_sahi_detection(sahi_model, img_path, conf_threshold)
        else:
            raw_detections = _run_standard_detection(model, img_path, conf_threshold)

        if not raw_detections:
            # No detections - write empty label file
            label_name = img_path.stem + ".txt"
            (labels_dir / label_name).write_text("")
            _link_image(img_path, images_dir)
            print(f"  [{i + 1}/{len(images)}] {img_path.name}: 0 detections")
            continue

        img_w, img_h = raw_detections[0]["img_size"]

        # Convert to YOLO labels
        labels: list[str] = []
        detections_for_preview: list[PreviewDetection] = []

        for det in raw_detections:
            class_id = det["class_id"]
            if class_id not in output_classes:
                continue
            class_name = output_classes[class_id]

            # Convert to YOLO normalized format
            x1, y1, x2, y2 = det["bbox"]
            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h

            labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

            # Track for preview and summary
            detections_for_preview.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "class_name": class_name,
                    "confidence": det["confidence"],
                }
            )

            summary[class_name] = summary.get(class_name, 0) + 1
            total_detections += 1

        # Write label file
        label_name = img_path.stem + ".txt"
        (labels_dir / label_name).write_text("\n".join(labels) + "\n" if labels else "")

        # Link/copy image
        _link_image(img_path, images_dir)

        # Save preview
        if save_preview and detections_for_preview:
            _save_preview(img_path, detections_for_preview, preview_dir)

        print(f"  [{i + 1}/{len(images)}] {img_path.name}: {len(labels)} detections")

    # Write summary
    summary_data: PrelabelSummary = {
        "total_images": len(images),
        "total_detections": total_detections,
        "avg_detections_per_image": round(total_detections / max(len(images), 1), 1),
        "confidence_threshold": conf_threshold,
        "per_class": dict(sorted(summary.items(), key=lambda x: -x[1])),
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_data, indent=2) + "\n")

    print(f"\nDone! {total_detections} detections across {len(images)} images")
    print(f"Output: {output_dir}")
    print(f"Summary: {summary_path}")
    print("\nTop classes:")
    for name, count in sorted(summary.items(), key=lambda x: -x[1])[:10]:
        print(f"  {name}: {count}")

    return summary_data


def _link_image(src: Path, dest_dir: Path) -> None:
    """Create a symlink or copy an image to the output directory."""
    dest = dest_dir / src.name
    if dest.exists():
        return
    try:
        dest.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dest)


def _save_preview(
    img_path: Path,
    detections: list[PreviewDetection],
    preview_dir: Path,
) -> None:
    """Save an annotated preview image with bounding boxes."""
    img = Image.open(img_path)
    draw = ImageDraw.Draw(img)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        class_name = det["class_name"]
        conf = det["confidence"]
        color = _get_color(class_name)

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Draw label background
        label = f"{class_name} {conf:.0%}"
        text_bbox = draw.textbbox((x1, y1 - 14), label)
        draw.rectangle(
            [text_bbox[0] - 1, text_bbox[1] - 1, text_bbox[2] + 1, text_bbox[3] + 1],
            fill=color,
        )
        draw.text((x1, y1 - 14), label, fill=(255, 255, 255))

    # Convert RGBA to RGB for JPEG compatibility
    if img.mode == "RGBA":
        img = img.convert("RGB")

    # Save as JPEG to save space
    preview_path = preview_dir / (img_path.stem + ".jpg")
    img.save(preview_path, "JPEG", quality=85)


class _PrelabelArgs(argparse.Namespace):
    model: str
    input: str
    output: str
    conf: float
    no_preview: bool
    skip_labeled: bool
    sahi: bool
    open_vocab: str | None


def _build_open_vocab_backend(choice: str) -> OpenVocabBackend:
    """Construct the requested open-vocab backend (imports its deps lazily)."""
    from .open_vocab import DinoXBackend, YoloeBackend

    if choice == "dinox":
        return DinoXBackend()
    return YoloeBackend()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-label AoE2 screenshots using YOLO model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(_DEFAULT_MODEL),
        help="Path to YOLO model (default: inference/models/aoe2_yolo26.pt)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(_DEFAULT_RAW_DIR),
        help="Directory with raw screenshots (default: real_screenshots/raw/)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_DEFAULT_OUTPUT_DIR),
        help="Output directory (default: labeling/output/prelabeled/)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25, lower catches more)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip generating preview images",
    )
    parser.add_argument(
        "--skip-labeled",
        action="store_true",
        help="Skip images that already have manual annotations in training data",
    )
    parser.add_argument(
        "--sahi",
        action="store_true",
        help="Use SAHI sliced inference (640x640 tiles) for better small object detection",
    )
    parser.add_argument(
        "--open-vocab",
        choices=["yoloe", "dinox"],
        default=None,
        help="Auto-label with an open-vocab backend (yoloe local / dinox hosted) instead of YOLO",
    )
    args = parser.parse_args(namespace=_PrelabelArgs())

    backend = _build_open_vocab_backend(args.open_vocab) if args.open_vocab else None
    prelabel(
        model_path=args.model,
        screenshots_dir=args.input,
        output_dir=args.output,
        conf_threshold=args.conf,
        save_preview=not args.no_preview,
        skip_labeled=args.skip_labeled,
        use_sahi=args.sahi,
        open_vocab_backend=backend,
    )


if __name__ == "__main__":
    main()
