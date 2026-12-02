"""
Conversion of a YOLO dataset (dataset.yaml + .txt labels) to COCO format (annotations.json),
e.g. for training RT-DETRv2 (HuggingFace Transformers or the official lyuwenyu/RT-DETR repository).

Expected structure (standard Ultralytics/YOLO convention):
    <path>/
        train/images/*.jpg (or .png)
        train/labels/*.txt   <- same base name as the corresponding image
        val/images/...
        val/labels/...
        test/images/...
        test/labels/...

Each .txt file contains one line per object:
    class_id x_center y_center width height
(values normalised between 0 and 1, as in the standard YOLO format)

Usage:
    python -m utils.yolo2coco --yaml /path/to/dataset.yaml --split train
    python -m utils.yolo2coco --yaml /path/to/dataset.yaml --split val
    python -m utils.yolo2coco --yaml /path/to/dataset.yaml --split test

This writes <split>_annotations.json at the root of "path" (from dataset.yaml).
"""

import argparse
import json
import os
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG")


def load_dataset_yaml(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_images(images_dir):
    images_dir = Path(images_dir)
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(sorted(images_dir.glob(f"*{ext}")))
    return files


def yolo_txt_to_boxes(txt_path):
    """Reads a YOLO .txt file and returns a list of normalised (class_id, xc, yc, w, h).
    Returns an empty list if the file does not exist (image without objects, valid in detection)."""
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Malformed line in {txt_path} (line {line_num}): '{line}'")
            class_id, xc, yc, w, h = parts
            boxes.append((int(float(class_id)), float(xc), float(yc), float(w), float(h)))
    return boxes


def convert_split(dataset_root, images_rel_path, class_names, split_name):
    images_dir = Path(dataset_root) / images_rel_path
    # standard convention: labels/ is a sibling folder of images/
    labels_dir = images_dir.parent / "labels"
    if not images_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(
            f"Label folder not found: {labels_dir} "
            "(expected as a sibling of images/, standard YOLO convention - "
            "check the actual structure of your dataset if this path differs)"
        )

    image_files = find_images(images_dir)
    if not image_files:
        raise FileNotFoundError(f"No image found in {images_dir}")

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for i, name in enumerate(class_names)],
    }

    ann_id = 1
    skipped_unreadable = []

    for img_id, img_path in enumerate(image_files, start=1):
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception as e:  # noqa: BLE001
            skipped_unreadable.append((str(img_path), str(e)))
            continue

        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": width, "height": height})

        for class_id, xc, yc, w, h in yolo_txt_to_boxes(labels_dir / (img_path.stem + ".txt")):
            # normalised YOLO coordinates -> absolute COCO pixels
            box_w = w * width
            box_h = h * height
            x_min = (xc * width) - (box_w / 2)
            y_min = (yc * height) - (box_h / 2)

            # safeguard: negative or out-of-image coordinates (possible if a source annotation
            # is slightly malformed)
            x_min = max(0.0, x_min)
            y_min = max(0.0, y_min)
            box_w = min(box_w, width - x_min)
            box_h = min(box_h, height - y_min)

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": class_id,
                "bbox": [round(x_min, 2), round(y_min, 2), round(box_w, 2), round(box_h, 2)],
                "area": round(box_w * box_h, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    if skipped_unreadable:
        print(f"[WARNING] {len(skipped_unreadable)} unreadable image(s) skipped:")
        for path, err in skipped_unreadable[:10]:
            print(f"  - {path}: {err}")

    return coco


def convert_dataset(yaml_path, splits=("train", "val", "test")):
    """Converts every split present in a YOLO dataset. Writes <split>_annotations.json at the root.
    Returns {split: (n_images, n_annotations)}; missing or empty splits are skipped."""
    cfg = load_dataset_yaml(yaml_path)
    class_names = cfg["names"]
    if isinstance(class_names, dict):
        class_names = [class_names[i] for i in sorted(class_names.keys())]
    root = cfg["path"]
    results = {}
    for split in splits:
        if split not in cfg:
            continue
        images_dir = Path(root) / cfg[split]
        if not images_dir.is_dir() or not any(images_dir.iterdir()):
            continue
        coco = convert_split(root, cfg[split], class_names, split)
        with open(Path(root) / f"{split}_annotations.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)
        results[split] = (len(coco["images"]), len(coco["annotations"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yaml", required=True, help="path to dataset.yaml")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"], help="split to convert")
    parser.add_argument("--output", default=None,
                        help="output JSON path (default: <split>_annotations.json at the dataset root)")
    parser.add_argument("--dataset-root", default=None,
                        help="overrides the 'path' field of the yaml (useful if the dataset was moved)")
    args = parser.parse_args()

    cfg = load_dataset_yaml(args.yaml)
    class_names = cfg["names"]
    if isinstance(class_names, dict):
        # some data.yaml files use {0: 'name', 1: 'name', ...} instead of a list
        class_names = [class_names[i] for i in sorted(class_names.keys())]

    dataset_root = args.dataset_root or cfg["path"]
    images_rel_path = cfg[args.split]

    print(f"Dataset root : {dataset_root}")
    print(f"Split        : {args.split} -> {images_rel_path}")
    print(f"Classes ({len(class_names)}) : {class_names}")

    coco = convert_split(dataset_root, images_rel_path, class_names, args.split)

    output_path = args.output or str(Path(dataset_root) / f"{args.split}_annotations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    print(f"\nOK: {len(coco['images'])} images, {len(coco['annotations'])} annotations")
    print(f"Written to: {output_path}")


if __name__ == "__main__":
    main()
