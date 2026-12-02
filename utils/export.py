"""Writing of the datasets (YOLO folders, dataset.yaml), statistics, checksums and environment info."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

PACKAGES = ["numpy", "scipy", "pillow", "imagehash", "albumentations", "opencv-python-headless",
            "opencv-python", "pyyaml"]


def write_dataset_yaml(dataset_dir: Path, class_names: list[str], splits=("train", "val", "test")) -> Path:
    """Ultralytics dataset.yaml. 'path' is absolute (resolved on the machine that runs the build)."""
    dataset_dir = Path(dataset_dir).resolve()
    data = {"path": str(dataset_dir)}
    for s in splits:
        if (dataset_dir / s / "images").is_dir():
            data[s] = f"{s}/images"
    data.update({"nc": len(class_names), "names": list(class_names)})
    p = dataset_dir / "dataset.yaml"
    with open(p, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return p


def copy_split_dataset(src_images: Path, src_labels: Path, image_to_split: dict, dest: Path) -> dict:
    """Copies each source image (and its label) into dest/<split>/{images,labels}."""
    counts, missing_labels = Counter(), []
    for s in set(image_to_split.values()):
        (dest / s / "images").mkdir(parents=True, exist_ok=True)
        (dest / s / "labels").mkdir(parents=True, exist_ok=True)
    for fname, s in sorted(image_to_split.items()):
        shutil.copy2(src_images / fname, dest / s / "images" / fname)
        lbl = src_labels / (Path(fname).stem + ".txt")
        if lbl.is_file():
            shutil.copy2(lbl, dest / s / "labels" / lbl.name)
        else:
            missing_labels.append(fname)
        counts[s] += 1
    return {"images_per_split": dict(counts), "missing_labels": missing_labels}


def copy_tree(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def class_statistics(dataset_dir: Path, class_names: list[str]) -> list[dict]:
    """Images and instances per class and per split."""
    rows = []
    for split_dir in sorted(p for p in Path(dataset_dir).iterdir() if (p / "labels").is_dir()):
        inst, imgs = Counter(), Counter()
        n_images = sum(1 for _ in (split_dir / "images").iterdir())
        for lf in (split_dir / "labels").glob("*.txt"):
            cls = [int(float(l.split()[0])) for l in lf.read_text().splitlines() if l.strip()]
            inst.update(cls)
            imgs.update(set(cls))
        for c, name in enumerate(class_names):
            rows.append({"split": split_dir.name, "class_id": c, "class": name,
                         "images": imgs.get(c, 0), "instances": inst.get(c, 0), "split_images": n_images})
    return rows


def write_rows(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_checksums(root: Path, out_file: Path) -> int:
    """SHA-256 of every file under root (relative paths, sorted)."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != out_file.name)
    with open(out_file, "w") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(root).as_posix()}\n")
    return len(files)


def environment_info() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def write_json(path: Path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
