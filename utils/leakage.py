"""Audit of the leakage in the original split, and extraction of the source images (without _augN copies)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")


def get_source_id(filename: str) -> str:
    """'IMG_001_aug3.jpg' -> 'IMG_001.jpg' (augmented copies in the original dataset end with _augN)."""
    return re.sub(r"_aug\d+(\.\w+)$", r"\1", filename)


def list_images(folder: Path) -> list[str]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(f.name for f in folder.iterdir()
                  if f.is_file() and f.suffix.lower().lstrip(".") in IMAGE_EXTENSIONS)


def audit_leakage(variant_dir: Path, out_json: Path) -> dict:
    """Compares the source images of the original train and val sets. Writes the details to out_json."""
    train_files = list_images(variant_dir / "train" / "images")
    val_files = list_images(variant_dir / "val" / "images")
    train_sources = {get_source_id(f) for f in train_files}
    val_sources = {get_source_id(f) for f in val_files}
    leaked = train_sources & val_sources
    stats = {
        "original_train_images": len(train_files),
        "original_val_images": len(val_files),
        "unique_sources_train": len(train_sources),
        "unique_sources_val": len(val_sources),
        "leaked_sources": len(leaked),
        "leaked_share_of_val_sources": round(len(leaked) / len(val_sources), 4) if val_sources else 0.0,
        "val_only_sources": len(val_sources - train_sources),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({**stats,
                                    "train_sources": sorted(train_sources),
                                    "val_sources": sorted(val_sources),
                                    "leaked_sources_list": sorted(leaked)}, indent=2, ensure_ascii=False))
    return {**stats, "train_sources": sorted(train_sources)}


def extract_sources(variant_dir: Path, source_names: list[str], dest_root: Path) -> dict:
    """Copies each source image (and its YOLO label) from train/ or, if absent, from val/.
    Same rule as the original notebook: start from the sources present in the original train set."""
    img_dst, lbl_dst = dest_root / "images", dest_root / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)
    copied, missing, missing_labels = 0, [], []
    for fname in source_names:
        for split in ("train", "val"):
            src = variant_dir / split / "images" / fname
            if src.is_file():
                shutil.copy2(src, img_dst / fname)
                lbl = variant_dir / split / "yolo" / (Path(fname).stem + ".txt")
                if lbl.is_file():
                    shutil.copy2(lbl, lbl_dst / lbl.name)
                else:
                    missing_labels.append(fname)
                copied += 1
                break
        else:
            missing.append(fname)
    return {"copied": copied, "missing_images": missing, "missing_labels": missing_labels}
