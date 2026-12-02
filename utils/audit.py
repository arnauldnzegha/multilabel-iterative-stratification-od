"""Audit of any YOLO object-detection dataset (integrity, classes, leakage of the existing split),
and preparation of a clean pool of source images for the stratified split."""

from __future__ import annotations

import hashlib
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image

from .split import hamming, pack_hashes

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# suffixes added by augmentation tools: name_aug3 ; Roboflow: name_jpg.rf.<hash>
AUG_REGEX = r"(_aug\d+|\.rf\.[0-9a-zA-Z]+)$"
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
NO_SPLIT = "unsplit"


# ── Discovery ────────────────────────────────────────────────────────────────────────────────
def _label_path(img: Path, root: Path) -> Path | None:
    """images/ -> labels/ (or yolo/) at the same place in the tree, otherwise next to the image."""
    rel = img.relative_to(root)
    parts = list(rel.parts[:-1])
    candidates = []
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            candidates += [root.joinpath(*parts[:i], name, *parts[i + 1:]) for name in ("labels", "yolo")]
            break
    candidates += [img.parent, img.parent.parent / "labels", img.parent.parent / "yolo"]
    for d in candidates:
        p = d / (img.stem + ".txt")
        if p.is_file():
            return p
    return None


def scan(root: Path) -> list[dict]:
    items = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES or any(x.startswith(".") for x in rel.parts):
            continue
        split = next((SPLIT_ALIASES[x.lower()] for x in rel.parts[:-1] if x.lower() in SPLIT_ALIASES), NO_SPLIT)
        items.append({"path": p, "rel": rel.as_posix(), "split": split, "label": _label_path(p, root)})
    return items


def load_class_names(root: Path, names_file: Path | None = None) -> list[str] | None:
    """From --names (yaml or one name per line), otherwise from a *.yaml or classes.txt of the dataset."""
    candidates = [names_file] if names_file else [
        *sorted(root.glob("*.yaml")), *sorted(root.glob("*.yml")), root / "classes.txt"]
    for p in candidates:
        if not p or not p.is_file():
            continue
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            names = data.get("names") if isinstance(data, dict) else None
            if isinstance(names, dict):
                if sorted(names) != list(range(len(names))):
                    raise ValueError(f"{p}: class ids must be 0..N-1")
                names = [names[i] for i in range(len(names))]
        else:
            names = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return [str(n) for n in names]
    if names_file:
        raise ValueError(f"No class names found in {names_file}")
    return None


# ── Labels ───────────────────────────────────────────────────────────────────────────────────
def parse_labels(path: Path, n_classes: int | None) -> tuple[list[str], list[tuple[int, str, str]]]:
    """Returns (clean YOLO box lines, issues as (line number, kind, text)).
    Valid lines are kept verbatim; invalid ones are dropped; polygons become their bounding box;
    boxes going beyond the image are clipped."""
    clean, issues, seen = [], [], set()
    for num, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(v) for v in parts]
        except ValueError:
            issues.append((num, "malformed_dropped", line))
            continue
        c, coords = values[0], values[1:]
        polygon = len(coords) >= 6 and len(coords) % 2 == 0
        if not np.isfinite(values).all() or c != int(c) or not (len(coords) == 4 or polygon):
            issues.append((num, "malformed_dropped", line))
            continue
        c = int(c)
        if c < 0 or (n_classes is not None and c >= n_classes):
            issues.append((num, "unknown_class_dropped", line))
            continue
        if polygon:
            xs, ys = coords[0::2], coords[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        else:
            x, y, w, h = coords
            if w <= 0 or h <= 0:
                issues.append((num, "empty_box_dropped", line))
                continue
            x1, x2, y1, y2 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
        outside = min(x1, y1) < -1e-3 or max(x2, y2) > 1 + 1e-3
        out = line.strip()
        if polygon or outside:
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, 1), min(y2, 1)
            if x2 <= x1 or y2 <= y1:
                issues.append((num, "empty_box_dropped", line))
                continue
            out = f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
            issues.append((num, "polygon_converted" if polygon else "out_of_image_clipped", line))
        if out in seen:
            issues.append((num, "duplicate_box_dropped", line))
            continue
        seen.add(out)
        clean.append(out)
    return clean, issues


# ── Audit ────────────────────────────────────────────────────────────────────────────────────
def audit(root: Path, class_names: list[str] | None, aug_regex: str = AUG_REGEX, threshold: int = 8) -> dict:
    """Returns {"report", "items", "class_names", "issues", "cross_split_pairs", "class_rows"}.
    The items (readable images) receive: md5, phash, boxes, source, augmented."""
    root = Path(root).resolve()
    found = scan(root)
    if not found:
        raise FileNotFoundError(f"No image found under {root}")
    pattern = re.compile(aug_regex) if aug_regex else None
    n_classes = len(class_names) if class_names else None
    items, issues, used_labels = [], [], set()

    for it in found:
        if it["label"]:
            used_labels.add(it["label"])
        try:
            data = it["path"].read_bytes()
            with Image.open(it["path"]) as im:
                it["phash"] = imagehash.phash(im)
        except Exception as e:  # noqa: BLE001
            issues.append({"file": it["rel"], "line": "", "issue": "unreadable_image_excluded", "detail": str(e)})
            continue
        it["md5"] = hashlib.md5(data).hexdigest()
        it["boxes"] = []
        if it["label"] is None:
            issues.append({"file": it["rel"], "line": "", "issue": "image_without_label_file", "detail": ""})
        else:
            it["boxes"], bad = parse_labels(it["label"], n_classes)
            issues += [{"file": it["label"].relative_to(root).as_posix(), "line": n, "issue": k, "detail": t}
                       for n, k, t in bad]
        stem = it["path"].stem
        it["augmented"] = bool(pattern and pattern.search(stem))
        it["source"] = pattern.sub("", stem) if pattern else stem
        items.append(it)
    if not items:
        raise ValueError("No readable image")

    label_dirs = {p.parent for p in used_labels}
    for d in sorted(label_dirs):
        for p in sorted(d.glob("*.txt")):
            if p not in used_labels and p.name.lower() not in ("classes.txt", "readme.txt"):
                issues.append({"file": p.relative_to(root).as_posix(), "line": "",
                               "issue": "label_without_image", "detail": ""})

    ids = [int(float(b.split()[0])) for it in items for b in it["boxes"]]
    if not ids:
        raise ValueError("No valid box found: is this a YOLO object-detection dataset "
                         "(one .txt per image, 'class x y w h')?")
    if class_names is None:
        class_names = [f"class_{i}" for i in range(max(ids) + 1)]

    # leakage of the existing split
    splits = sorted({it["split"] for it in items} - {NO_SPLIT})
    leakage = {"existing_splits": splits, "checked": len(splits) > 1}
    pairs = []
    if len(splits) > 1:
        for key, label in (("md5", "identical_files"), ("source", "augmented_copies_of_same_source")):
            groups = defaultdict(list)
            for it in items:
                if it["split"] != NO_SPLIT:
                    groups[it[key]].append(it)
            leaked = [g for g in groups.values() if len({x["split"] for x in g}) > 1
                      and (key == "md5" or any(x["augmented"] for x in g))]
            leakage[f"{label}_across_splits"] = len(leaked)
        bits = pack_hashes([it["phash"] for it in items])
        split_of = np.array([it["split"] for it in items])
        order = [s for s in ("train", "val", "test") if s in splits]
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                ref = np.flatnonzero(split_of == a)
                hit = 0
                for j in np.flatnonzero(split_of == b):
                    d = hamming(bits[j], bits[ref])
                    best = int(d.argmin())
                    if d[best] <= threshold:
                        hit += 1
                        pairs.append({"split_a": a, "file_a": items[ref[best]]["rel"], "split_b": b,
                                      "file_b": items[j]["rel"], "hamming": int(d[best])})
                total = int((split_of == b).sum())
                leakage[f"{b}_images_with_near_duplicate_in_{a}"] = {
                    "count": hit, "share": round(hit / total, 4) if total else 0.0}

    # classes per existing split
    inst, imgs, n_img = defaultdict(Counter), defaultdict(Counter), Counter()
    for it in items:
        cls = [int(float(b.split()[0])) for b in it["boxes"]]
        n_img[it["split"]] += 1
        inst[it["split"]].update(cls)
        imgs[it["split"]].update(set(cls))
    class_rows = [{"split": s, "class_id": c, "class": name, "images": imgs[s][c], "instances": inst[s][c],
                   "split_images": n_img[s]} for s in sorted(n_img) for c, name in enumerate(class_names)]

    report = {
        "dataset": str(root),
        "n_images_found": len(found),
        "n_images_readable": len(items),
        "images_per_existing_split": dict(n_img),
        "n_boxes_valid": len(ids),
        "n_classes": len(class_names),
        "classes_without_any_box": [n for c, n in enumerate(class_names) if c not in set(ids)],
        "n_images_without_box": sum(1 for it in items if not it["boxes"]),
        "n_images_with_augmentation_marker": sum(it["augmented"] for it in items),
        "n_redundant_identical_files": len(items) - len({it["md5"] for it in items}),
        "issues": dict(Counter(i["issue"] for i in issues)),
        "phash_threshold": threshold,
        "leakage": leakage,
    }
    return {"report": report, "items": items, "class_names": class_names, "issues": issues,
            "cross_split_pairs": pairs, "class_rows": class_rows}


# ── Clean pool of source images ──────────────────────────────────────────────────────────────
def select_sources(items: list[dict], keep_augmented: bool = False) -> tuple[list[dict], list[dict]]:
    """(images to keep, removed files with the reason)."""
    removed = []
    if not keep_augmented:
        originals, copies = {}, defaultdict(list)
        for it in sorted(items, key=lambda x: x["rel"]):
            if it["augmented"]:
                copies[it["source"]].append(it)
            else:
                originals.setdefault(it["source"], it)
        kept = [it for it in items if not it["augmented"]]
        for src in sorted(copies):
            fam = copies[src]
            if src in originals:
                ref = originals[src]
            else:                       # no unmarked original: keep one copy of the family
                ref, fam = fam[0], fam[1:]
                kept.append(ref)
            removed += [{"file": x["rel"], "reason": "augmented_copy", "kept": ref["rel"]} for x in fam]
        items = kept

    by_md5 = defaultdict(list)
    for it in sorted(items, key=lambda x: x["rel"]):
        by_md5[it["md5"]].append(it)
    unique = []
    for group in by_md5.values():
        # prefer the annotated copy
        group.sort(key=lambda x: (not x["boxes"], x["rel"]))
        unique.append(group[0])
        for x in group[1:]:
            conflict = sorted(x["boxes"]) != sorted(group[0]["boxes"])
            removed.append({"file": x["rel"], "reason": "identical_file" + ("_labels_differ" if conflict else ""),
                            "kept": group[0]["rel"]})
    return unique, removed


def extract_sources(items: list[dict], dest: Path, keep_augmented: bool = False) -> dict:
    """Pools every split into dest/{images,labels}:
      - files carrying the augmentation marker -> removed if the unmarked original exists,
        otherwise one per source;
      - identical files -> one copy;
      - different images sharing a name -> renamed, never merged."""
    unique, removed = select_sources(items, keep_augmented)

    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    used, mapping = set(), []
    for it in sorted(unique, key=lambda x: (x["path"].name, x["rel"])):
        suffix = it["path"].suffix.lower()
        stem, n = it["path"].stem, 1
        while stem.lower() in used:           # labels are matched by stem: it must be unique
            n += 1
            stem = f"{it['path'].stem}__{n}"
        used.add(stem.lower())
        shutil.copy2(it["path"], dest / "images" / (stem + suffix))
        (dest / "labels" / (stem + ".txt")).write_text("".join(b + "\n" for b in it["boxes"]), encoding="utf-8")
        mapping.append({"file": stem + suffix, "original": it["rel"], "original_split": it["split"]})
    return {"mapping": mapping, "removed": removed}
