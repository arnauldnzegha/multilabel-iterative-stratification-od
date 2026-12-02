"""Analyses of the source images (without augmented copies and identical files): per-class statistics,
distribution chart, near-duplicate families (pHash + union-find), contact sheets and class consistency."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

from . import export
from .split import hamming, pack_hashes

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _counts(item) -> dict:
    out = defaultdict(int)
    for box in item["boxes"]:
        out[int(float(box.split()[0]))] += 1
    return out


def class_summary(items: list[dict], class_names: list[str]) -> list[dict]:
    per_image = [_counts(it) for it in items]
    rows = []
    for c, name in enumerate(class_names):
        v = [n[c] for n in per_image if c in n]
        rows.append({"class": name, "total_instances": sum(v), "n_images_containing_class": len(v),
                     "instances_per_image_ratio": round(sum(v) / len(v), 6) if v else "",
                     "max_instances_in_one_image": max(v, default=0),
                     "std_instances_per_image_when_present": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else ""})
    return rows


def plot_class_distribution(rows: list[dict], path: Path):
    """Three panels: instances, images containing the class, instances per image. Empty classes are omitted."""
    data = [r for r in rows if r["total_instances"]]
    classes = [r["class"] for r in data]
    fig, axes = plt.subplots(1, 3, figsize=(max(16, 1.8 * len(classes)), 5.5))
    panels = [("total_instances", "Total number of instances", "(A) Total instances", "{:,.0f}"),
              ("n_images_containing_class", "Number of images containing the class",
               "(B) Images containing the class", "{:,.0f}"),
              ("instances_per_image_ratio", "Instances per image (total / n_images)",
               "(C) Ratio instances / image", "{:.2f}")]
    for ax, (col, ylabel, title, fmt) in zip(axes, panels):
        values = np.array([r[col] for r in data], dtype=float)
        bars = ax.bar(range(len(classes)), values, color="#4C82E0", edgecolor="black", linewidth=0.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=9)
        ax.set_ylim(0, values.max() * 1.15)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + values.max() * 0.02,
                    fmt.format(val).replace(",", " "), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def duplicate_groups(items: list[dict], threshold: int) -> list[list[dict]]:
    """Raw union-find groups (transitive), before the complete-linkage clean-up done by the split."""
    items = sorted(items, key=lambda x: x["rel"])
    bits = pack_hashes([it["phash"] for it in items])
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(items) - 1):
        for j in np.flatnonzero(hamming(bits[i], bits[i + 1:]) <= threshold) + i + 1:
            a, b = find(i), find(int(j))
            if a != b:
                parent[a] = b
    groups = defaultdict(list)
    for i, it in enumerate(items):
        groups[find(i)].append(it)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]["rel"]))


def contact_sheet(family: list[dict], class_names: list[str], path: Path, title: str,
                  cell: int = 320, per_row: int = 4, max_images: int = 24):
    shown = family[:max_images]
    cols = min(per_row, len(shown))
    rows = -(-len(shown) // cols)
    head, caption = 24, 34
    sheet = Image.new("RGB", (max(cols * cell, 480), head + rows * (cell + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    more = f" (first {max_images} shown)" if len(family) > max_images else ""
    draw.text((6, 6), f"{title}: {len(family)} images{more}", fill="black")
    for k, it in enumerate(shown):
        x, y = (k % cols) * cell, head + (k // cols) * (cell + caption)
        with Image.open(it["path"]) as im:
            thumb = im.convert("RGB")
        thumb.thumbnail((cell - 8, cell - 8))
        sheet.paste(thumb, (x + 4, y + 4))
        classes = ", ".join(class_names[c] for c in sorted(_counts(it))) or "no box"
        for line, text in enumerate((it["rel"], classes)):
            # the default PIL font only covers latin-1
            text = text.encode("latin-1", "replace").decode("latin-1")
            draw.text((x + 4, y + cell + 14 * line), text[-50:] if line == 0 else text[:50], fill="black")
    sheet.save(path, quality=90)


def analyze_sources(items: list[dict], class_names: list[str], out_dir: Path, threshold: int,
                    max_sheets: int | None = None) -> dict:
    """Writes the CSV files and images to out_dir and returns the summary added to audit_report.json."""
    rows = class_summary(items, class_names)
    export.write_rows(out_dir / "source_class_statistics.csv", rows)
    plot_class_distribution(rows, out_dir / "class_distribution.png")

    groups = duplicate_groups(items, threshold)
    families = [g for g in groups if len(g) > 1]
    sheets = out_dir / "duplicate_families"
    members, inconsistent = [], []
    for n, family in enumerate(families, 1):
        sets = [set(_counts(it)) for it in family]
        consistent = all(s == sets[0] for s in sets)
        for it, s in zip(family, sets):
            row = {"family": n, "file": it["rel"], "split": it["split"],
                   "classes": ";".join(class_names[c] for c in sorted(s))}
            members.append(row)
            if not consistent:
                inconsistent.append(row)
        if max_sheets is None or n <= max_sheets:
            sheets.mkdir(exist_ok=True)
            flag = "" if consistent else " - CLASSES DIFFER"
            contact_sheet(family, class_names, sheets / f"family_{n:04d}.jpg", f"Family {n}{flag}")
    export.write_rows(out_dir / "duplicate_families.csv", members)
    export.write_rows(out_dir / "inconsistent_families.csv", inconsistent)

    return {"n_images": len(items), "n_images_with_boxes": sum(1 for it in items if it["boxes"]),
            "n_groups": len(groups), "n_singletons": len(groups) - len(families),
            "n_duplicate_families": len(families), "largest_group": len(groups[0]),
            "n_families_with_different_classes": len({r["family"] for r in inconsistent})}
