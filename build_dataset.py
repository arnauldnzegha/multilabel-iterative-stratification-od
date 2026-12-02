#!/usr/bin/env python3
"""
Rebuilds, from the public Tomato-Village repository, every dataset used in the paper:

  1. download of Tomato-Village (variant C, object detection) at a pinned commit;
  2. audit of the leakage in the original split (_augN copies of the same photo in both train AND val);
  3. extraction of the source images (without the augmented copies of the original dataset);
  4. leakage-free 70/15/15 train/val/test split (pHash groups + iterative stratification);
  5. source dataset (no augmentation);
  6. offline-augmented datasets (train only): uniform (naive) and class-aware;
  7. dataset.yaml (Ultralytics) and COCO annotations for each dataset;
  8. metadata: audit, per-class statistics, augmentation reports, SHA-256 checksums,
     library versions, full configuration.

Output (default: ./datasets):
    datasets/
        source_dataset/
        uniform-augmentation-dataset/
        class_aware-augmentation-dataset/
        split_final/
        metadata/

Usage:
    python build_dataset.py                       # rebuild everything into ./datasets
    python build_dataset.py --out /data/tv-od     # another output folder
    python build_dataset.py --upstream-dir CLONE  # use an existing Tomato-Village clone
    python build_dataset.py --verify              # compare with the reference split and labels
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from utils import CLASS_NAMES, __version__
from utils import augmentation as aug
from utils import download, export, leakage, split, yolo2coco

REPO_DIR = Path(__file__).resolve().parent
# harmless Albumentations warning for colour transforms (boxes are unchanged)
warnings.filterwarnings("ignore", message="Got processor for bboxes")

SOURCE_DATASET = "source_dataset"
SPLIT_DIR = "split_final"
META_DIR = "metadata"
ORIGINAL_DATASET = "original-leaky-dataset"

# Augmented datasets (configuration used in the paper). Same common options for every dataset.
AUG_COMMON = dict(dedupe=True, retry_failed=True)
AUGMENTED_DATASETS = {
    "uniform-augmentation-dataset": dict(alpha=0.0),
    "class_aware-augmentation-dataset": dict(alpha=1.0, k_max=20, boost_classes=(2, 5, 6)),  # Late blight, N, K
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO_DIR / "datasets", help="output folder (default: ./datasets)")
    p.add_argument("--upstream-dir", type=Path, default=None,
                   help="existing Tomato-Village clone (otherwise downloaded into ./.cache/tomato-village)")
    p.add_argument("--commit", default=download.UPSTREAM_COMMIT,
                   help="Tomato-Village commit to use (default: the one used in the paper)")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--aug-seed", type=int, default=42)
    p.add_argument("--with-original", action="store_true",
                   help=f"also export the original split (with leakage) as {ORIGINAL_DATASET}, for comparison")
    p.add_argument("--skip-coco", action="store_true", help="do not produce COCO annotations")
    p.add_argument("--skip-checksums", action="store_true", help="do not compute SHA-256 checksums")
    p.add_argument("--force", action="store_true", help="overwrite an existing build")
    p.add_argument("--verify", action="store_true",
                   help="compare the result with the reference files of this repository (reference/)")
    return p.parse_args()


def step(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main():
    args = parse_args()
    t0 = time.time()
    out = args.out.resolve()
    outputs = [SOURCE_DATASET, *AUGMENTED_DATASETS, ORIGINAL_DATASET, SPLIT_DIR, META_DIR]
    existing = [name for name in outputs if (out / name).exists()]
    if existing:
        if not args.force:
            sys.exit(f"{out} already contains {existing}. Rerun with --force to rebuild.")
        for name in existing:
            shutil.rmtree(out / name)
    meta_dir, split_dir, work_dir = out / META_DIR, out / SPLIT_DIR, out / ".work"
    shutil.rmtree(work_dir, ignore_errors=True)
    for d in (meta_dir, split_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)
    info = {"builder_version": __version__, "started_utc": datetime.now(timezone.utc).isoformat(),
            "command": " ".join(sys.argv), "environment": export.environment_info(),
            "split_seed": args.split_seed, "aug_seed": args.aug_seed, "class_names": CLASS_NAMES}

    # 1. Download ────────────────────────────────────────────────────────────────────────────
    step("1/8 — Tomato-Village (variant C)")
    if args.upstream_dir:
        up = {"path": str(args.upstream_dir.resolve()), "url": download.UPSTREAM_URL,
              "commit": download.upstream_commit(args.upstream_dir)}
        if args.commit and up["commit"] and up["commit"] != args.commit:
            print(f"  [WARNING] clone is at commit {up['commit']}, the paper used: {args.commit}")
    else:
        up = download.fetch_upstream(REPO_DIR / ".cache" / "tomato-village", commit=args.commit)
    variant = download.check_upstream(Path(up["path"]))
    info["upstream"] = up
    print(f"  {up['url']} @ {up['commit']}")

    # 2. Leakage audit ───────────────────────────────────────────────────────────────────────
    step("2/8 — Leakage audit of the original split")
    audit = leakage.audit_leakage(variant, meta_dir / "leakage_audit.json")
    for k, v in audit.items():
        if k != "train_sources":
            print(f"  {k:<30} {v}")
    info["leakage_audit"] = {k: v for k, v in audit.items() if k != "train_sources"}

    # 3. Source images ───────────────────────────────────────────────────────────────────────
    step("3/8 — Extraction of the source images")
    src_root = work_dir / "source_images"
    ext = leakage.extract_sources(variant, audit["train_sources"], src_root)
    print(f"  {ext['copied']} source images copied | not found: {len(ext['missing_images'])} | "
          f"without label: {len(ext['missing_labels'])}")
    info["source_extraction"] = {"copied": ext["copied"], "missing_images": ext["missing_images"],
                                 "missing_labels": ext["missing_labels"]}

    # 4. Leakage-free split ──────────────────────────────────────────────────────────────────
    step("4/8 — Leakage-free 70/15/15 split (pHash + iterative stratification)")
    sp = split.run_split(src_root / "images", src_root / "labels", split_dir, CLASS_NAMES, seed=args.split_seed)
    info["split"] = sp["summary"]

    # 5. Source dataset ──────────────────────────────────────────────────────────────────────
    step(f"5/8 — {SOURCE_DATASET} (no augmentation)")
    base = out / SOURCE_DATASET
    cp = export.copy_split_dataset(src_root / "images", src_root / "labels", sp["image_to_split"], base)
    export.write_dataset_yaml(base, CLASS_NAMES)
    print(f"  {cp['images_per_split']}")
    built = {SOURCE_DATASET: base}

    # 6. Augmented datasets ──────────────────────────────────────────────────────────────────
    step("6/8 — Offline-augmented datasets (train only)")
    info["augmentation"] = {}
    for name, params in AUGMENTED_DATASETS.items():
        dest = out / name
        print(f"\n  --- {name} ---")
        cfg = aug.AlignedAugConfig(
            images_dir=str(base / "train" / "images"), labels_dir=str(base / "train" / "labels"),
            out_images_dir=str(dest / "train" / "images"), out_labels_dir=str(dest / "train" / "labels"),
            class_names=dict(enumerate(CLASS_NAMES)), seed=args.aug_seed, **AUG_COMMON, **params)
        summary = aug.generate(cfg)          # writes augmentation_manifest.csv and _summary.json in train/
        aug.print_summary(summary)
        arm_meta = meta_dir / "augmentation" / name
        arm_meta.mkdir(parents=True, exist_ok=True)
        for f in ("augmentation_manifest.csv", "augmentation_summary.json"):   # copy kept in metadata/
            shutil.copy2(dest / "train" / f, arm_meta / f)
        for s in ("val", "test"):
            export.copy_tree(base / s, dest / s)
        export.write_dataset_yaml(dest, CLASS_NAMES)
        info["augmentation"][name] = summary
        built[name] = dest

    if args.with_original:
        print(f"\n  --- {ORIGINAL_DATASET} (original split, WITH leakage) ---")
        orig = out / ORIGINAL_DATASET
        for s in ("train", "val"):
            shutil.copytree(variant / s / "images", orig / s / "images")
            shutil.copytree(variant / s / "yolo", orig / s / "labels")
        export.write_dataset_yaml(orig, CLASS_NAMES)
        built[ORIGINAL_DATASET] = orig

    # 7. COCO + statistics ───────────────────────────────────────────────────────────────────
    step("7/8 — COCO annotations and per-class statistics")
    info["datasets"] = {}
    for name, d in built.items():
        coco = {} if args.skip_coco else yolo2coco.convert_dataset(d / "dataset.yaml")
        rows = export.class_statistics(d, CLASS_NAMES)
        export.write_rows(meta_dir / f"class_statistics_{name}.csv", rows)
        images = {r["split"]: r["split_images"] for r in rows}
        info["datasets"][name] = {"path": str(d), "images_per_split": images,
                                  "coco": {s: {"images": a, "annotations": b} for s, (a, b) in coco.items()}}
        print(f"  {name:<34} {images}" + ("" if args.skip_coco else f" | COCO: {sorted(coco)}"))

    # 8. Checksums, environment, verification ────────────────────────────────────────────────
    step("8/8 — Checksums and metadata")
    if not args.skip_checksums:
        (meta_dir / "checksums").mkdir(exist_ok=True)
        for name, d in built.items():
            n = export.write_checksums(d, meta_dir / "checksums" / f"{name}.sha256")
            print(f"  {name:<34} {n} files")
    shutil.rmtree(work_dir, ignore_errors=True)
    info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    info["duration_s"] = round(time.time() - t0, 1)
    export.write_json(meta_dir / "build_info.json", info)

    if args.verify:
        step("Verification against reference/")
        if not verify(out):
            sys.exit(1)

    print(f"\nDone in {info['duration_s'] / 60:.1f} min. Output: {out}")


def verify(out: Path) -> bool:
    """The split must be identical to the reference. Labels are compared too (warning only, since another
    environment may round differently). Augmented JPEG images may differ with the OpenCV/libjpeg version,
    so they are not compared."""
    ref = REPO_DIR / "reference"
    a = (ref / "split_assignment_final.csv").read_text()
    b = (out / SPLIT_DIR / "split_assignment_final.csv").read_text()
    ok = a == b
    print(f"  Split identical to the reference: {'YES' if ok else 'NO'}")
    for f in sorted(ref.glob("labels_*.sha256")):
        name = f.stem.replace("labels_", "", 1)
        mine = out / META_DIR / "checksums" / f"{name}.sha256"
        if not mine.exists():
            print(f"  {name}: not built, skipped")
            continue
        want = set(f.read_text().splitlines())
        have = {line for line in mine.read_text().splitlines() if "/labels/" in line}
        same = want == have
        print(f"  Labels {name:<34} identical: {'YES' if same else f'NO ({len(want ^ have)} differences)'}")
    return ok


if __name__ == "__main__":
    main()
