#!/usr/bin/env python3
"""
Audit and leakage-free stratified split of ANY YOLO object-detection dataset.

  1. audit: integrity of images and labels, classes, leakage of the existing split (if any);
  2. clean pool: all splits merged, augmented copies and identical files removed;
  3. split: pHash groups + iterative stratification (same method as for Tomato-Village);
  4. export: YOLO folders, dataset.yaml, COCO annotations, per-class statistics, metadata.

The input folder is only read, never modified. Layout is detected automatically
(train|val|valid|test/images + labels, images/<split> + labels/<split>, flat images/ + labels/, ...).
Class names come from the dataset's *.yaml or classes.txt, or from --names.

Usage:
    python audit_split.py /path/to/dataset                     # audit + split
    python audit_split.py /path/to/dataset --audit-only        # audit only
    python audit_split.py /path/to/dataset --ratios 0.8 0.1 0.1 --out results/my-dataset
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from utils import audit as auditing
from utils import audit_extras, export, split, yolo2coco

REPO_DIR = Path(__file__).resolve().parent
OUTPUTS = ["audit", "dataset", "split", "metadata"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path, help="dataset folder (YOLO detection)")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: ./results/<dataset name>)")
    p.add_argument("--names", type=Path, default=None, help="class names: yaml with 'names', or one name per line")
    p.add_argument("--audit-only", action="store_true", help="audit without building a new split")
    p.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=int, default=split.THRESHOLD, help="pHash Hamming distance (default: 8)")
    p.add_argument("--outlier-k", type=float, default=split.N_STD_OUTLIER,
                   help="images above mean + k*std boxes of a class go to train (default: 7)")
    p.add_argument("--aug-regex", default=auditing.AUG_REGEX,
                   help="marker of augmented copies at the end of the file stem ('' to disable)")
    p.add_argument("--max-sheets", type=int, default=None,
                   help="number of near-duplicate family images to draw, largest first (default: all)")
    p.add_argument("--keep-augmented", action="store_true",
                   help="do not remove augmented copies (WARNING: they are then grouped by pHash only)")
    p.add_argument("--skip-coco", action="store_true")
    p.add_argument("--skip-checksums", action="store_true")
    p.add_argument("--force", action="store_true", help="overwrite a previous result")
    args = p.parse_args()
    if min(args.ratios) <= 0 or abs(sum(args.ratios) - 1) > 1e-6:
        p.error("--ratios: three positive values summing to 1")
    return args


def main():
    args = parse_args()
    root = args.dataset.resolve()
    if not root.is_dir():
        sys.exit(f"Folder not found: {root}")
    out = (args.out or REPO_DIR / "results" / root.name).resolve()
    if out == root or root in out.parents or out in root.parents:
        sys.exit("The output folder and the dataset folder must not contain one another.")
    existing = [n for n in OUTPUTS if (out / n).exists()]
    if existing:
        if not args.force:
            sys.exit(f"{out} already contains {existing}. Rerun with --force to rebuild.")
        for n in existing:
            shutil.rmtree(out / n)

    print(f"\n=== Audit of {root}")
    try:
        names = auditing.load_class_names(root, args.names)
        res = auditing.audit(root, names, args.aug_regex, args.threshold)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"Error: {e}")
    if names is None:
        print("  [WARNING] no class names found: using class_0..N (see --names)")
    class_names = res["class_names"]
    audit_dir = out / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sources, _ = auditing.select_sources(res["items"], args.keep_augmented)
    res["report"]["source_images"] = audit_extras.analyze_sources(
        sources, class_names, audit_dir, args.threshold, args.max_sheets)
    export.write_json(audit_dir / "audit_report.json", res["report"])
    export.write_rows(audit_dir / "issues.csv", res["issues"])
    export.write_rows(audit_dir / "cross_split_near_duplicates.csv", res["cross_split_pairs"])
    export.write_rows(audit_dir / "class_statistics_original.csv", res["class_rows"])
    for k, v in res["report"].items():
        if k not in ("leakage", "source_images"):
            print(f"  {k:<36} {v}")
    print("  Source images (without augmented copies and identical files):")
    for k, v in res["report"]["source_images"].items():
        print(f"    {k:<44} {v}")
    for r in audit_extras.class_summary(sources, class_names):
        print("    " + " | ".join(str(x) for x in r.values()))
    print("  Leakage of the existing split:")
    for k, v in res["report"]["leakage"].items():
        print(f"    {k:<44} {v}")
    if not res["report"]["leakage"]["checked"]:
        print("    (fewer than two splits detected: nothing to compare)")
    if args.audit_only:
        print(f"\nAudit written to {audit_dir}")
        return

    print("\n=== Clean pool of source images")
    work = out / ".work"
    shutil.rmtree(work, ignore_errors=True)
    meta, split_dir, dataset = out / "metadata", out / "split", out / "dataset"
    meta.mkdir()
    pool = auditing.extract_sources(res["items"], work, args.keep_augmented)
    export.write_rows(meta / "file_mapping.csv", pool["mapping"])
    export.write_rows(meta / "removed_files.csv", pool["removed"])
    print(f"  {len(pool['mapping'])} images kept, {len(pool['removed'])} removed")
    if len(pool["mapping"]) < 3:
        sys.exit("Fewer than 3 distinct images: cannot split.")

    print("\n=== Leakage-free stratified split")
    ratios = dict(zip(split.SPLITS, args.ratios))
    sp = split.run_split(work / "images", work / "labels", split_dir, class_names, seed=args.seed,
                         threshold=args.threshold, n_std_outlier=args.outlier_k, ratios=ratios,
                         false_positives=[], check_images=[], extensions=auditing.IMAGE_SUFFIXES)
    empty = [s for s in split.SPLITS if s not in set(sp["image_to_split"].values())]
    if empty:
        print(f"  [WARNING] empty split(s): {empty} (too few independent groups)")

    print("\n=== Export")
    export.copy_split_dataset(work / "images", work / "labels", sp["image_to_split"], dataset)
    export.write_dataset_yaml(dataset, class_names)
    if not args.skip_coco:
        yolo2coco.convert_dataset(dataset / "dataset.yaml")
    export.write_rows(meta / "class_statistics.csv", export.class_statistics(dataset, class_names))
    if not args.skip_checksums:
        export.write_checksums(dataset, meta / "checksums.sha256")
    export.write_json(meta / "build_info.json", {
        "finished_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv),
        "environment": export.environment_info(), "class_names": class_names, "split": sp["summary"]})
    shutil.rmtree(work, ignore_errors=True)
    print(f"  {sp['summary']['images_per_split']} | max class deviation "
          f"{sp['summary']['max_class_deviation']:.2%} | coverage warnings {sp['summary']['coverage_warnings']}")
    print(f"\nDone. Output: {out}")


if __name__ == "__main__":
    main()
