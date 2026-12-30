# Multi-label iterative stratification for object detection: a leakage-free rebuild of Tomato-Village

This repository rebuilds, from the public **Tomato-Village** repository (variant C, object detection), every
dataset used in our study:

- a **leakage-free train/val/test split** (70/15/15), obtained by grouping near-duplicates with a perceptual
  hash (pHash) and allocating the groups with iterative stratification;
- two **offline-augmented datasets** (train only): uniform (naive) augmentation and class-aware augmentation;
- all the **metadata**: audit of the original leakage, split assignment of every image, per-class statistics,
  manifest of every augmented copy, SHA-256 checksums, library versions.

No image is stored here: the script downloads Tomato-Village at a pinned commit, then rebuilds everything.

## Quick start

```bash
git clone https://github.com/arnauldnzegha/multilabel-iterative-stratification-od.git
cd multilabel-iterative-stratification-od
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python build_dataset.py --verify
```

Requirements: `git`, about 12 GB of free disk space (download of variant C, about 5 GB, plus the generated
datasets) and a few tens of minutes, mostly for the download. The Tomato-Village clone is kept in `.cache/`
and reused by later runs.

If you already have a Tomato-Village clone:

```bash
python build_dataset.py --upstream-dir /path/to/Tomato-Village --verify
```

## Output

```
datasets/
├── final_dataset/                       leakage-free split, no augmentation
│   ├── dataset.yaml
│   ├── train_annotations.json            COCO annotations (also val_ and test_)
│   ├── train/  images/ (1,244)  labels/
│   ├── val/    images/ (293)    labels/
│   └── test/   images/ (259)    labels/
├── uniform-augmentation-dataset/         naive offline augmentation (7 copies per train image)
│   ├── dataset.yaml, *_annotations.json
│   ├── train/  augmentation_manifest.csv, augmentation_summary.json, images/ (9,952), labels/
│   ├── val/    (same as source_dataset)
│   └── test/   (same as source_dataset)
├── class_aware-augmentation-dataset/     class-aware offline augmentation (same layout and budget)
├── split_final/
│   ├── split_assignment_final.csv        split and pHash group of every source image
│   ├── groups_final.csv                  pHash groups, their split and class counts
│   ├── split_class_counts_final.csv      instances per class and per split
│   ├── outlier_images_final.csv          outlier images sent to train
│   ├── outlier_k_sensitivity.csv         number of outliers for each k
│   ├── split_stability_seeds.csv         split balance across 10 seeds
│   └── coverage_warnings_final.csv       classes with fewer than 5 instances in a split
└── metadata/
    ├── build_info.json                   configuration, commit, library versions, summaries, duration
    ├── leakage_audit.json                sources of the original train and val sets, leaked sources
    ├── class_statistics_<dataset>.csv    images and instances per class and per split
    ├── augmentation/<dataset>/           copy of the augmentation manifest and summary
    └── checksums/<dataset>.sha256        SHA-256 of every file of each dataset
```

Expected split: 1,244 train / 293 val / 259 test images, 78 near-duplicate families, maximum deviation from
the per-class target of 1.74 %, no pHash group shared between splits.

With `--with-original`, the original Tomato-Village split (with leakage) is also exported as
`original-leaky-dataset/`, for comparison.



## Audit and split another dataset

`audit_split.py` applies the audit and the split to any **YOLO object-detection** dataset
(one `.txt` per image, `class x y w h`). The input folder is only read.

```bash
python audit_split.py /path/to/dataset --audit-only          # audit only
python audit_split.py /path/to/dataset                       # audit + 70/15/15 split
python audit_split.py /path/to/dataset --ratios 0.8 0.1 0.1 --names classes.txt
```

Output in `results/<dataset name>/`:

| Folder | Content |
|---|---|
| `audit/` | `audit_report.json`, `issues.csv`, `cross_split_near_duplicates.csv`, `class_statistics_original.csv`; on source images: `source_class_statistics.csv`, `class_distribution.png`, `duplicate_families.csv`, `duplicate_families/*.jpg` (visual check), `inconsistent_families.csv` (families whose images do not contain the same classes) |
| `dataset/` | new `train/ val/ test/` (images, labels), `dataset.yaml`, COCO annotations |
| `split/` | split assignment, pHash groups, per-class counts, outliers, stability across seeds |
| `metadata/` | `file_mapping.csv`, `removed_files.csv`, per-class statistics, checksums, `build_info.json` |


## What `build_dataset.py` does

| Step | Content |
|---|---|
| 1 | Download of Tomato-Village (variant C only, partial clone) at commit `dfc2460` |
| 2 | Leakage audit: the `_augN` copies of the same photo are in both train and val in the original split |
| 3 | Extraction of the 1,796 source images (without the `_augN` copies) and their YOLO labels |
| 4 | Leakage-free split in 8 sub-steps: pHash, union-find (Hamming ≤ 8), complete linkage, known false positives, outlier images (mean + 7 σ) sent to train, iterative stratification of the groups, audit, exports |
| 5 | `source_dataset` (no augmentation) |
| 6 | `uniform-augmentation-dataset` and `class_aware-augmentation-dataset` (val and test identical to `source_dataset`) |
| 7 | `dataset.yaml` (Ultralytics) and COCO annotations (`<split>_annotations.json`) for each dataset |
| 8 | SHA-256 checksums and `build_info.json` |

## The two augmented datasets

Both share the **7 transformations** of the naive augmentation of the source paper (one per copy:
`RGBShift ±20`, `RandomBrightnessContrast ±0.2`, `Rotate ±90°`, `RandomRotate90`, horizontal flip,
vertical flip, `RandomCrop 70 %`), the **same budget** (7 copies × 1,244 train images = 8,708 copies) and the
same seeds. Only the allocation of the copies differs:

| Dataset | Allocation of copies |
|---|---|
| `uniform-augmentation-dataset` | 7 copies per image, one per transformation |
| `class_aware-augmentation-dataset` | budget redistributed towards images containing Late blight, Nitrogen or Potassium deficiency (up to 20 copies per image); the cycle of 7 transformations is repeated |

Common options: a copy that is pixel-identical to another copy of the same image is redone (`dedupe`), and a
copy that loses all its boxes is redone (`retry_failed`). The exact configuration is at the top of
`build_dataset.py` (`AUGMENTED_DATASETS`) and is copied into `metadata/build_info.json`.

## Reproducibility

- **Source data**: pinned Tomato-Village commit (`--commit` to choose another one).
- **Seeds**: `--split-seed 42` and `--aug-seed 42` by default; every augmented copy has its own seed,
  derived from (seed, image, transformation, repetition).
- **`--verify`** compares your result with the files in `reference/`: the train/val/test assignment must be
  identical, and the generated labels are compared too. Augmented JPEG images are not compared, because
  their encoding may vary slightly with the OpenCV and libjpeg versions.
- The reference library versions are in `requirements.txt`. With other versions (especially Pillow and
  imagehash for the split, Albumentations for the augmentation), results may differ: `--verify` reports it.

## Repository layout

```
build_dataset.py        entry point
utils/download.py       partial clone of Tomato-Village at a pinned commit
utils/leakage.py        leakage audit and extraction of the source images
utils/split.py          pHash grouping and iterative stratification
utils/augmentation.py   aligned offline augmentation (uniform and class-aware)
utils/yolo2coco.py      YOLO -> COCO conversion
utils/export.py         dataset.yaml, statistics, checksums, environment
reference/              reference split and label checksums used by --verify
notebooks/              YOLO26n and RT-DETRv2 (training and test)
```

## Use with Ultralytics

```python
from ultralytics import YOLO
YOLO("yolo26n.pt").train(data="datasets/uniform-augmentation-dataset/dataset.yaml", epochs=50, imgsz=640)
```

The `path` field of each `dataset.yaml` is absolute: it is written for the machine that ran the build.
If you move the `datasets/` folder, rebuild or edit that field.

## Original data and citation

The images and annotations come from Tomato-Village. This repository does not redistribute them. The original
repository does not state a licence at the time of writing: check it before redistributing the rebuilt data.
If you use these data, cite the original article:


> Gehlot, M., Saxena, R.K. & Gandhi, G.C. "Tomato-Village": a dataset for end-to-end
> tomato disease detection in a real-world environment. *Multimedia Systems* (2023).
> https://doi.org/10.1007/s00530-023-01158-y

> Nzegha Fountsop, A., Fendji Kedieng Ebongue, J. L., Nkenlifack, M. J. A.,
> Ndemaze, W. K. B. & Nana Kouassi, H. M. Tomato-Village-OD: a source-level, stratified
> train/validation/test split of the Tomato-Village object detection dataset
> (Version 2.0.0). Zenodo (2026).
