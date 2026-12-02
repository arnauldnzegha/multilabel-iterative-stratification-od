"""Leakage-free train/val/test split: pHash grouping of near-duplicates + iterative stratification.

Faithful port of the "Split target 70/15/15" cell of the original notebook (8 steps):
  1. pHash of each source image;
  2. union-find grouping (Hamming distance <= THRESHOLD);
  3. clean-up with complete linkage (breaks transitive chaining) + known false positives;
  4. per-image and per-group class statistics;
  5. outlier image detection (mean + k * std) + sensitivity analysis on k;
  6. allocation of GROUPS: outliers -> train, then iterative stratification (Sechidis et al., 2011);
  7. audit (distribution, leakage, density, coverage, stability across seeds);
  8. CSV exports.
"""

from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

THRESHOLD = 8                                    # pHash threshold (Hamming distance)
RARE_CLASSES = {"Potassium deficiency", "Nitrogen deficiency"}   # display only
N_STD_OUTLIER = 7
K_SENSITIVITY = [7.0, 7.5, 7.9, 8.0, 8.5, 9.0, 9.5, 10.0]
KNOWN_FALSE_POSITIVES = [("Jaipur_Pots (500).jpg", "Jaipur_Pots (643).jpg")]
CHECK_IMAGES = ["Jodhpur_Land (31).jpg", "Jodhpur_Land (32).jpg", "Jodhpur_Land (48).jpg"]
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = list(TARGET_RATIOS)
STABILITY_SEEDS = [0, 1, 2, 3, 4, 42, 123, 2024, 7, 99]


def pack_hashes(hashes: list) -> np.ndarray:
    """64-bit ImageHash objects -> uint64 array."""
    return np.array([int(str(h), 16) for h in hashes], dtype=np.uint64)


def hamming(one: np.uint64, many: np.ndarray) -> np.ndarray:
    return np.bitwise_count(np.bitwise_xor(many, one))


def run_split(images_dir: Path, labels_dir: Path, out_dir: Path, class_names: list[str],
              seed: int = 42, threshold: int = THRESHOLD, n_std_outlier: float = N_STD_OUTLIER,
              ratios: dict | None = None, false_positives: list | None = None,
              check_images: list | None = None, extensions: tuple = (".jpg",)) -> dict:
    """The defaults reproduce the Tomato-Village split; other datasets pass their own values.
    Returns {"image_to_split": {filename: split}, "summary": {...}} and writes the CSV files to out_dir."""
    images_dir, labels_dir, out_dir = Path(images_dir), Path(labels_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ratios = TARGET_RATIOS if ratios is None else ratios
    false_positives = KNOWN_FALSE_POSITIVES if false_positives is None else false_positives
    check_images = CHECK_IMAGES if check_images is None else check_images

    # ── 1. pHash ─────────────────────────────────────────────────────────────────────────────
    print("  Step 1/8 — Perceptual hashes...")
    hashes = {}
    for p in sorted(p for ext in extensions for p in images_dir.glob(f"*{ext}")):
        try:
            with Image.open(p) as im:
                hashes[p.name] = imagehash.phash(im)
        except Exception as e:  # noqa: BLE001
            print(f"    Error on {p.name}: {e}")
    others = [p.name for p in images_dir.iterdir()
              if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.suffix not in extensions]
    if others:
        print(f"    [WARNING] {len(others)} non-.jpg image(s) ignored by the split (as in the original notebook).")
    image_names = sorted(hashes)
    total_images = len(image_names)
    print(f"    {total_images} images hashed")

    # ── 2. Union-find ────────────────────────────────────────────────────────────────────────
    print("  Step 2/8 — Initial grouping (union-find)...")
    parent = {n: n for n in image_names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    bits = pack_hashes([hashes[n] for n in image_names])
    for i in range(total_images - 1):
        # same pairs, in the same order, as a double Python loop, but usable on large datasets
        for j in np.flatnonzero(hamming(bits[i], bits[i + 1:]) <= threshold) + i + 1:
            pa, pb = find(image_names[i]), find(image_names[j])
            if pa != pb:
                parent[pa] = pb
    raw_groups = defaultdict(list)
    for n in image_names:
        raw_groups[find(n)].append(n)
    print(f"    {len(raw_groups)} raw groups")

    # ── 3. Clean-up ──────────────────────────────────────────────────────────────────────────
    print("  Step 3/8 — Clean-up (complete linkage + known false positives)...")

    def resplit(filenames):
        n = len(filenames)
        if n <= 1:
            return [list(filenames)]
        dm = np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            dm[i, j] = dm[j, i] = hashes[filenames[i]] - hashes[filenames[j]]
        ids = fcluster(linkage(squareform(dm), method="complete"), t=threshold, criterion="distance")
        sub = defaultdict(list)
        for f, c in zip(filenames, ids):
            sub[c].append(f)
        return [sorted(v) for v in sub.values()]

    clean_groups = []
    for root in sorted(raw_groups):
        clean_groups.extend(resplit(sorted(raw_groups[root])))
    for fp_a, fp_b in false_positives:
        for g in clean_groups:
            if fp_a in g and fp_b in g:
                g.remove(fp_b)
                clean_groups.append([fp_b])
                print(f"    False positive separated: {fp_a} / {fp_b}")
                break
    clean_groups.sort(key=lambda g: g[0])
    n_families = sum(1 for g in clean_groups if len(g) > 1)
    print(f"    {len(clean_groups)} clean groups, including {n_families} near-duplicate families")

    # ── 4. Class statistics ──────────────────────────────────────────────────────────────────
    print("  Step 4/8 — Class statistics...")

    def image_classes(fname):
        counts = defaultdict(int)
        lf = labels_dir / (Path(fname).stem + ".txt")
        if lf.exists():
            for line in lf.read_text().splitlines():
                parts = line.strip().split()
                if parts:
                    counts[int(float(parts[0]))] += 1
        return dict(counts)

    per_image = {f: image_classes(f) for f in image_names}
    image_to_gid, group_info = {}, []
    for gid, files in enumerate(clean_groups):
        cc = defaultdict(int)
        for f in files:
            image_to_gid[f] = gid
            for c, n in per_image[f].items():
                cc[c] += n
        group_info.append({"gid": gid, "filenames": files, "class_counts": dict(cc), "n_boxes": sum(cc.values())})
    total_class_counts = defaultdict(int)
    for g in group_info:
        for c, n in g["class_counts"].items():
            total_class_counts[c] += n
    total_boxes = sum(total_class_counts.values())
    print(f"    {total_boxes} boxes, {total_boxes / max(total_images, 1):.2f} boxes/image")

    # ── 5. Outliers ──────────────────────────────────────────────────────────────────────────
    print("  Step 5/8 — Outlier images (mean + k * std, ddof=0)...")
    stats = {}
    for c in range(len(class_names)):
        vals = [cnt[c] for cnt in per_image.values() if cnt.get(c, 0) > 0]
        if len(vals) >= 2:
            stats[c] = (float(np.mean(vals)), float(np.std(vals)))

    def detect(k):
        imgs, details = set(), []
        for f, counts in per_image.items():
            for c, n in counts.items():
                if c in stats:
                    m, s = stats[c]
                    if s > 0 and n > m + k * s:
                        imgs.add(f)
                        details.append({"filename": f, "class": class_names[c], "count": n,
                                        "mean": round(m, 3), "std": round(s, 3),
                                        "threshold": round(m + k * s, 2), "z_score": round((n - m) / s, 2)})
        return imgs, details

    sensitivity_rows = []
    for k in K_SENSITIVITY:
        imgs, _ = detect(k)
        sensitivity_rows.append({"k": k, "n_outliers": len(imgs), "images": ";".join(sorted(imgs))})
        print(f"    k = {k:>4} -> {len(imgs)} image(s){'  <- selected' if k == n_std_outlier else ''}")
    outliers, outlier_details = detect(n_std_outlier)
    for d in sorted(outlier_details, key=lambda x: -x["z_score"]):
        print(f"    {d['filename']} — {d['class']}: {d['count']} (threshold {d['threshold']}, z={d['z_score']})")
    for g in group_info:
        g["contains_outlier"] = any(f in outliers for f in g["filenames"])
    for f in check_images:
        if f in image_to_gid:
            g = group_info[image_to_gid[f]]
            print(f"    {f} -> group {g['gid']} ({len(g['filenames'])} image(s))")

    # ── 6. Allocation ────────────────────────────────────────────────────────────────────────
    def allocate(sd):
        rng = np.random.default_rng(sd)
        assignment = {}
        totals = {s: defaultdict(int) for s in SPLITS}
        n_img = {s: 0 for s in SPLITS}
        target_cls = {s: {c: ratios[s] * total_class_counts[c] for c in total_class_counts} for s in SPLITS}
        target_img = {s: ratios[s] * total_images for s in SPLITS}

        def assign(g, s):
            assignment[g["gid"]] = s
            n_img[s] += len(g["filenames"])
            for c, n in g["class_counts"].items():
                totals[s][c] += n

        def demand(s):
            return target_img[s] - n_img[s]

        for g in group_info:                      # 6a. outlier groups -> train
            if g["contains_outlier"]:
                assign(g, "train")
        remaining = [g for g in group_info if g["gid"] not in assignment]
        while remaining:                          # 6b. iterative stratification
            remaining_per_class = defaultdict(int)
            for g in remaining:
                for c in g["class_counts"]:
                    remaining_per_class[c] += 1
            if not remaining_per_class:
                order = list(remaining)
                rng.shuffle(order)
                for g in order:
                    assign(g, max(SPLITS, key=demand))
                break
            mn = min(remaining_per_class.values())
            target_class = min(c for c, v in remaining_per_class.items() if v == mn)
            candidates = [g for g in remaining if target_class in g["class_counts"]]
            rng.shuffle(candidates)
            for g in candidates:
                deficits = {s: target_cls[s][target_class] - totals[s].get(target_class, 0) for s in SPLITS}
                best = max(deficits.values())
                tied = [s for s in SPLITS if np.isclose(deficits[s], best)]
                assign(g, max(tied, key=demand))
            ids = {g["gid"] for g in candidates}
            remaining = [g for g in remaining if g["gid"] not in ids]
        return assignment, totals, n_img

    def summarize(totals, n_img):
        max_dev = max((abs(totals[s].get(c, 0) / tot - ratios[s])
                       for s in SPLITS for c, tot in total_class_counts.items() if tot > 0), default=0.0)
        density = {s: sum(totals[s].values()) / max(n_img[s], 1) for s in SPLITS}
        share = {s: n_img[s] / total_images for s in SPLITS}
        return max_dev, density, share

    print(f"  Step 6/8 — Group allocation (seed {seed})...")
    assignment, totals, n_img = allocate(seed)
    assert len(assignment) == len(group_info), "Some groups were not allocated"

    # ── 7. Audit ─────────────────────────────────────────────────────────────────────────────
    print("  Step 7/8 — Audit")
    image_to_split = {f: assignment[g["gid"]] for g in group_info for f in g["filenames"]}
    leak = sum(1 for g in group_info if len({image_to_split[f] for f in g["filenames"]}) > 1)
    assert leak == 0, "A pHash group is spread over several splits"
    max_dev, density, share = summarize(totals, n_img)
    for s in SPLITS:
        print(f"    {s:<5} : {n_img[s]} images ({share[s]:.1%}), density {density[s]:.2f} boxes/image")
    print(f"    Max deviation from target (classes x splits): {max_dev:.2%} | leaking groups: {leak}")
    coverage_warnings = []
    for c, name in enumerate(class_names):
        if total_class_counts.get(c, 0) == 0:
            continue
        for s in SPLITS:
            v = totals[s].get(c, 0)
            if v < 5:
                coverage_warnings.append({"class": name, "split": s, "count": v})
    print(f"    Coverage warnings (< 5 instances): {len(coverage_warnings)}")
    stability_rows = []
    for sd in STABILITY_SEEDS:
        _, t2, n2 = allocate(sd)
        md, dn, sh = summarize(t2, n2)
        stability_rows.append({"seed": sd, **{f"img_share_{s}": round(sh[s], 4) for s in SPLITS},
                               **{f"density_{s}": round(dn[s], 3) for s in SPLITS},
                               "max_class_deviation": round(md, 4)})

    # ── 8. Exports ───────────────────────────────────────────────────────────────────────────
    print(f"  Step 8/8 — Exports to {out_dir}")
    with open(out_dir / "split_assignment_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "split", "group_id", "n_boxes"])
        for fn in image_names:
            w.writerow([fn, image_to_split[fn], image_to_gid[fn], sum(per_image[fn].values())])
    with open(out_dir / "groups_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "split", "n_images", "n_boxes", "contains_outlier", "filenames"]
                   + [f"n_{c.replace(' ', '_')}" for c in class_names])
        for g in group_info:
            w.writerow([g["gid"], assignment[g["gid"]], len(g["filenames"]), g["n_boxes"], g["contains_outlier"],
                        ";".join(g["filenames"])] + [g["class_counts"].get(c, 0) for c in range(len(class_names))])
    _write_dicts(out_dir / "outlier_images_final.csv",
                 ["filename", "class", "count", "mean", "std", "threshold", "z_score"], outlier_details)
    _write_dicts(out_dir / "outlier_k_sensitivity.csv", ["k", "n_outliers", "images"], sensitivity_rows)
    with open(out_dir / "split_class_counts_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [f"{s}_count" for s in SPLITS] + [f"{s}_share" for s in SPLITS] + ["total"])
        for c, name in enumerate(class_names):
            tot = total_class_counts.get(c, 0)
            counts = [totals[s].get(c, 0) for s in SPLITS]
            w.writerow([name] + counts + [round(x / tot, 4) if tot else 0 for x in counts] + [tot])
    _write_dicts(out_dir / "split_stability_seeds.csv", list(stability_rows[0].keys()), stability_rows)
    _write_dicts(out_dir / "coverage_warnings_final.csv", ["class", "split", "count"], coverage_warnings)

    summary = {
        "seed": seed, "phash_threshold": threshold, "outlier_k": n_std_outlier,
        "n_images": total_images, "n_groups": len(clean_groups), "n_near_duplicate_families": n_families,
        "n_outlier_images": len(outliers), "n_boxes": total_boxes,
        "images_per_split": dict(n_img), "max_class_deviation": round(max_dev, 4),
        "leaking_groups": leak, "coverage_warnings": len(coverage_warnings),
    }
    return {"image_to_split": image_to_split, "summary": summary}


def _write_dicts(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
