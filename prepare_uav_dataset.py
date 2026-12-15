"""
prepare_uav_dataset.py
======================
ML Pipeline Phase 1 & 2 for UAV_Crop_datasets:
  1. Deduplicates exact MD5 matches (drops cross-class conflicts + within-class repeats)
  2. Performs leakage-free Video-Clip-Grouped train/valid/test splitting
  3. Tiles 4K (3840x2160) drone images into 768x720 canopy tiles (5x3 grid)
  4. Applies Excess Green (ExG) vegetation filtering (>=50% leaf coverage) to remove
     the bare-soil confounder in Healthy_Soyabean and preserve fine lesion details
  5. Exports 256x256 tiles to dataset_uav_tiles/{train,valid,test}/<class>/
     plus split_manifest.json for exact 4K full-frame evaluation.
"""

import os
import re
import json
import hashlib
import shutil
from collections import defaultdict, Counter
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UAV_ROOT = os.path.join(BASE_DIR, "UAV_Crop_datasets")
OUT_ROOT = os.path.join(BASE_DIR, "dataset_uav_tiles")

FOLDER_TO_CLASS = {
    "Healthy_Soyabean": "Healthy",
    "rust": "Rust",
    "Soyabean Semilooper_Pest_Attack": "Semilooper_Pest_Attack",
    "Soyabean_Mosaic": "Soyabean_Mosaic",
}

# Explicit clip-level holdouts (clean single-class DJI clips never seen in train)
VAL_CLIPS = {
    "DJI_20231217154545_0111_D",   # Rust (165)
    "DJI_0068",                    # Semilooper (48)
    "DJI_20240818174930_0028_D",   # Semilooper (52)
    "DJI_20240908125512_0040_D",   # Semilooper (24)
    "DJI_20231216170023_0121_D",   # Soyabean_Mosaic (74)
    "DJI_20240923110852_0104_D",   # Soyabean_Mosaic (7)
}

TEST_CLIPS = {
    "DJI_20231215154914_0105_D",   # Rust (146)
    "DJI_20231230160935_0103_D",   # Rust (36)
    "DJI_0069",                    # Semilooper (38)
    "DJI_0070",                    # Semilooper (81)
    "DJI_20240818175023_0029_D",   # Semilooper (23)
    "DJI_20231218173024_0104_D",   # Soyabean_Mosaic (135)
    "DJI_20240923110457_0103_D",   # Soyabean_Mosaic (7)
}

TILE_COLS = 5
TILE_ROWS = 3
TILE_OUT_SIZE = 256
MIN_VEG_FRACTION = 0.50


def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def extract_clip_id(fname):
    m = re.match(r"^(DJI_\d{8}\d{6}_\d+_[A-Z])", fname)
    if m:
        return m.group(1)
    m2 = re.match(r"^(DJI_\d+)", fname)
    if m2:
        return m2.group(1)
    return "HEALTHY_SEQ"


def natural_sort_key(fname):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", fname)]


def vegetation_fraction(tile_bgr):
    """Computes fraction of green canopy pixels using Excess Green (ExG = 2G - R - B)."""
    b = tile_bgr[:, :, 0].astype(np.int16)
    g = tile_bgr[:, :, 1].astype(np.int16)
    r = tile_bgr[:, :, 2].astype(np.int16)
    exg = (2 * g) - r - b
    mask = (exg > 18) & (g > r) & (g >= b)
    return float(np.mean(mask))


def evenly_sample(items, max_n):
    if len(items) <= max_n:
        return items
    idxs = np.linspace(0, len(items) - 1, max_n, dtype=int)
    return [items[i] for i in idxs]


def build_uav_dataset():
    if os.path.exists(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)
    for sp in ("train", "valid", "test"):
        for cname in FOLDER_TO_CLASS.values():
            os.makedirs(os.path.join(OUT_ROOT, sp, cname), exist_ok=True)

    # 1. Scan & deduplicate by MD5
    hash_to_entries = defaultdict(list)
    for raw_folder, cname in FOLDER_TO_CLASS.items():
        fdir = os.path.join(UAV_ROOT, raw_folder)
        if not os.path.isdir(fdir):
            continue
        for fname in sorted(os.listdir(fdir), key=natural_sort_key):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            fpath = os.path.join(fdir, fname)
            h = md5_file(fpath)
            hash_to_entries[h].append((cname, fname, fpath))

    kept_records = []  # (cname, clip_id, fname, fpath)
    dropped_cross_class = 0
    dropped_within_dup = 0
    for h, entries in hash_to_entries.items():
        classes_in_hash = {e[0] for e in entries}
        if len(classes_in_hash) > 1:
            dropped_cross_class += len(entries)
            continue  # conflicting ground truth across disease classes
        if len(entries) > 1:
            dropped_within_dup += len(entries) - 1
        cname, fname, fpath = entries[0]
        kept_records.append((cname, extract_clip_id(fname), fname, fpath))

    print(
        f"Deduplication: kept={len(kept_records)} images | "
        f"dropped_within_dup={dropped_within_dup} | dropped_cross_class_entries={dropped_cross_class}",
        flush=True,
    )

    # 2. Assign leakage-free splits
    split_records = {"train": [], "valid": [], "test": []}
    healthy_seq = sorted([r for r in kept_records if r[0] == "Healthy"], key=lambda x: natural_sort_key(x[2]))

    # Chronological split with buffer gaps for the single Healthy_Soyabean sequence
    n_h = len(healthy_seq)
    t_end = int(n_h * 0.65)
    v_start = t_end + 8
    v_end = v_start + int(n_h * 0.15)
    te_start = v_end + 6
    split_records["train"].extend(healthy_seq[:t_end])
    split_records["valid"].extend(healthy_seq[v_start:v_end])
    split_records["test"].extend(healthy_seq[te_start:])

    # Clip-grouped split for disease classes
    by_clip = defaultdict(list)
    for rec in kept_records:
        if rec[0] != "Healthy":
            by_clip[rec[1]].append(rec)

    for clip_id, recs in sorted(by_clip.items()):
        if clip_id in VAL_CLIPS:
            split_records["valid"].extend(recs)
        elif clip_id in TEST_CLIPS:
            split_records["test"].extend(recs)
        else:
            split_records["train"].extend(recs)

    # 3. Subsample frames evenly per (split, class, clip) and tile 4K images with ExG filter
    manifest = {"train": [], "valid": [], "test": []}
    tile_stats = {sp: Counter() for sp in ("train", "valid", "test")}
    frame_stats = {sp: Counter() for sp in ("train", "valid", "test")}

    for sp in ("train", "valid", "test"):
        grouped = defaultdict(list)
        for rec in split_records[sp]:
            grouped[(rec[0], rec[1])].append(rec)

        selected_frames = []
        for (cname, clip_id), recs in sorted(grouped.items()):
            recs_sorted = sorted(recs, key=lambda x: natural_sort_key(x[2]))
            if sp == "train":
                cap_n = 140 if cname == "Healthy" else 42
                max_tiles = 8 if cname == "Healthy" else 6
            else:
                cap_n = 45 if cname == "Healthy" else 22
                max_tiles = 9
            sampled = evenly_sample(recs_sorted, cap_n)
            for r in sampled:
                selected_frames.append((r, max_tiles))

        print(f"Tiling {sp}: {len(selected_frames)} selected 4K frames...", flush=True)
        for (cname, clip_id, fname, fpath), max_tiles in selected_frames:
            img = cv2.imread(fpath)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            tw = iw // TILE_COLS
            th = ih // TILE_ROWS

            cand_tiles = []
            for r_idx in range(TILE_ROWS):
                for c_idx in range(TILE_COLS):
                    x1, y1 = c_idx * tw, r_idx * th
                    tile = img[y1 : y1 + th, x1 : x1 + tw]
                    veg = vegetation_fraction(tile)
                    if veg >= MIN_VEG_FRACTION:
                        cand_tiles.append((veg, r_idx, c_idx, tile))

            # Fallback: if whole frame has low vegetation, take top 3 greenest tiles
            if not cand_tiles:
                all_t = []
                for r_idx in range(TILE_ROWS):
                    for c_idx in range(TILE_COLS):
                        x1, y1 = c_idx * tw, r_idx * th
                        tile = img[y1 : y1 + th, x1 : x1 + tw]
                        all_t.append((vegetation_fraction(tile), r_idx, c_idx, tile))
                all_t.sort(key=lambda x: -x[0])
                cand_tiles = all_t[:3]
            else:
                cand_tiles.sort(key=lambda x: -x[0])
                cand_tiles = cand_tiles[:max_tiles]

            stem = os.path.splitext(fname)[0]
            saved_tiles = []
            for veg, r_idx, c_idx, tile in cand_tiles:
                resized = cv2.resize(tile, (TILE_OUT_SIZE, TILE_OUT_SIZE), interpolation=cv2.INTER_AREA)
                out_name = f"{stem}_r{r_idx}c{c_idx}.jpg"
                out_path = os.path.join(OUT_ROOT, sp, cname, out_name)
                cv2.imwrite(out_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 94])
                saved_tiles.append(os.path.join(sp, cname, out_name).replace("\\", "/"))
                tile_stats[sp][cname] += 1

            frame_stats[sp][cname] += 1
            manifest[sp].append({
                "class_name": cname,
                "clip_id": clip_id,
                "source_path": fpath,
                "tiles": saved_tiles,
            })

    with open(os.path.join(OUT_ROOT, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== UAV TILED DATASET SUMMARY ===")
    for sp in ("train", "valid", "test"):
        print(
            f"  {sp:5s}: frames={sum(frame_stats[sp].values()):3d} {dict(sorted(frame_stats[sp].items()))} | "
            f"tiles={sum(tile_stats[sp].values()):4d} {dict(sorted(tile_stats[sp].items()))}"
        )


if __name__ == "__main__":
    build_uav_dataset()
