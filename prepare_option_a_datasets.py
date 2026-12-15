"""
prepare_option_a_datasets.py
============================
Builds clean, leakage-free datasets for Option A (2-Stage Detect-Then-Classify):
  1. dataset_stage1_detect/ : 2-class YOLO detection (0: Healthy, 1: Diseased)
  2. dataset_stage2_classify/: 6-class leaf crop classification combining ds3_agrisense,
     cropped ROIs from ds1 (dataset/), and soybean rust crops from ds4_G8h9jAjMPR.
"""

import os
import glob
import hashlib
import shutil
import cv2
import yaml
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DS1_DIR = os.path.join(BASE_DIR, "dataset")
DS3_DIR = os.path.join(DS1_DIR, "ds3_agrisense")
DS4_DIR = os.path.join(DS1_DIR, "ds4_G8h9jAjMPR")

STAGE1_DIR = os.path.join(BASE_DIR, "dataset_stage1_detect")
STAGE2_DIR = os.path.join(BASE_DIR, "dataset_stage2_classify")

CANONICAL_CLASSES = [
    "Caterpillar_Pest_Attack",  # ds1 idx 0
    "Healthy",                  # ds1 idx 1
    "Rust",                     # ds1 idx 2
    "Spectoria_Brown_Spot",     # ds1 idx 3
    "frog_eye",                 # ds1 idx 4
    "mosaic",                   # ds1 idx 5
]

DS3_TO_CANONICAL = {
    "Soyabean_Caterpillar_and_Semilooper_Pest_Attack": "Caterpillar_Pest_Attack",
    "Soyabean_Healthy": "Healthy",
    "Soyabean_Rust": "Rust",
    "Soyabean_Spectoria_Brown_Spot": "Spectoria_Brown_Spot",
    "Soyabean_Frog_Leaf_Eye": "frog_eye",
    "Soyabean_Mosaic": "mosaic",
}


def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def parse_yolo_box(line):
    parts = list(map(float, line.strip().split()))
    if len(parts) == 5:
        return int(parts[0]), parts[1], parts[2], parts[3], parts[4]
    elif len(parts) > 5:
        cls_id = int(parts[0])
        coords = parts[1:]
        xs = coords[0::2]
        ys = coords[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return cls_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
    return None


def resize_max_edge(img, max_edge=320):
    h, w = img.shape[:2]
    scale = max_edge / max(h, w)
    if scale < 1.0:
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def build_stage1_and_stage2():
    for d in (STAGE1_DIR, STAGE2_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)

    seen_val_test_hashes = set()
    # First collect valid & test hashes from ds1 to guarantee zero train->val/test leakage
    for sp in ("valid", "test"):
        img_dir = os.path.join(DS1_DIR, sp, "images")
        for p in glob.glob(os.path.join(img_dir, "*")):
            seen_val_test_hashes.add(md5_file(p))

    s1_stats = {sp: Counter() for sp in ("train", "valid", "test")}
    s2_stats = {sp: Counter() for sp in ("train", "valid", "test")}

    # Create Stage 2 directories
    for sp in ("train", "valid", "test"):
        for cname in CANONICAL_CLASSES:
            os.makedirs(os.path.join(STAGE2_DIR, sp, cname), exist_ok=True)

    # 1. Process ds1 (dataset/train, valid, test) into Stage 1 (2-class) + Stage 2 (crops)
    for sp in ("train", "valid", "test"):
        s1_img_dir = os.path.join(STAGE1_DIR, sp, "images")
        s1_lbl_dir = os.path.join(STAGE1_DIR, sp, "labels")
        os.makedirs(s1_img_dir, exist_ok=True)
        os.makedirs(s1_lbl_dir, exist_ok=True)

        src_img_dir = os.path.join(DS1_DIR, sp, "images")
        src_lbl_dir = os.path.join(DS1_DIR, sp, "labels")

        for img_path in sorted(glob.glob(os.path.join(src_img_dir, "*"))):
            if sp == "train" and md5_file(img_path) in seen_val_test_hashes:
                continue  # skip exact duplicate leaked image

            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(src_lbl_dir, stem + ".txt")
            if not os.path.exists(lbl_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            ih, iw = img.shape[:2]

            with open(lbl_path, "r") as f:
                lines = [l.strip() for l in f if l.strip()]

            s1_lines = []
            for box_idx, line in enumerate(lines):
                parsed = parse_yolo_box(line)
                if parsed is None:
                    continue
                cls_id, xc, yc, bw, bh = parsed
                if not (0 <= cls_id < len(CANONICAL_CLASSES)):
                    continue

                # Stage 1: Healthy(1) -> 0, all diseases -> 1
                s1_cls = 0 if cls_id == 1 else 1
                s1_lines.append(f"{s1_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                s1_stats[sp][s1_cls] += 1

                # Stage 2: Extract padded crop for 6-class classifier
                pad_w, pad_h = bw * 0.08, bh * 0.08
                x1 = max(0, int((xc - bw / 2.0 - pad_w) * iw))
                y1 = max(0, int((yc - bh / 2.0 - pad_h) * ih))
                x2 = min(iw, int((xc + bw / 2.0 + pad_w) * iw))
                y2 = min(ih, int((yc + bh / 2.0 + pad_h) * ih))
                if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                    crop = resize_max_edge(img[y1:y2, x1:x2], 320)
                    cname = CANONICAL_CLASSES[cls_id]
                    out_crop = os.path.join(STAGE2_DIR, sp, cname, f"ds1_{stem}_b{box_idx}.jpg")
                    cv2.imwrite(out_crop, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    s2_stats[sp][cname] += 1

            if s1_lines:
                shutil.copy2(img_path, os.path.join(s1_img_dir, os.path.basename(img_path)))
                with open(os.path.join(s1_lbl_dir, stem + ".txt"), "w") as f:
                    f.write("\n".join(s1_lines) + "\n")

    # 2. Process ds3_agrisense (2,769 clean images) into Stage 2
    for sp in ("train", "valid", "test"):
        sp_dir = os.path.join(DS3_DIR, sp)
        if not os.path.exists(sp_dir):
            continue
        for src_cls, cname in DS3_TO_CANONICAL.items():
            cdir = os.path.join(sp_dir, src_cls)
            if not os.path.isdir(cdir):
                continue
            for img_path in sorted(glob.glob(os.path.join(cdir, "*"))):
                img = cv2.imread(img_path)
                if img is None:
                    continue
                resized = resize_max_edge(img, 320)
                out_name = f"ds3_{os.path.splitext(os.path.basename(img_path))[0]}.jpg"
                cv2.imwrite(os.path.join(STAGE2_DIR, sp, cname, out_name), resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
                s2_stats[sp][cname] += 1

    # 3. Process ds4_G8h9jAjMPR 'soybean rust' (class 1) into Stage 1 (Diseased=1) + Stage 2 (Rust)
    if os.path.exists(DS4_DIR):
        for sp in ("train", "valid", "test"):
            src_img_dir = os.path.join(DS4_DIR, sp, "images")
            src_lbl_dir = os.path.join(DS4_DIR, sp, "labels")
            if not os.path.exists(src_img_dir):
                continue
            for img_path in sorted(glob.glob(os.path.join(src_img_dir, "*"))):
                stem = os.path.splitext(os.path.basename(img_path))[0]
                lbl_path = os.path.join(src_lbl_dir, stem + ".txt")
                if not os.path.exists(lbl_path):
                    continue
                with open(lbl_path, "r") as f:
                    lines = [l.strip() for l in f if l.strip()]
                parsed_boxes = [parse_yolo_box(l) for l in lines]
                parsed_boxes = [b for b in parsed_boxes if b is not None]
                # Only include images whose annotations are solely soybean rust (class 1 in ds4)
                if not parsed_boxes or any(b[0] != 1 for b in parsed_boxes):
                    continue
                img = cv2.imread(img_path)
                if img is None:
                    continue
                ih, iw = img.shape[:2]
                s1_lines = []
                for box_idx, (_, xc, yc, bw, bh) in enumerate(parsed_boxes):
                    s1_lines.append(f"1 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    s1_stats[sp][1] += 1
                    x1 = max(0, int((xc - bw / 2.0) * iw))
                    y1 = max(0, int((yc - bh / 2.0) * ih))
                    x2 = min(iw, int((xc + bw / 2.0) * iw))
                    y2 = min(ih, int((yc + bh / 2.0) * ih))
                    if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                        crop = resize_max_edge(img[y1:y2, x1:x2], 320)
                        cv2.imwrite(
                            os.path.join(STAGE2_DIR, sp, "Rust", f"ds4_{stem}_b{box_idx}.jpg"),
                            crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 95],
                        )
                        s2_stats[sp]["Rust"] += 1
                shutil.copy2(img_path, os.path.join(STAGE1_DIR, sp, "images", f"ds4_{os.path.basename(img_path)}"))
                with open(os.path.join(STAGE1_DIR, sp, "labels", f"ds4_{stem}.txt"), "w") as f:
                    f.write("\n".join(s1_lines) + "\n")

    # Write Stage 1 data.yaml
    stage1_yaml = {
        "path": STAGE1_DIR.replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": ["Healthy", "Diseased"],
    }
    with open(os.path.join(STAGE1_DIR, "data.yaml"), "w") as f:
        yaml.dump(stage1_yaml, f, default_flow_style=False)

    print("=== STAGE 1 (2-Class Detection: 0=Healthy, 1=Diseased) ===")
    for sp in ("train", "valid", "test"):
        n_imgs = len(os.listdir(os.path.join(STAGE1_DIR, sp, "images")))
        print(f"  {sp}: {n_imgs} images, boxes={dict(s1_stats[sp])}")

    print("\n=== STAGE 2 (6-Class Classification: ds3 + ds1 crops + ds4 rust) ===")
    for sp in ("train", "valid", "test"):
        total = sum(s2_stats[sp].values())
        print(f"  {sp}: {total} total crops -> {dict(sorted(s2_stats[sp].items()))}")


if __name__ == "__main__":
    build_stage1_and_stage2()
