"""
Defense-Grade LWIR Thermal Dataset Engineering Pipeline for HIT-UAV.

Key Domain Enhancements over Naive YOLO Pipelines:
1. 4-Class Operational Remapping: Removes ambiguous `DontCare` (class 4) labels from supervision.
2. Annular Thermal Background Masking (Train Split Only): Smoothly replaces `DontCare` pixel regions
   with local thermal background statistics (surrounding ring mean/std + feathered Gaussian blend)
   so unlabeled ambiguous blobs do not inject false-negative gradients.
3. Untouched Val/Test Integrity + Ignore-Region Sidecar: Preserves 100% original pixels on Val/Test
   while exporting `DontCare` polygons/boxes to a sidecar JSON for KITTI/VisDrone-style ignore evaluation.
4. Minority-Class (`OtherVehicle`, 83x imbalance) Thermal Copy-Paste & Exposure Oversampling.
5. Optional CLAHE / Thermal Contrast Normalization utilities.
"""

from __future__ import annotations

import glob
import json
import os
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

from thermal_uav import DONTCARE_CLASS_ID, OPERATIONAL_CLASSES


@dataclass
class BoxRecord:
    cls_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_xyxy(self, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
        bw = self.w * img_w
        bh = self.h * img_h
        x1 = int(round((self.xc * img_w) - bw / 2.0))
        y1 = int(round((self.yc * img_h) - bh / 2.0))
        x2 = int(round((self.xc * img_w) + bw / 2.0))
        y2 = int(round((self.yc * img_h) + bh / 2.0))
        return (
            max(0, min(img_w - 1, x1)),
            max(0, min(img_h - 1, y1)),
            max(1, min(img_w, x2)),
            max(1, min(img_h, y2)),
        )

    def to_yolo_line(self) -> str:
        xc = min(1.0, max(0.0, self.xc))
        yc = min(1.0, max(0.0, self.yc))
        w = min(1.0, max(1e-4, self.w))
        h = min(1.0, max(1e-4, self.h))
        return f"{self.cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def read_yolo_labels(label_path: str | Path) -> List[BoxRecord]:
    records: List[BoxRecord] = []
    if not os.path.exists(label_path):
        return records
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                records.append(
                    BoxRecord(
                        cls_id=int(parts[0]),
                        xc=float(parts[1]),
                        yc=float(parts[2]),
                        w=float(parts[3]),
                        h=float(parts[4]),
                    )
                )
    return records


def box_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def mask_dontcare_regions_thermal(
    gray_img: np.ndarray,
    dontcare_boxes: List[BoxRecord],
    valid_boxes: List[BoxRecord],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Inpaint `DontCare` regions in single-channel LWIR imagery using local annular background
    statistics without corrupting overlapping valid ground-truth targets.
    """
    if not dontcare_boxes:
        return gray_img

    out = gray_img.copy()
    h, w = out.shape[:2]

    # Build a protection mask for valid targets so we never erase real objects
    protect_mask = np.zeros((h, w), dtype=bool)
    for vb in valid_boxes:
        vx1, vy1, vx2, vy2 = vb.to_xyxy(w, h)
        protect_mask[vy1:vy2, vx1:vx2] = True

    for db in dontcare_boxes:
        x1, y1, x2, y2 = db.to_xyxy(w, h)
        if x2 <= x1 or y2 <= y1:
            continue

        # Extract 8-pixel surrounding annular border to estimate local thermal background
        pad = 8
        ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
        ox2, oy2 = min(w, x2 + pad), min(h, y2 + pad)

        ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        ring_mask[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = False
        ring_pixels = out[oy1:oy2, ox1:ox2][ring_mask]

        if ring_pixels.size > 8:
            bg_mean = float(np.median(ring_pixels))
            bg_std = float(min(12.0, max(2.0, np.std(ring_pixels) * 0.6)))
        else:
            bg_mean = float(np.median(out))
            bg_std = 5.0

        patch_h, patch_w = y2 - y1, x2 - x1
        synth_patch = rng.normal(loc=bg_mean, scale=bg_std, size=(patch_h, patch_w))
        synth_patch = cv2.GaussianBlur(synth_patch.astype(np.float32), (3, 3), 0.8)
        synth_patch = np.clip(synth_patch, 0, 255).astype(np.uint8)

        region_protect = protect_mask[y1:y2, x1:x2]
        current_region = out[y1:y2, x1:x2]
        out[y1:y2, x1:x2] = np.where(region_protect, current_region, synth_patch)

    return out


def apply_thermal_clahe(gray_img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Adaptive local contrast enhancement tailored for low-contrast LWIR thermal frames."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(gray_img)


def build_clean_thermal_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    oversample_rare_factor: int = 3,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Transform raw 5-class HIT-UAV dataset into an engineered 4-class defense dataset:
    - Train: DontCare masked with annular thermal stats + minority `OtherVehicle` oversampling & Copy-Paste.
    - Val & Test: 100% unmodified image pixels, clean 4-class labels, plus `ignore_regions.json` sidecar.
    """
    raw_root = Path(raw_root)
    output_root = Path(output_root)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    if output_root.exists():
        shutil.rmtree(output_root)

    summary: Dict[str, object] = {"splits": {}, "dontcare_masked_train_boxes": 0, "oversampled_frames": 0}
    ignore_sidecar: Dict[str, Dict[str, List[List[int]]]] = {"val": {}, "test": {}}

    # Collect clean OtherVehicle (cls 3) patches from train for thermal Copy-Paste augmentation
    rare_patches: List[Tuple[np.ndarray, float, float]] = []
    rare_train_records: List[Tuple[Path, List[BoxRecord], List[BoxRecord]]] = []

    for split in ["train", "val", "test"]:
        out_img_dir = output_root / "images" / split
        out_lbl_dir = output_root / "labels" / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(glob.glob(str(raw_root / "images" / split / "*.jpg")))
        cls_counter: Counter = Counter()
        dontcare_count = 0

        for img_path_str in img_paths:
            img_path = Path(img_path_str)
            lbl_path = raw_root / "labels" / split / f"{img_path.stem}.txt"
            all_boxes = read_yolo_labels(lbl_path)

            valid_boxes = [b for b in all_boxes if b.cls_id in OPERATIONAL_CLASSES]
            dontcare_boxes = [b for b in all_boxes if b.cls_id == DONTCARE_CLASS_ID]
            dontcare_count += len(dontcare_boxes)

            for vb in valid_boxes:
                cls_counter[vb.cls_id] += 1

            dst_img = out_img_dir / img_path.name
            dst_lbl = out_lbl_dir / f"{img_path.stem}.txt"

            if split == "train":
                gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if dontcare_boxes:
                    gray = mask_dontcare_regions_thermal(gray, dontcare_boxes, valid_boxes, rng)
                    summary["dontcare_masked_train_boxes"] = int(summary["dontcare_masked_train_boxes"]) + len(
                        dontcare_boxes
                    )
                cv2.imwrite(str(dst_img), gray, [cv2.IMWRITE_JPEG_QUALITY, 98])

                # Harvest clean OtherVehicle patches & track rare frames for targeted oversampling
                has_rare = any(b.cls_id == 3 for b in valid_boxes)
                if has_rare:
                    rare_train_records.append((dst_img, valid_boxes, dontcare_boxes))
                    h, w = gray.shape[:2]
                    for vb in valid_boxes:
                        if vb.cls_id == 3:
                            x1, y1, x2, y2 = vb.to_xyxy(w, h)
                            if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                                rare_patches.append((gray[y1:y2, x1:x2].copy(), vb.w, vb.h))
            else:
                # Val & Test: strict pixel preservation
                shutil.copy2(img_path, dst_img)
                if dontcare_boxes:
                    gray_hdr = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    ih, iw = gray_hdr.shape[:2]
                    ignore_sidecar[split][img_path.name] = [list(db.to_xyxy(iw, ih)) for db in dontcare_boxes]

            with open(dst_lbl, "w", encoding="utf-8") as f:
                for vb in valid_boxes:
                    f.write(vb.to_yolo_line() + "\n")

        summary["splits"][split] = {
            "images": len(img_paths),
            "class_counts": {OPERATIONAL_CLASSES[k]: int(cls_counter[k]) for k in sorted(OPERATIONAL_CLASSES)},
            "dontcare_removed": dontcare_count,
        }

    # Minority-class (`OtherVehicle`) targeted thermal oversampling + local Copy-Paste in train split
    if oversample_rare_factor > 1 and rare_train_records:
        train_img_dir = output_root / "images" / "train"
        train_lbl_dir = output_root / "labels" / "train"
        added_frames = 0
        added_other_vehicles = 0

        for copy_idx in range(oversample_rare_factor - 1):
            for src_img_path, vboxes, _ in rare_train_records:
                gray = cv2.imread(str(src_img_path), cv2.IMREAD_GRAYSCALE)
                h, w = gray.shape[:2]
                aug_boxes = [BoxRecord(b.cls_id, b.xc, b.yc, b.w, b.h) for b in vboxes]

                # Horizontal flip on odd copies
                if copy_idx % 2 == 0:
                    gray = cv2.flip(gray, 1)
                    aug_boxes = [BoxRecord(b.cls_id, 1.0 - b.xc, b.yc, b.w, b.h) for b in aug_boxes]

                # Subtle LWIR sensor gain/offset drift simulation (+-6% thermal gain, +-4 offset)
                gain = float(rng.uniform(0.94, 1.06))
                offset = float(rng.uniform(-4.0, 4.0))
                gray = np.clip(gray.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)

                # Attempt 1 clean non-overlapping thermal Copy-Paste of an OtherVehicle patch
                if rare_patches:
                    patch, pw_norm, ph_norm = py_rng.choice(rare_patches)
                    ph, pw = patch.shape[:2]
                    existing_xyxy = [b.to_xyxy(w, h) for b in aug_boxes]
                    for _ in range(15):
                        px1 = int(rng.integers(8, max(9, w - pw - 8)))
                        py1 = int(rng.integers(int(h * 0.2), max(int(h * 0.2) + 1, h - ph - 8)))
                        cand = (px1, py1, px1 + pw, py1 + ph)
                        if all(box_iou_xyxy(cand, ex) == 0.0 for ex in existing_xyxy):
                            # Match local background baseline offset gently at border
                            target_roi = gray[py1 : py1 + ph, px1 : px1 + pw].astype(np.float32)
                            p_float = patch.astype(np.float32)
                            # Feathered elliptical alpha blend so edges don't create artificial rectangle artifacts
                            yy, xx = np.ogrid[:ph, :pw]
                            cy, cx = ph / 2.0, pw / 2.0
                            dist = np.sqrt(((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2)
                            alpha = np.clip(1.35 - dist, 0.25, 1.0).astype(np.float32)
                            blended = np.clip(alpha * p_float + (1.0 - alpha) * target_roi, 0, 255).astype(np.uint8)
                            gray[py1 : py1 + ph, px1 : px1 + pw] = blended
                            aug_boxes.append(
                                BoxRecord(
                                    cls_id=3,
                                    xc=(px1 + pw / 2.0) / w,
                                    yc=(py1 + ph / 2.0) / h,
                                    w=pw / float(w),
                                    h=ph / float(h),
                                )
                            )
                            break

                aug_stem = f"{src_img_path.stem}_aug{copy_idx}"
                cv2.imwrite(str(train_img_dir / f"{aug_stem}.jpg"), gray, [cv2.IMWRITE_JPEG_QUALITY, 98])
                with open(train_lbl_dir / f"{aug_stem}.txt", "w", encoding="utf-8") as f:
                    for ab in aug_boxes:
                        f.write(ab.to_yolo_line() + "\n")
                        if ab.cls_id == 3:
                            added_other_vehicles += 1
                added_frames += 1

        summary["oversampled_frames"] = added_frames
        summary["added_other_vehicle_instances"] = added_other_vehicles

    # Write sidecar ignore regions & dataset summary
    with open(output_root / "ignore_regions.json", "w", encoding="utf-8") as f:
        json.dump(ignore_sidecar, f, indent=2)

    dataset_yaml = {
        "path": str(output_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(OPERATIONAL_CLASSES),
        "names": OPERATIONAL_CLASSES,
    }
    yaml_path = output_root / "hit_uav_4cls.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, sort_keys=False)

    with open(output_root / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
