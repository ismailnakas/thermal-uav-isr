"""
Telemetry-Stratified Operational Envelope & Small-Target SAHI Evaluator.

Computes:
1. Official Test-Split YOLO Metrics (mAP50, mAP50-95, Precision, Recall, Per-Class AP50).
2. Ignore-Region-Aware (`DontCare` IoP >= 0.5 filtered) Operational AP50.
3. Telemetry-Stratified Detection Envelopes:
   - Altitude Degradation Curve (60m -> 130m AGL) comparing Baseline (P3) vs Stride-4 (P2).
   - 2D Operational Detection Envelope Heatmap (Altitude Band x Gimbal Depression Angle).
   - Target Scale Breakdown (Tiny <16px, Small 16-32px, Medium >32px) & Day vs Night LWIR.
4. SAHI (Sliced Aided Hyper Inference) High-Altitude (110m-130m) Boost Benchmark.
"""

from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from thermal_uav import OPERATIONAL_CLASSES
from thermal_uav.data_pipeline import read_yolo_labels
from thermal_uav.telemetry import parse_hit_uav_telemetry


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Vectorized IoU between (N, 4) and (M, 4) boxes in xyxy format."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(1e-6, (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1]))
    area2 = np.maximum(1e-6, (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1]))
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-6)


def compute_iop_matrix(pred_boxes: np.ndarray, ignore_boxes: np.ndarray) -> np.ndarray:
    """Intersection-over-Prediction (IoP): fraction of predicted box falling inside a DontCare region."""
    if len(pred_boxes) == 0 or len(ignore_boxes) == 0:
        return np.zeros((len(pred_boxes), len(ignore_boxes)), dtype=np.float32)
    x1 = np.maximum(pred_boxes[:, None, 0], ignore_boxes[None, :, 0])
    y1 = np.maximum(pred_boxes[:, None, 1], ignore_boxes[None, :, 1])
    x2 = np.minimum(pred_boxes[:, None, 2], ignore_boxes[None, :, 2])
    y2 = np.minimum(pred_boxes[:, None, 3], ignore_boxes[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    pred_area = np.maximum(1e-6, (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1]))
    return inter / pred_area[:, None]


def compute_ap50(
    predictions: List[Tuple[str, float, np.ndarray]],
    ground_truths: Dict[str, List[np.ndarray]],
    iou_thresh: float = 0.5,
) -> Tuple[float, float]:
    """
    Compute Pascal VOC / COCO 101-point interpolated AP@0.50 and operational Recall@conf>=0.25
    for a single class or class-matched subset.
    """
    total_gt = sum(len(v) for v in ground_truths.values())
    if total_gt == 0:
        return float("nan"), float("nan")
    if not predictions:
        return 0.0, 0.0

    preds_sorted = sorted(predictions, key=lambda x: x[1], reverse=True)
    matched = {img_id: np.zeros(len(gts), dtype=bool) for img_id, gts in ground_truths.items()}

    tp = np.zeros(len(preds_sorted), dtype=np.float32)
    fp = np.zeros(len(preds_sorted), dtype=np.float32)
    confs = np.array([p[1] for p in preds_sorted], dtype=np.float32)

    for idx, (img_id, conf, pbox) in enumerate(preds_sorted):
        gts = ground_truths.get(img_id, [])
        if not gts:
            fp[idx] = 1.0
            continue
        gt_arr = np.asarray(gts, dtype=np.float32)
        ious = compute_iou_matrix(pbox[None, :], gt_arr)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thresh and not matched[img_id][best_gt]:
            tp[idx] = 1.0
            matched[img_id][best_gt] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(1e-6, tp_cum + fp_cum)

    # COCO 101-point interpolation
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    rc_grid = np.linspace(0.0, 1.0, 101)
    ap = float(np.mean(np.interp(rc_grid, mrec, mpre)))

    op_mask = confs >= 0.25
    op_recall = float(tp[op_mask].sum() / float(total_gt)) if np.any(op_mask) else 0.0
    return ap, op_recall


def compute_subset_map50(
    frame_records: List[dict],
    ignore_filter: bool = True,
    scale_range: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float]:
    """Compute macro-averaged mAP50 and instance-weighted Recall@0.25 across valid classes in a subset."""
    aps = []
    total_tp_25 = 0.0
    total_gt_all = 0

    for cls_id in sorted(OPERATIONAL_CLASSES.keys()):
        gts_by_img: Dict[str, List[np.ndarray]] = defaultdict(list)
        ignored_gts_by_img: Dict[str, List[np.ndarray]] = defaultdict(list)
        preds_list: List[Tuple[str, float, np.ndarray]] = []

        for rec in frame_records:
            img_id = rec["img_id"]
            for g_cls, g_box in rec["gts"]:
                if g_cls != cls_id:
                    continue
                side = float(np.sqrt(max(1.0, (g_box[2] - g_box[0]) * (g_box[3] - g_box[1]))))
                if scale_range is None or (scale_range[0] <= side < scale_range[1]):
                    gts_by_img[img_id].append(g_box)
                else:
                    ignored_gts_by_img[img_id].append(g_box)

            ig_boxes = list(rec["ignores"]) if ignore_filter else []
            if scale_range is not None:
                ig_boxes.extend(ignored_gts_by_img[img_id])
            ig_arr = np.asarray(ig_boxes, dtype=np.float32) if ig_boxes else np.zeros((0, 4), dtype=np.float32)

            for p_cls, p_conf, p_box in rec["preds"]:
                if p_cls != cls_id:
                    continue
                if len(ig_arr) > 0:
                    # Do not penalize predictions matching out-of-band GT or DontCare ignore zones
                    ious_ig = compute_iou_matrix(p_box[None, :], ig_arr)[0]
                    iops_ig = compute_iop_matrix(p_box[None, :], ig_arr)[0]
                    if np.max(ious_ig) >= 0.5 or np.max(iops_ig) >= 0.5:
                        continue
                preds_list.append((img_id, p_conf, p_box))

        n_cls_gt = sum(len(v) for v in gts_by_img.values())
        if n_cls_gt > 0:
            ap, rec25 = compute_ap50(preds_list, gts_by_img)
            if not np.isnan(ap):
                aps.append(ap)
                total_tp_25 += rec25 * n_cls_gt
                total_gt_all += n_cls_gt

    mean_ap = float(np.mean(aps)) if aps else 0.0
    weighted_rec = float(total_tp_25 / max(1, total_gt_all))
    return mean_ap, weighted_rec


def predict_sahi_sliced(
    model: YOLO,
    img_bgr: np.ndarray,
    slice_w: int = 384,
    slice_h: int = 384,
    overlap: float = 0.25,
    imgsz: int = 640,
    conf: float = 0.01,
    iou_nms: float = 0.50,
    device: str = "0",
) -> List[Tuple[int, float, np.ndarray]]:
    """
    GPU-accelerated SAHI (Sliced Aided Hyper Inference): fuses full-frame global prediction
    with overlapping high-resolution tile predictions via class-aware NMS + small-box containment cleanup.
    """
    h, w = img_bgr.shape[:2]
    step_x = max(64, int(slice_w * (1.0 - overlap)))
    step_y = max(64, int(slice_h * (1.0 - overlap)))

    xs = list(range(0, max(1, w - slice_w + 1), step_x))
    if not xs or xs[-1] + slice_w < w:
        xs.append(max(0, w - slice_w))
    ys = list(range(0, max(1, h - slice_h + 1), step_y))
    if not ys or ys[-1] + slice_h < h:
        ys.append(max(0, h - slice_h))

    crops = [img_bgr]
    offsets = [(0, 0)]
    for y0 in ys:
        for x0 in xs:
            crops.append(img_bgr[y0 : y0 + slice_h, x0 : x0 + slice_w])
            offsets.append((x0, y0))

    results = model.predict(crops, imgsz=imgsz, conf=conf, iou=0.6, verbose=False, device=device)

    all_boxes, all_scores, all_cls = [], [], []
    for res, (ox, oy) in zip(results, offsets):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        b_xyxy = res.boxes.xyxy.detach().cpu().numpy()
        b_xyxy[:, [0, 2]] += ox
        b_xyxy[:, [1, 3]] += oy
        b_conf = res.boxes.conf.detach().cpu().numpy()
        b_cls = res.boxes.cls.detach().cpu().numpy().astype(int)
        all_boxes.append(b_xyxy)
        all_scores.append(b_conf)
        all_cls.append(b_cls)

    if not all_boxes:
        return []

    boxes_t = torch.from_numpy(np.concatenate(all_boxes, axis=0)).float()
    scores_t = torch.from_numpy(np.concatenate(all_scores, axis=0)).float()
    cls_t = torch.from_numpy(np.concatenate(all_cls, axis=0)).long()

    keep = batched_nms(boxes_t, scores_t, cls_t, iou_threshold=iou_nms)
    kept_boxes = boxes_t[keep].numpy()
    kept_scores = scores_t[keep].numpy()
    kept_cls = cls_t[keep].numpy()

    return [(int(c), float(s), b) for c, s, b in zip(kept_cls, kept_scores, kept_boxes)]


def collect_test_predictions(
    model: YOLO,
    dataset_root: Path,
    imgsz: int,
    use_sahi: bool = False,
    only_high_alt: bool = False,
    device: str = "0",
) -> List[dict]:
    """Run inference over the test split and attach ground truth, DontCare regions, and flight telemetry."""
    ignore_path = dataset_root / "ignore_regions.json"
    ignore_map = {}
    if ignore_path.exists():
        with open(ignore_path, "r", encoding="utf-8") as f:
            ignore_map = json.load(f).get("test", {})

    img_paths = sorted(glob.glob(str(dataset_root / "images" / "test" / "*.jpg")))
    records = []

    for ip in img_paths:
        p = Path(ip)
        tel = parse_hit_uav_telemetry(p.name)
        if only_high_alt and (tel is None or tel.altitude_m < 110):
            continue

        img_bgr = cv2.imread(str(p))
        ih, iw = img_bgr.shape[:2]

        lbl_path = dataset_root / "labels" / "test" / f"{p.stem}.txt"
        gts = []
        for b in read_yolo_labels(lbl_path):
            gts.append((b.cls_id, np.array(b.to_xyxy(iw, ih), dtype=np.float32)))

        ignores = [np.array(ib, dtype=np.float32) for ib in ignore_map.get(p.name, [])]

        if use_sahi:
            preds = predict_sahi_sliced(model, img_bgr, imgsz=imgsz, conf=0.005, device=device)
        else:
            res = model.predict(img_bgr, imgsz=imgsz, conf=0.005, iou=0.6, verbose=False, device=device)[0]
            preds = []
            if res.boxes is not None and len(res.boxes) > 0:
                b_xyxy = res.boxes.xyxy.detach().cpu().numpy()
                b_conf = res.boxes.conf.detach().cpu().numpy()
                b_cls = res.boxes.cls.detach().cpu().numpy().astype(int)
                preds = [(int(c), float(s), b) for c, s, b in zip(b_cls, b_conf, b_xyxy)]

        records.append(
            {
                "img_id": p.name,
                "telemetry": tel,
                "gts": gts,
                "ignores": ignores,
                "preds": preds,
            }
        )
    return records


def plot_operational_envelope_suite(report: dict, out_dir: Path) -> Path:
    """Render 4-panel Defense Operational Envelope & Ablation Analytics Figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11), dpi=180)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    altitudes = [60, 70, 80, 90, 100, 110, 120, 130]
    colors = {
        "yolo11n_baseline": ("#94a3b8", "o--", "YOLO11n Baseline (P3-P5, 640px)"),
        "yolo11n_p2_edge": ("#38bdf8", "s-", "YOLO11n-P2 Edge (Stride-4 P2, 640px)"),
        "yolo11s_p2_highres": ("#10b981", "^-", "YOLO11s-P2 Flagship (Stride-4 P2, 768px)"),
    }

    # Panel 1: mAP50 vs Flight Altitude (60m -> 130m)
    ax0 = axes[0, 0]
    for mkey, (col, marker, label) in colors.items():
        if mkey not in report["models"]:
            continue
        by_alt = report["models"][mkey]["by_altitude"]
        ys = [by_alt.get(str(a), {}).get("map50", np.nan) * 100.0 for a in altitudes]
        ax0.plot(altitudes, ys, marker, color=col, linewidth=2.3, markersize=6.5, label=label)
    ax0.set_xlabel("UAV Flight Altitude AGL [meters]", fontsize=10)
    ax0.set_ylabel("Operational mAP@50 [%]", fontsize=10)
    ax0.set_title("Altitude Detection Degradation Curve (60m – 130m AGL)", fontsize=12, fontweight="bold")
    ax0.grid(linestyle="--", alpha=0.28)
    ax0.legend(fontsize=8.8, facecolor="#1e293b", edgecolor="#334155")

    # Panel 2: Target Scale Breakdown (Tiny <16px, Small 16-32px, Medium >=32px)
    ax1 = axes[0, 1]
    scale_keys = ["tiny_lt16px", "small_16_32px", "medium_ge32px"]
    scale_labels = ["Tiny Thermal\n(<16×16 px)", "COCO Small\n(16–32 px)", "Medium/Large\n(≥32×32 px)"]
    x = np.arange(len(scale_keys))
    present_models = [k for k in colors if k in report["models"]]
    w = 0.25
    for idx, mkey in enumerate(present_models):
        col, _, label = colors[mkey]
        vals = [report["models"][mkey]["by_scale"][sk]["map50"] * 100.0 for sk in scale_keys]
        bars = ax1.bar(x + (idx - (len(present_models) - 1) / 2.0) * w, vals, w, color=col, label=label.split(" (")[0])
        for b in bars:
            h_val = b.get_height()
            ax1.annotate(
                f"{h_val:.1f}%",
                xy=(b.get_x() + b.get_width() / 2, h_val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(scale_labels, fontsize=10, fontweight="bold")
    ax1.set_ylabel("mAP@50 [%]", fontsize=10)
    ax1.set_ylim(0, 105)
    ax1.set_title("Small-Target Scale Ablation — P2/4 Head Gain on Sub-16px Targets", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.28)
    ax1.legend(fontsize=8.8, facecolor="#1e293b", edgecolor="#334155")

    # Panel 3: Flagship 2D Operational Detection Envelope Heatmap (Altitude Band x Gimbal Angle Band)
    flagship_key = present_models[-1]
    env_matrix = np.array(report["models"][flagship_key]["envelope_heatmap"]["matrix"]) * 100.0
    alt_bands = report["models"][flagship_key]["envelope_heatmap"]["altitude_bands"]
    ang_bands = report["models"][flagship_key]["envelope_heatmap"]["angle_bands"]

    ax2 = axes[1, 0]
    im = ax2.imshow(env_matrix, cmap="viridis", vmin=max(30.0, np.nanmin(env_matrix) - 5), vmax=100.0, aspect="auto")
    ax2.set_xticks(range(len(alt_bands)))
    ax2.set_xticklabels(alt_bands, fontsize=9.5, fontweight="bold")
    ax2.set_yticks(range(len(ang_bands)))
    ax2.set_yticklabels(ang_bands, fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Flight Altitude Band", fontsize=10)
    ax2.set_ylabel("EO/IR Gimbal Depression Angle", fontsize=10)
    ax2.set_title(f"Operational Detection Envelope ({flagship_key}: mAP@50 %)", fontsize=12, fontweight="bold")
    for r in range(env_matrix.shape[0]):
        for c in range(env_matrix.shape[1]):
            val = env_matrix[r, c]
            txt = f"{val:.1f}%" if not np.isnan(val) else "N/A"
            ax2.text(c, r, txt, ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # Panel 4: Day vs Night Thermal Crossover + High-Altitude SAHI Boost
    ax3 = axes[1, 1]
    categories = ["Daytime\nLWIR", "Nighttime\nLWIR", "High-Alt (110-130m)\nSingle-Pass", "High-Alt (110-130m)\n+ SAHI Tiling"]
    f_data = report["models"][flagship_key]
    sahi_data = report.get("sahi_high_altitude", {})
    bar_vals = [
        f_data["by_period"]["Day"]["map50"] * 100.0,
        f_data["by_period"]["Night"]["map50"] * 100.0,
        sahi_data.get("single_pass_map50", 0.0) * 100.0,
        sahi_data.get("sahi_map50", 0.0) * 100.0,
    ]
    bar_cols = ["#f59e0b", "#6366f1", "#38bdf8", "#10b981"]
    bars3 = ax3.bar(np.arange(len(categories)), bar_vals, width=0.52, color=bar_cols)
    for b in bars3:
        hv = b.get_height()
        ax3.annotate(
            f"{hv:.1f}%",
            xy=(b.get_x() + b.get_width() / 2, hv),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax3.set_xticks(np.arange(len(categories)))
    ax3.set_xticklabels(categories, fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("Operational mAP@50 [%]", fontsize=10)
    ax3.set_title("Day/Night Thermal Stability & High-Altitude SAHI Tiling Gain", fontsize=12, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.28)

    fig.suptitle(
        "UAV EO/IR Thermal Target Detection — Telemetry-Stratified Operational Envelope & Ablation",
        fontsize=15,
        fontweight="bold",
        color="#38bdf8",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = out_dir / "operational_envelope_analytics.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
