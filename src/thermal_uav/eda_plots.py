"""
Publication-Grade Exploratory Data Analysis (EDA) & Telemetry Visualization Suite.
Generates dark-themed tactical defense charts for GitHub documentation.
"""

from __future__ import annotations

import glob
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_uav import OPERATIONAL_CLASSES
from thermal_uav.data_pipeline import read_yolo_labels
from thermal_uav.telemetry import parse_hit_uav_telemetry


def generate_eda_dashboard(raw_root: str | Path, clean_root: str | Path, out_dir: str | Path) -> Path:
    """Create a 4-panel Defense ISR Dataset & Telemetry Overview figure."""
    raw_root = Path(raw_root)
    clean_root = Path(clean_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=180)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # 1. Class distribution (Raw vs Engineered Train Split)
    raw_counts = Counter()
    for lp in glob.glob(str(raw_root / "labels" / "train" / "*.txt")):
        for b in read_yolo_labels(lp):
            if b.cls_id in OPERATIONAL_CLASSES:
                raw_counts[b.cls_id] += 1

    clean_counts = Counter()
    for lp in glob.glob(str(clean_root / "labels" / "train" / "*.txt")):
        for b in read_yolo_labels(lp):
            if b.cls_id in OPERATIONAL_CLASSES:
                clean_counts[b.cls_id] += 1

    cls_names = [OPERATIONAL_CLASSES[i] for i in range(4)]
    x = np.arange(len(cls_names))
    width = 0.36
    ax0 = axes[0, 0]
    b1 = ax0.bar(x - width / 2, [raw_counts[i] for i in range(4)], width, label="Raw Train", color="#38bdf8")
    b2 = ax0.bar(
        x + width / 2,
        [clean_counts[i] for i in range(4)],
        width,
        label="Engineered Train (+CopyPaste)",
        color="#10b981",
    )
    ax0.set_yscale("log")
    ax0.set_xticks(x)
    ax0.set_xticklabels(cls_names, fontsize=10, fontweight="bold")
    ax0.set_ylabel("Instance Count (Log Scale)", fontsize=10)
    ax0.set_title("Operational Target Class Distribution (Log Scale)", fontsize=12, fontweight="bold", color="#f8fafc")
    ax0.legend(frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax0.grid(axis="y", linestyle="--", alpha=0.25)
    for bars in (b1, b2):
        for bar in bars:
            val = int(bar.get_height())
            ax0.annotate(
                f"{val}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#e2e8f0",
            )

    # 2. Target Bounding Box Pixel Size Distribution (COCO Small < 32x32 threshold)
    box_sqrt_areas = defaultdict(list)
    all_areas = []
    for split in ["train", "val", "test"]:
        for lp in glob.glob(str(raw_root / "labels" / split / "*.txt")):
            for b in read_yolo_labels(lp):
                if b.cls_id in OPERATIONAL_CLASSES:
                    px_w, px_h = b.w * 640.0, b.h * 512.0
                    eq_side = np.sqrt(px_w * px_h)
                    box_sqrt_areas[OPERATIONAL_CLASSES[b.cls_id]].append(eq_side)
                    all_areas.append(px_w * px_h)

    small_ratio = (sum(1 for a in all_areas if a < 32.0 * 32.0) / max(1, len(all_areas))) * 100.0
    ax1 = axes[0, 1]
    palette = {"Person": "#f43f5e", "Car": "#38bdf8", "Bicycle": "#f59e0b", "OtherVehicle": "#a855f7"}
    bins = np.linspace(4, 110, 42)
    for cname, vals in box_sqrt_areas.items():
        ax1.hist(vals, bins=bins, alpha=0.55, label=f"{cname} (med={np.median(vals):.1f}px)", color=palette[cname])
    ax1.axvline(32.0, color="#22c55e", linestyle="--", linewidth=2.0, label=f"COCO Small (<32px): {small_ratio:.1f}%")
    ax1.axvline(16.0, color="#ef4444", linestyle=":", linewidth=2.0, label="Tiny Thermal (<16px): P2/4 Zone")
    ax1.set_xlabel("Equivalent Bounding Box Side Length sqrt(W*H) [pixels]", fontsize=10)
    ax1.set_ylabel("Target Count", fontsize=10)
    ax1.set_title("Target Scale Distribution — Why Stride-4 (P2) Head Is Critical", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=8.5, facecolor="#1e293b", edgecolor="#334155")
    ax1.grid(linestyle="--", alpha=0.25)

    # 3. Altitude x Gimbal Depression Angle Flight Envelope Heatmap
    altitudes = [60, 70, 80, 90, 100, 110, 120, 130]
    angles = [30, 40, 50, 60, 70, 80, 90]
    grid = np.zeros((len(angles), len(altitudes)), dtype=int)
    day_night_by_alt = {a: [0, 0] for a in altitudes}  # [day, night]

    for split in ["train", "val", "test"]:
        for ip in glob.glob(str(raw_root / "images" / split / "*.jpg")):
            tel = parse_hit_uav_telemetry(ip)
            if tel and int(tel.altitude_m) in altitudes and int(tel.gimbal_pitch_deg) in angles:
                ai = altitudes.index(int(tel.altitude_m))
                gi = angles.index(int(tel.gimbal_pitch_deg))
                grid[gi, ai] += 1
                day_night_by_alt[int(tel.altitude_m)][1 if tel.is_night else 0] += 1

    ax2 = axes[1, 0]
    im = ax2.imshow(grid, cmap="magma", aspect="auto")
    ax2.set_xticks(range(len(altitudes)))
    ax2.set_xticklabels([f"{a}m" for a in altitudes])
    ax2.set_yticks(range(len(angles)))
    ax2.set_yticklabels([f"{g}°" for g in angles])
    ax2.set_xlabel("UAV Flight Altitude AGL [meters]", fontsize=10)
    ax2.set_ylabel("EO/IR Gimbal Depression Angle", fontsize=10)
    ax2.set_title("UAV Flight Telemetry Matrix (Frame Count: Altitude × Gimbal Pitch)", fontsize=12, fontweight="bold")
    for gi in range(len(angles)):
        for ai in range(len(altitudes)):
            val = grid[gi, ai]
            ax2.text(
                ai,
                gi,
                str(val),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if val < grid.max() * 0.65 else "black",
                fontweight="bold",
            )
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # 4. Day vs Night LWIR Sortie Distribution Across Altitudes
    ax3 = axes[1, 1]
    day_vals = [day_night_by_alt[a][0] for a in altitudes]
    night_vals = [day_night_by_alt[a][1] for a in altitudes]
    x_alt = np.arange(len(altitudes))
    ax3.bar(x_alt, night_vals, label="Nighttime LWIR (1,949 frames / 68%)", color="#6366f1")
    ax3.bar(x_alt, day_vals, bottom=night_vals, label="Daytime LWIR (917 frames / 32%)", color="#f59e0b")
    ax3.set_xticks(x_alt)
    ax3.set_xticklabels([f"{a}m" for a in altitudes])
    ax3.set_xlabel("UAV Flight Altitude AGL [meters]", fontsize=10)
    ax3.set_ylabel("Thermal Frame Count", fontsize=10)
    ax3.set_title("Day vs. Night Thermal ISR Sortie Profile Across Altitudes", fontsize=12, fontweight="bold")
    ax3.legend(facecolor="#1e293b", edgecolor="#334155")
    ax3.grid(axis="y", linestyle="--", alpha=0.25)

    fig.suptitle(
        "HIT-UAV EO/IR Thermal Dataset — Telemetry & Target Signature Engineering Analysis",
        fontsize=15,
        fontweight="bold",
        color="#38bdf8",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = out_dir / "eda_telemetry_overview.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
