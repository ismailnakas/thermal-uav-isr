"""
Render Comparative Training Convergence Curves across Baseline (P3-P5) and P2 (Stride-4) Models.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read_results_csv(csv_path: Path) -> dict[str, list[float]]:
    data: dict[str, list[float]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                key = k.strip()
                try:
                    data.setdefault(key, []).append(float(v.strip()))
                except ValueError:
                    pass
    return data


def main() -> None:
    runs_dir = ROOT / "runs" / "detect"
    out_dir = ROOT / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("yolo11n_baseline", "#94a3b8", "YOLO11n Baseline (P3-P5, 640px)"),
        ("yolo11n_p2_edge", "#38bdf8", "YOLO11n-P2 Edge (Stride-4 P2, 640px)"),
        ("yolo11s_p2_highres", "#10b981", "YOLO11s-P2 Flagship (Stride-4 P2, 768px)"),
    ]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=180)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    panels = [
        (axes[0, 0], "metrics/mAP50(B)", "Validation mAP@50 Progression", True),
        (axes[0, 1], "metrics/mAP50-95(B)", "Validation mAP@50:95 Progression", True),
        (axes[1, 0], "metrics/recall(B)", "Validation Target Recall Progression", True),
        (axes[1, 1], "train/box_loss", "Training Bounding-Box Regression Loss", False),
    ]

    for name, color, label in specs:
        csv_file = runs_dir / name / "results.csv"
        if not csv_file.exists():
            continue
        hist = read_results_csv(csv_file)
        epochs = hist.get("epoch", list(range(1, len(next(iter(hist.values()), [])) + 1)))
        for ax, col_key, _, scale_pct in panels:
            if col_key in hist:
                vals = [v * 100.0 if scale_pct else v for v in hist[col_key]]
                ax.plot(epochs[: len(vals)], vals, color=color, linewidth=2.2, label=label)

    for ax, _, title, scale_pct in panels:
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel("Percentage [%]" if scale_pct else "Loss", fontsize=9.5)
        ax.grid(linestyle="--", alpha=0.28)
        ax.legend(fontsize=8.5, facecolor="#1e293b", edgecolor="#334155")

    fig.suptitle(
        "LWIR Thermal Detection Ablation — Training Convergence & Stride-4 (P2) Head Advantage",
        fontsize=14.5,
        fontweight="bold",
        color="#38bdf8",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "training_convergence_ablation.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Saved training convergence chart -> {out_path}")


if __name__ == "__main__":
    main()
