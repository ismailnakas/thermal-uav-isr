"""
CLI Training Pipeline for UAV EO/IR Thermal Target Detection Suite.

Supports training the full defense ablation matrix:
1. `yolo11n_baseline`    : Standard P3-P5 Nano baseline (640px) — Classic Jetson Nano ultra-fast tier
2. `yolo11n_p2_edge`     : Custom P2-P5 Stride-4 Nano (640px)  — Jetson Nano / Orin Nano small-target tier
3. `yolo11s_p2_highres`  : Custom P2-P5 Stride-4 Small (768px) — Flagship High-Precision EO/IR ISR tier
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


PRESETS = {
    "yolo11n_baseline": {
        "arch": "yolo11n.pt",
        "pretrained": None,
        "imgsz": 640,
        "batch": 16,
        "epochs": 60,
        "lr0": 0.0015,
        "optimizer": "AdamW",
    },
    "yolo11n_p2_edge": {
        "arch": str(ROOT / "configs" / "models" / "yolo11n-p2.yaml"),
        "pretrained": "yolo11n.pt",
        "imgsz": 640,
        "batch": 16,
        "epochs": 65,
        "lr0": 0.0015,
        "optimizer": "AdamW",
    },
    "yolo11s_p2_highres": {
        "arch": str(ROOT / "configs" / "models" / "yolo11s-p2.yaml"),
        "pretrained": "yolo11s.pt",
        "imgsz": 768,
        "batch": 8,
        "epochs": 75,
        "lr0": 0.0012,
        "optimizer": "AdamW",
    },
}


def train_preset(
    preset_name: str,
    data_yaml: Path,
    hyp_yaml: Path,
    runs_dir: Path,
    weights_dir: Path,
    epochs_override: int | None = None,
    device: str = "0",
) -> Path:
    cfg = PRESETS[preset_name]
    with open(hyp_yaml, "r", encoding="utf-8") as f:
        hyps = yaml.safe_load(f)

    print(f"\n{'=' * 72}")
    print(f"TRAINING MODEL PRESET: {preset_name}")
    print(f"Architecture: {cfg['arch']} | Pretrained: {cfg['pretrained']} | imgsz={cfg['imgsz']}")
    print(f"{'=' * 72}\n")

    if cfg["pretrained"]:
        model = YOLO(cfg["arch"]).load(cfg["pretrained"])
    else:
        model = YOLO(cfg["arch"])

    epochs = epochs_override if epochs_override is not None else cfg["epochs"]

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=device,
        workers=2,
        project=str(runs_dir),
        name=preset_name,
        exist_ok=True,
        pretrained=True,
        optimizer=cfg["optimizer"],
        lr0=cfg["lr0"],
        lrf=0.01,
        weight_decay=0.0005,
        patience=20,
        amp=True,
        cache="ram",
        seed=42,
        deterministic=True,
        plots=True,
        **hyps,
    )

    best_pt = runs_dir / preset_name / "weights" / "best.pt"
    weights_dir.mkdir(parents=True, exist_ok=True)
    exported_pt = weights_dir / f"{preset_name}.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, exported_pt)
        print(f"[OK] Exported best checkpoint -> {exported_pt}")
    return exported_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Thermal-UAV YOLO detection models.")
    parser.add_argument(
        "--preset",
        choices=[*PRESETS.keys(), "all"],
        default="all",
        help="Model preset to train ('all' runs full scientific ablation suite).",
    )
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "hit_uav_4cls" / "hit_uav_4cls.yaml")
    parser.add_argument("--hyp", type=Path, default=ROOT / "configs" / "train_thermal.yaml")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "detect")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    targets = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
    for name in targets:
        train_preset(
            preset_name=name,
            data_yaml=args.data,
            hyp_yaml=args.hyp,
            runs_dir=args.runs_dir,
            weights_dir=args.weights_dir,
            epochs_override=args.epochs,
            device=args.device,
        )


if __name__ == "__main__":
    main()
