"""
CLI Entrypoint: Run full Test-Set Ablation, Telemetry-Stratified Operational Envelope
Evaluation, and High-Altitude SAHI Benchmark across all trained models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_uav import OPERATIONAL_CLASSES
from thermal_uav.evaluator import (
    collect_test_predictions,
    compute_subset_map50,
    plot_operational_envelope_suite,
)


MODEL_SPECS = [
    ("yolo11n_baseline", 640),
    ("yolo11n_p2_edge", 640),
    ("yolo11s_p2_highres", 768),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Thermal-UAV models across operational flight envelope.")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets" / "hit_uav_4cls")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    data_yaml = args.dataset_dir / "hit_uav_4cls.yaml"
    report = {"models": {}, "sahi_high_altitude": {}}

    alt_bands = [
        ("Low (60-70m)", lambda a: a <= 70),
        ("Medium (80-100m)", lambda a: 80 <= a <= 100),
        ("High (110-130m)", lambda a: a >= 110),
    ]
    ang_bands = [
        ("Oblique (30°-40°)", lambda g: g <= 40),
        ("Mid-Pitch (50°-60°)", lambda g: 50 <= g <= 60),
        ("Near-Nadir (70°-90°)", lambda g: g >= 70),
    ]

    last_valid_model = None
    last_valid_imgsz = 640

    for name, imgsz in MODEL_SPECS:
        pt_path = args.weights_dir / f"{name}.pt"
        if not pt_path.exists():
            print(f"[SKIP] Weight not found: {pt_path}")
            continue

        print(f"\n[EVAL] Evaluating {name} (imgsz={imgsz}) on untouched 571-image test split...")
        model = YOLO(str(pt_path))
        last_valid_model = (name, model)
        last_valid_imgsz = imgsz

        val_metrics = model.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=8, device=args.device, verbose=False)
        per_cls_ap50 = {}
        for cid, cname in OPERATIONAL_CLASSES.items():
            per_cls_ap50[cname] = round(float(val_metrics.box.ap50[cid]), 4)

        records = collect_test_predictions(model, args.dataset_dir, imgsz=imgsz, use_sahi=False, device=args.device)
        ignore_aware_map50, op_recall25 = compute_subset_map50(records, ignore_filter=True)

        # Altitude breakdown (60..130m)
        by_alt = {}
        for alt in [60, 70, 80, 90, 100, 110, 120, 130]:
            sub = [r for r in records if r["telemetry"] and int(r["telemetry"].altitude_m) == alt]
            m50, r25 = compute_subset_map50(sub)
            by_alt[str(alt)] = {"frames": len(sub), "map50": round(m50, 4), "recall25": round(r25, 4)}

        # Scale breakdown
        by_scale = {}
        for skey, srange in [
            ("tiny_lt16px", (0.0, 16.0)),
            ("small_16_32px", (16.0, 32.0)),
            ("medium_ge32px", (32.0, 10000.0)),
        ]:
            m50, r25 = compute_subset_map50(records, scale_range=srange)
            by_scale[skey] = {"map50": round(m50, 4), "recall25": round(r25, 4)}

        # Day vs Night
        by_period = {}
        for p_name, is_n in [("Day", False), ("Night", True)]:
            sub = [r for r in records if r["telemetry"] and r["telemetry"].is_night == is_n]
            m50, r25 = compute_subset_map50(sub)
            by_period[p_name] = {"frames": len(sub), "map50": round(m50, 4), "recall25": round(r25, 4)}

        # 2D Operational Envelope Matrix (Angle Band x Altitude Band)
        matrix = []
        for _, g_fn in ang_bands:
            row = []
            for _, a_fn in alt_bands:
                sub = [
                    r
                    for r in records
                    if r["telemetry"] and a_fn(r["telemetry"].altitude_m) and g_fn(r["telemetry"].gimbal_pitch_deg)
                ]
                m50, _ = compute_subset_map50(sub) if sub else (float("nan"), 0.0)
                row.append(round(m50, 4) if not np.isnan(m50) else None)
            matrix.append(row)

        n_params = sum(p.numel() for p in model.model.parameters())
        report["models"][name] = {
            "imgsz": imgsz,
            "parameters": int(n_params),
            "official_yolo_test": {
                "map50": round(float(val_metrics.box.map50), 4),
                "map50_95": round(float(val_metrics.box.map), 4),
                "precision": round(float(val_metrics.box.mp), 4),
                "recall": round(float(val_metrics.box.mr), 4),
                "per_class_ap50": per_cls_ap50,
            },
            "ignore_aware_operational": {
                "map50": round(ignore_aware_map50, 4),
                "recall_at_conf25": round(op_recall25, 4),
            },
            "by_altitude": by_alt,
            "by_scale": by_scale,
            "by_period": by_period,
            "envelope_heatmap": {
                "altitude_bands": [b[0] for b in alt_bands],
                "angle_bands": [b[0] for b in ang_bands],
                "matrix": matrix,
            },
        }

    # SAHI High-Altitude (110m-130m) Benchmark on Flagship Model
    if last_valid_model is not None:
        fname, fmodel = last_valid_model
        print(f"\n[SAHI] Running High-Altitude (110m-130m) Single-Pass vs SAHI Sliced Benchmark on {fname}...")
        single_hi = collect_test_predictions(
            fmodel, args.dataset_dir, imgsz=last_valid_imgsz, use_sahi=False, only_high_alt=True, device=args.device
        )
        sahi_hi = collect_test_predictions(
            fmodel, args.dataset_dir, imgsz=640, use_sahi=True, only_high_alt=True, device=args.device
        )
        sp_m50, sp_rec = compute_subset_map50(single_hi)
        sa_m50, sa_rec = compute_subset_map50(sahi_hi)
        sp_tiny_m50, sp_tiny_rec = compute_subset_map50(single_hi, scale_range=(0.0, 16.0))
        sa_tiny_m50, sa_tiny_rec = compute_subset_map50(sahi_hi, scale_range=(0.0, 16.0))

        report["sahi_high_altitude"] = {
            "model": fname,
            "frames_110_130m": len(single_hi),
            "single_pass_map50": round(sp_m50, 4),
            "single_pass_recall25": round(sp_rec, 4),
            "sahi_map50": round(sa_m50, 4),
            "sahi_recall25": round(sa_rec, 4),
            "tiny_lt16px_single_recall25": round(sp_tiny_rec, 4),
            "tiny_lt16px_sahi_recall25": round(sa_tiny_rec, 4),
            "tiny_lt16px_single_map50": round(sp_tiny_m50, 4),
            "tiny_lt16px_sahi_map50": round(sa_tiny_m50, 4),
        }

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.assets_dir / "evaluation_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Saved telemetry-stratified evaluation report -> {out_json}")

    if report["models"]:
        fig_path = plot_operational_envelope_suite(report, args.assets_dir)
        print(f"[OK] Saved operational envelope chart -> {fig_path}")


if __name__ == "__main__":
    main()
