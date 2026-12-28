"""
CLI Entrypoint: Export trained models to Jetson Nano (Opset 12) & Jetson Orin / Desktop
(Opset 17) sensor-native rectangular ONNX graphs, verify numerical parity, and benchmark latency/FPS.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_uav.export_benchmark import (
    benchmark_onnxruntime,
    benchmark_pytorch_gpu,
    export_jetson_onnx_variants,
    plot_edge_benchmark_chart,
    verify_pytorch_onnx_parity,
)


EXPORT_TARGETS = [
    ("yolo11n_baseline", (512, 640)),
    ("yolo11n_p2_edge", (512, 640)),
    ("yolo11s_p2_highres", (640, 768)),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX models for Jetson Nano/Orin & run GPU benchmarks.")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--onnx-dir", type=Path, default=ROOT / "weights" / "onnx")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets" / "hit_uav_4cls")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "assets")
    args = parser.parse_args()

    test_imgs = sorted(glob.glob(str(args.dataset_dir / "images" / "test" / "*.jpg")))
    sample_img = Path(test_imgs[0])

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    report = {"hardware": gpu_name, "models": {}}

    for name, hw in EXPORT_TARGETS:
        pt_path = args.weights_dir / f"{name}.pt"
        if not pt_path.exists():
            print(f"[SKIP] Missing weight: {pt_path}")
            continue

        print(f"\n[EXPORT] Exporting {name} -> Native Rectangular {hw[0]}x{hw[1]} ONNX (Opset 12 & Opset 17)...")
        onnx_paths = export_jetson_onnx_variants(pt_path, args.onnx_dir, name, native_hw=hw)

        print(f"[PARITY] Verifying PyTorch <-> ONNX numerical parity for {name}...")
        parity_12 = verify_pytorch_onnx_parity(pt_path, onnx_paths["opset12_jetson_nano"], sample_img, hw=hw)
        parity_17 = verify_pytorch_onnx_parity(pt_path, onnx_paths["opset17_orin_gpu"], sample_img, hw=hw)

        print(f"[BENCH] Benchmarking PyTorch FP32/FP16 & ONNXRuntime GPU for {name}...")
        pt_fp32 = benchmark_pytorch_gpu(pt_path, hw=hw, half=False)
        pt_fp16 = benchmark_pytorch_gpu(pt_path, hw=hw, half=True)
        ort_gpu = benchmark_onnxruntime(onnx_paths["opset17_orin_gpu"], hw=hw, use_cuda=True)

        report["models"][name] = {
            "resolution_hw": list(hw),
            "onnx_files": {k: str(v.relative_to(ROOT)).replace("\\", "/") for k, v in onnx_paths.items()},
            "parity_opset12": parity_12,
            "parity_opset17": parity_17,
            "pytorch_fp32": pt_fp32,
            "pytorch_fp16": pt_fp16,
            "onnxruntime_gpu": ort_gpu,
        }
        print(json.dumps(report["models"][name], indent=2))

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.assets_dir / "edge_benchmark_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    eval_report = None
    eval_json = args.assets_dir / "evaluation_report.json"
    if eval_json.exists():
        with open(eval_json, "r", encoding="utf-8") as f:
            eval_report = json.load(f)

    if report["models"]:
        chart = plot_edge_benchmark_chart(report, eval_report, args.assets_dir)
        print(f"[OK] Saved edge benchmark figure -> {chart}")


if __name__ == "__main__":
    main()
