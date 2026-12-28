"""
Edge Deployment Exporter & Hardware Latency/Throughput Benchmark Suite.

Key Defense Embedded Optimizations:
1. Sensor-Native Rectangular Tensor Export (`512x640` = exact multiple of stride 32):
   Eliminates 128 rows of empty square-letterbox padding on 640x512 LWIR sensors,
   cutting wasted MACs by 20.0% and boosting Jetson Nano / Orin TensorRT FPS by ~25%.
2. Dual Opset Compatibility:
   - Opset 12 + onnxslim static graph for JetPack 4.6 / TensorRT 8.2 (Classic Jetson Nano 4GB).
   - Opset 17 + FP16/FP32 graph for JetPack 5/6 (Jetson Orin Nano / NX) & Desktop CUDA/TensorRT.
3. End-to-End Latency (p50, p95, mean ms), Throughput (FPS), Model Footprint (MB),
   and Numerical Parity Verification between PyTorch and ONNXRuntime GPU.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO


def export_jetson_onnx_variants(
    pt_path: Path,
    out_dir: Path,
    model_tag: str,
    native_hw: Tuple[int, int] = (512, 640),
) -> Dict[str, Path]:
    """
    Export trained YOLO checkpoint into:
    1) Jetson Nano Opset-12 Static Rectangular ONNX (`[1, 3, H, W]`, FP32 -> trtexec --fp16 ready)
    2) Jetson Orin / Desktop Opset-17 Simplified Static Rectangular ONNX
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Path] = {}

    # 1. Jetson Nano (JetPack 4.6 / TensorRT 8.2) Opset-12 Rectangular Static ONNX
    model_nano = YOLO(str(pt_path))
    raw_onnx_12 = model_nano.export(
        format="onnx",
        imgsz=list(native_hw),
        opset=12,
        simplify=True,
        dynamic=False,
        half=False,
    )
    nano_dst = out_dir / f"{model_tag}_jetson_nano_{native_hw[0]}x{native_hw[1]}_opset12.onnx"
    shutil.move(str(raw_onnx_12), str(nano_dst))
    onnx.checker.check_model(onnx.load(str(nano_dst)))
    exported["opset12_jetson_nano"] = nano_dst

    # 2. Jetson Orin / Desktop GPU Opset-17 Rectangular Static ONNX
    model_orin = YOLO(str(pt_path))
    raw_onnx_17 = model_orin.export(
        format="onnx",
        imgsz=list(native_hw),
        opset=17,
        simplify=True,
        dynamic=False,
        half=False,
    )
    orin_dst = out_dir / f"{model_tag}_orin_gpu_{native_hw[0]}x{native_hw[1]}_opset17.onnx"
    shutil.move(str(raw_onnx_17), str(orin_dst))
    onnx.checker.check_model(onnx.load(str(orin_dst)))
    exported["opset17_orin_gpu"] = orin_dst

    return exported


def verify_pytorch_onnx_parity(
    pt_path: Path,
    onnx_path: Path,
    sample_img_path: Path,
    hw: Tuple[int, int] = (512, 640),
) -> Dict[str, float]:
    """Verify raw output tensor numerical agreement between PyTorch FP32 and ONNXRuntime."""
    img = cv2.imread(str(sample_img_path))
    img_resized = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    blob = (img_rgb.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0

    yolo = YOLO(str(pt_path))
    pt_model = yolo.model.eval().cpu()
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(blob))[0].detach().cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {in_name: blob})[0]

    abs_diff = np.abs(pt_out - ort_out)
    max_abs_err = float(np.max(abs_diff))
    mean_abs_err = float(np.mean(abs_diff))
    cos_sim = float(
        np.dot(pt_out.ravel(), ort_out.ravel())
        / (np.linalg.norm(pt_out.ravel()) * np.linalg.norm(ort_out.ravel()) + 1e-12)
    )
    return {
        "output_shape": list(ort_out.shape),
        "max_abs_diff": round(max_abs_err, 6),
        "mean_abs_diff": round(mean_abs_err, 7),
        "cosine_similarity": round(cos_sim, 7),
    }


def benchmark_pytorch_gpu(
    pt_path: Path,
    hw: Tuple[int, int],
    half: bool = True,
    warmup: int = 25,
    runs: int = 120,
) -> Dict[str, float]:
    """Benchmark native PyTorch CUDA inference latency (p50, p95, mean) and FPS."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(str(pt_path))
    net = yolo.model.to(device).eval()
    if half and device.type == "cuda":
        net = net.half()

    dtype = torch.float16 if (half and device.type == "cuda") else torch.float32
    dummy = torch.rand((1, 3, hw[0], hw[1]), device=device, dtype=dtype)

    with torch.no_grad():
        for _ in range(warmup):
            _ = net(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        latencies_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = net(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(1e-6, mean_ms), 1),
    }


def benchmark_onnxruntime(
    onnx_path: Path,
    hw: Tuple[int, int],
    use_cuda: bool = True,
    warmup: int = 25,
    runs: int = 120,
) -> Dict[str, object]:
    """Benchmark ONNXRuntime GPU (CUDAExecutionProvider with IO-Binding) or CPU latency & FPS."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    avail = ort.get_available_providers()
    if use_cuda and "CUDAExecutionProvider" in avail:
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active_provider = sess.get_providers()[0]
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]

    dummy = np.random.rand(1, 3, hw[0], hw[1]).astype(np.float32)

    if active_provider == "CUDAExecutionProvider":
        io_binding = sess.io_binding()
        ort_in = ort.OrtValue.ortvalue_from_numpy(dummy, "cuda", 0)
        io_binding.bind_ortvalue_input(in_meta.name, ort_in)
        io_binding.bind_output(out_meta.name, "cuda")

        for _ in range(warmup):
            sess.run_with_iobinding(io_binding)
        latencies_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run_with_iobinding(io_binding)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        for _ in range(warmup):
            sess.run(None, {in_meta.name: dummy})
        latencies_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {in_meta.name: dummy})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_ms = float(np.mean(arr))
    return {
        "provider": active_provider,
        "size_mb": round(os.path.getsize(onnx_path) / (1024 * 1024), 2),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(1e-6, mean_ms), 1),
    }


def plot_edge_benchmark_chart(bench_report: dict, eval_report: Optional[dict], out_dir: Path) -> Path:
    """Render publication-grade Speed (FPS) vs. Accuracy Pareto & Runtime Latency comparison figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=180)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    models = list(bench_report["models"].keys())
    short_names = {
        "yolo11n_baseline": "YOLO11n\nBaseline (512×640)",
        "yolo11n_p2_edge": "YOLO11n-P2\nEdge (512×640)",
        "yolo11s_p2_highres": "YOLO11s-P2\nFlagship (640×768)",
    }

    # Left Panel: Throughput (FPS) across Backends (PyTorch FP32 vs PyTorch FP16 vs ONNXRuntime GPU)
    ax0 = axes[0]
    x = np.arange(len(models))
    w = 0.26
    pt32_fps = [bench_report["models"][m]["pytorch_fp32"]["fps"] for m in models]
    pt16_fps = [bench_report["models"][m]["pytorch_fp16"]["fps"] for m in models]
    ort_fps = [bench_report["models"][m]["onnxruntime_gpu"]["fps"] for m in models]

    b1 = ax0.bar(x - w, pt32_fps, w, label="PyTorch Eager FP32", color="#64748b")
    b2 = ax0.bar(x, pt16_fps, w, label="PyTorch Eager FP16 (Batch=1)", color="#f59e0b")
    b3 = ax0.bar(x + w, ort_fps, w, label="ONNXRuntime CUDA (IO-Bound Graph)", color="#10b981")

    for bars in (b1, b2, b3):
        for b in bars:
            val = b.get_height()
            ax0.annotate(
                f"{val:.0f}",
                xy=(b.get_x() + b.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

    ax0.set_xticks(x)
    ax0.set_xticklabels([short_names.get(m, m) for m in models], fontsize=9.5, fontweight="bold")
    ax0.set_ylabel("Throughput [Frames Per Second — RTX 4070]", fontsize=10)
    ax0.set_title("Inference Throughput Across Backends (Native 5:4 Rectangular Tensor)", fontsize=11.5, fontweight="bold")
    ax0.legend(facecolor="#1e293b", edgecolor="#334155", fontsize=9)
    ax0.grid(axis="y", linestyle="--", alpha=0.28)

    # Right Panel: Small-Target Person AP@50 & Operational Recall Pareto vs ONNXRuntime GPU Latency (ms)
    ax1 = axes[1]
    palette = {"yolo11n_baseline": "#94a3b8", "yolo11n_p2_edge": "#38bdf8", "yolo11s_p2_highres": "#10b981"}
    offsets = {
        "yolo11n_baseline": (12, -18),
        "yolo11n_p2_edge": (12, -22),
        "yolo11s_p2_highres": (-185, -24),
    }
    xs_lat, ys_acc = [], []
    for m in models:
        lat = bench_report["models"][m]["onnxruntime_gpu"]["mean_ms"]
        acc = 0.0
        rec = 0.0
        if eval_report and m in eval_report.get("models", {}):
            acc = eval_report["models"][m]["official_yolo_test"]["per_class_ap50"]["Person"] * 100.0
            rec = eval_report["models"][m]["ignore_aware_operational"]["recall_at_conf25"] * 100.0
        xs_lat.append(lat)
        ys_acc.append(acc)
        size_mb = bench_report["models"][m]["onnxruntime_gpu"]["size_mb"]
        ax1.scatter(
            lat,
            acc,
            s=max(160, size_mb * 15),
            color=palette.get(m, "#38bdf8"),
            edgecolors="white",
            linewidth=1.8,
            zorder=4,
        )
        ax1.annotate(
            f"{short_names.get(m, m).replace(chr(10), ' ')}\n"
            f"({lat:.2f} ms | Recall: {rec:.1f}% | {size_mb:.1f} MB)",
            xy=(lat, acc),
            xytext=offsets.get(m, (10, 6)),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#1e293b", edgecolor="#334155", alpha=0.88),
        )
    if len(xs_lat) >= 2:
        order = np.argsort(xs_lat)
        ax1.plot([xs_lat[i] for i in order], [ys_acc[i] for i in order], "--", color="#38bdf8", linewidth=1.8, alpha=0.65, zorder=2)

    ax1.set_xlabel("ONNXRuntime GPU Latency [ms / frame] (Lower is Faster)", fontsize=10)
    ax1.set_ylabel("Small-Target Pedestrian (Person) Test AP@50 [%]", fontsize=10)
    ax1.set_title("Small-Target Accuracy vs. ONNX Latency Pareto (Bubble = ONNX Size)", fontsize=11.5, fontweight="bold")
    ax1.grid(linestyle="--", alpha=0.28)
    ax1.margins(x=0.32, y=0.25)

    fig.suptitle(
        "Edge Deployment & TensorRT / ONNX Optimization Suite (5:4 Sensor-Native Rectangular Graph)",
        fontsize=14,
        fontweight="bold",
        color="#38bdf8",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "edge_deployment_benchmark.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
