"""
Zero-Ultralytics Standalone Edge Runtime for NVIDIA Jetson Nano / Orin Nano.

Why this matters on Jetson Nano (4GB Shared RAM):
Loading full PyTorch + Ultralytics consumes ~1.8 GB RAM before inference even starts.
This standalone runner requires ONLY `numpy`, `opencv-python`, and either TensorRT (`.engine`)
or `onnxruntime-gpu` (`.onnx`), keeping total memory footprint under ~250 MB while running
sensor-native 512x640 LWIR thermal frames with vectorized class-aware NMS.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


CLASS_NAMES = {0: "Person", 1: "Car", 2: "Bicycle", 3: "OtherVehicle"}


def numpy_multiclass_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thresh: float = 0.45,
) -> List[int]:
    """Pure-NumPy vectorized class-offset Non-Maximum Suppression (zero PyTorch/torchvision dependency)."""
    if len(boxes_xyxy) == 0:
        return []
    max_coord = float(np.max(boxes_xyxy)) + 4096.0
    offsets = classes.astype(np.float32) * max_coord
    b = boxes_xyxy + offsets[:, None]

    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def decode_yolo_output(
    raw_pred: np.ndarray,
    orig_hw: Tuple[int, int],
    net_hw: Tuple[int, int] = (512, 640),
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> List[Tuple[int, float, Tuple[int, int, int, int]]]:
    """Decode YOLO11/YOLO11-P2 anchor-free output `[1, 4+nc, N]` into `(cls_id, score, xyxy)`."""
    pred = raw_pred[0]
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T  # Ensure shape is (N, 4 + nc)

    cls_probs = pred[:, 4:]
    cls_ids = np.argmax(cls_probs, axis=1)
    confs = cls_probs[np.arange(len(cls_probs)), cls_ids]

    mask = confs >= conf_thresh
    if not np.any(mask):
        return []

    boxes_cxcywh = pred[mask, :4]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    sx = orig_hw[1] / float(net_hw[1])
    sy = orig_hw[0] / float(net_hw[0])

    x1 = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5) * sx
    y1 = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5) * sy
    x2 = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5) * sx
    y2 = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5) * sy
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    keep = numpy_multiclass_nms(boxes_xyxy, confs, cls_ids, iou_thresh=iou_thresh)
    results = []
    for idx in keep:
        bx1, by1, bx2, by2 = boxes_xyxy[idx]
        results.append(
            (
                int(cls_ids[idx]),
                float(confs[idx]),
                (
                    max(0, int(round(bx1))),
                    max(0, int(round(by1))),
                    min(orig_hw[1], int(round(bx2))),
                    min(orig_hw[0], int(round(by2))),
                ),
            )
        )
    return results


class StandaloneEdgeDetector:
    """Unified lightweight inference wrapper supporting ONNXRuntime (CUDA/TRT/CPU) and TensorRT .engine."""

    def __init__(self, model_path: str | Path, net_hw: Tuple[int, int] = (512, 640), prefer_gpu: bool = True):
        self.model_path = Path(model_path)
        self.net_hw = net_hw
        self.backend = "onnx" if self.model_path.suffix.lower() == ".onnx" else "trt"

        if self.backend == "onnx":
            import os
            import sys

            # On Windows, C++ LoadLibrary inside onnxruntime_providers_cuda.dll searches PATH for cudnn64_9.dll
            has_win_cudnn = os.name != "nt"
            if os.name == "nt":
                for sp in sys.path:
                    for rel in ("torch\\lib", "nvidia\\cudnn\\bin", "nvidia\\cublas\\bin"):
                        dll_dir = Path(sp) / rel
                        if dll_dir.is_dir():
                            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
                            if (dll_dir / "cudnn64_9.dll").exists() or (dll_dir / "cudnn64_8.dll").exists():
                                has_win_cudnn = True

            import onnxruntime as ort

            avail = ort.get_available_providers()
            if prefer_gpu and has_win_cudnn and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            self.sess = ort.InferenceSession(str(self.model_path), providers=providers)
            self.in_name = self.sess.get_inputs()[0].name
        else:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401

            self._cuda = cuda
            logger = trt.Logger(trt.Logger.WARNING)
            with open(self.model_path, "rb") as f, trt.Runtime(logger) as runtime:
                self.engine = runtime.deserialize_cuda_engine(f.read())
            self.context = self.engine.create_execution_context()
            self.stream = cuda.Stream()
            in_shape = (1, 3, net_hw[0], net_hw[1])
            if hasattr(self.engine, "get_binding_shape"):
                out_shape = tuple(self.engine.get_binding_shape(1))
            else:
                out_name = self.engine.get_tensor_name(1)
                out_shape = tuple(self.engine.get_tensor_shape(out_name))
            self.h_out = np.empty(out_shape, dtype=np.float32)
            self.d_in = cuda.mem_alloc(int(np.prod(in_shape) * 4))
            self.d_out = cuda.mem_alloc(self.h_out.nbytes)

    def infer(self, frame_bgr: np.ndarray, conf_thresh: float = 0.25) -> Tuple[list, float]:
        orig_hw = frame_bgr.shape[:2]
        resized = (
            frame_bgr
            if orig_hw == self.net_hw
            else cv2.resize(frame_bgr, (self.net_hw[1], self.net_hw[0]), interpolation=cv2.INTER_LINEAR)
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

        t0 = time.perf_counter()
        if self.backend == "onnx":
            raw = self.sess.run(None, {self.in_name: blob})[0]
        else:
            self._cuda.memcpy_htod_async(self.d_in, blob, self.stream)
            self.context.execute_async_v2(bindings=[int(self.d_in), int(self.d_out)], stream_handle=self.stream.handle)
            self._cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
            self.stream.synchronize()
            raw = self.h_out
        dt_ms = (time.perf_counter() - t0) * 1000.0
        dets = decode_yolo_output(raw, orig_hw=orig_hw, net_hw=self.net_hw, conf_thresh=conf_thresh)
        return dets, dt_ms


def draw_edge_detections(frame_bgr: np.ndarray, detections: list, latency_ms: float) -> np.ndarray:
    fps = 1000.0 / max(1e-3, latency_ms)
    for cid, score, (x1, y1, x2, y2) in detections:
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 180), 2)
        cv2.putText(
            frame_bgr,
            f"{CLASS_NAMES.get(cid, cid)} {score:.2f}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 180),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(frame_bgr, (0, 0), (frame_bgr.shape[1], 24), (15, 20, 28), -1)
    cv2.putText(
        frame_bgr,
        f"JETSON EDGE RUNTIME | {fps:.1f} FPS ({latency_ms:.1f} ms) | TARGETS: {len(detections)}",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 200),
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Standalone Zero-PyTorch Jetson Edge Thermal Detector")
    ap.add_argument("--model", type=Path, required=True, help="Path to .onnx or TensorRT .engine")
    ap.add_argument(
        "--source",
        type=str,
        required=True,
        help="Image path (.jpg/.png), Video path (.mp4/.avi), or Camera index/GStreamer pipeline ('0')",
    )
    ap.add_argument("--height", type=int, default=512, help="Network input height (default: 512)")
    ap.add_argument("--width", type=int, default=640, help="Network input width (default: 640)")
    ap.add_argument("--out", type=Path, default=Path("jetson_out.jpg"), help="Output image or .mp4 video path")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--show", action="store_true", help="Display live OpenCV window (for Jetson HDMI/GUI)")
    args = ap.parse_args()

    detector = StandaloneEdgeDetector(args.model, net_hw=(args.height, args.width))
    src_str = args.source.strip()
    is_cam = src_str.isdigit()
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    is_video = is_cam or (Path(src_str).suffix.lower() in video_exts)

    if not is_video:
        img = cv2.imread(src_str)
        if img is None:
            raise FileNotFoundError(f"Could not read image source: {src_str}")
        # Warm-up 1 pass so JIT/CUDA allocation isn't counted in reported frame latency
        _, _ = detector.infer(img, conf_thresh=args.conf)
        detections, latency_ms = detector.infer(img, conf_thresh=args.conf)
        print(f"Detected {len(detections)} targets in {latency_ms:.2f} ms ({1000.0 / max(1e-3, latency_ms):.1f} FPS)")
        draw_edge_detections(img, detections, latency_ms)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), img)
    else:
        cap = cv2.VideoCapture(int(src_str) if is_cam else src_str)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video/camera source: {src_str}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 512)
        fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        writer = None
        if not is_cam and args.out:
            out_vid = args.out if args.out.suffix.lower() in video_exts else args.out.with_suffix(".mp4")
            out_vid.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

        frames_n, total_ms = 0, 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                dets, dt_ms = detector.infer(frame, conf_thresh=args.conf)
                frames_n += 1
                if frames_n > 1:
                    total_ms += dt_ms
                vis = draw_edge_detections(frame, dets, dt_ms)
                if writer is not None:
                    writer.write(vis)
                if args.show:
                    cv2.imshow("Thermal-UAV Jetson Edge Runtime", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if args.show:
                cv2.destroyAllWindows()
        avg_ms = total_ms / max(1, frames_n - 1)
        print(f"Processed {frames_n} frames | Mean latency: {avg_ms:.2f} ms ({1000.0 / max(1e-3, avg_ms):.1f} FPS)")
