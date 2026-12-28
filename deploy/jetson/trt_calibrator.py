"""
INT8 Entropy Calibrator (IInt8EntropyCalibrator2) for NVIDIA Jetson Orin Nano / Orin NX.

Calibrates TensorRT INT8 dynamic ranges on representative Day & Night LWIR thermal frames
using native 512x640 rectangular tensors so faint sub-16px human thermal signatures
are not clipped during activation quantization.

Usage on Jetson Orin:
    python deploy/jetson/trt_calibrator.py \
        --onnx weights/onnx/yolo11n_p2_edge_orin_gpu_512x640_opset17.onnx \
        --calib-dir datasets/hit_uav_4cls/images/val \
        --engine weights/yolo11n_p2_edge_int8.engine
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np


def preprocess_thermal_512x640(img_path: str, hw: tuple[int, int] = (512, 640)) -> np.ndarray:
    img = cv2.imread(img_path)
    if img.shape[0] != hw[0] or img.shape[1] != hw[1]:
        img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return blob


def build_int8_engine_on_jetson(onnx_path: Path, calib_dir: Path, engine_path: Path, max_calib: int = 160) -> None:
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT + PyCUDA are required for on-device INT8 Python calibration (pre-installed on JetPack)."
        ) from exc

    calib_files = sorted(glob.glob(str(calib_dir / "*.jpg")))[:max_calib]
    if not calib_files:
        raise FileNotFoundError(f"No calibration images found in {calib_dir}")

    class ThermalEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self, files: list[str], cache_file: str = "thermal_int8.cache"):
            super().__init__()
            self.files = files
            self.cache_file = cache_file
            self.idx = 0
            self.sample_nbytes = 1 * 3 * 512 * 640 * np.dtype(np.float32).itemsize
            self.d_input = cuda.mem_alloc(self.sample_nbytes)

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, names: list[str]):
            if self.idx >= len(self.files):
                return None
            blob = preprocess_thermal_512x640(self.files[self.idx])
            cuda.memcpy_htod(self.d_input, blob)
            self.idx += 1
            return [int(self.d_input)]

        def read_calibration_cache(self):
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "rb") as f:
                    return f.read()
            return None

        def write_calibration_cache(self, cache):
            with open(self.cache_file, "wb") as f:
                f.write(cache)

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = ThermalEntropyCalibrator(calib_files)

    serialized = builder.build_serialized_network(network, config)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"[OK] Saved calibrated INT8 TensorRT engine -> {engine_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--engine", type=Path, required=True)
    args = ap.parse_args()
    build_int8_engine_on_jetson(args.onnx, args.calib_dir, args.engine)
