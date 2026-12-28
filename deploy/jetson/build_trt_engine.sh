#!/usr/bin/env bash
# ==============================================================================
# NVIDIA Jetson Nano (JetPack 4.6) & Jetson Orin Nano/NX (JetPack 5.x/6.x)
# Automated TensorRT Engine Compiler & Power/Clock Maximization Script
#
# Note: TensorRT .engine plans are GPU SM-architecture specific (Maxwell SM 5.3
# on Jetson Nano vs Ampere SM 8.7 on Jetson Orin) and MUST be compiled on-target
# from our pre-simplified Opset-12 / Opset-17 512x640 rectangular ONNX files.
# ==============================================================================

set -euo pipefail

ONNX_PATH="${1:-weights/onnx/yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx}"
ENGINE_OUT="${2:-weights/yolo11n_p2_edge_fp16.engine}"
PRECISION="${3:-fp16}" # fp16 or int8
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

if [ ! -f "$ONNX_PATH" ]; then
    echo "[ERROR] ONNX file not found: $ONNX_PATH"
    exit 1
fi

if [ ! -x "$TRTEXEC" ]; then
    TRTEXEC="$(command -v trtexec || true)"
    if [ -z "$TRTEXEC" ]; then
        echo "[ERROR] trtexec not found. Ensure NVIDIA JetPack TensorRT is installed."
        exit 1
    fi
fi

echo "[1/3] Locking Jetson Power Mode (MAXN) and Clocks for Deterministic Latency..."
if command -v nvpmodel >/dev/null 2>&1; then
    sudo nvpmodel -m 0 || true
fi
if command -v jetson_clocks >/dev/null 2>&1; then
    sudo jetson_clocks || true
fi

# Detect TensorRT version (TRT <= 8.4 uses --workspace=MB, TRT >= 8.5 uses --memPoolSize=workspace:MB)
TRT_VER="$("$TRTEXEC" --help 2>&1 | grep -o "memPoolSize" || true)"
if [ -n "$TRT_VER" ]; then
    MEM_FLAG="--memPoolSize=workspace:1024M"
else
    MEM_FLAG="--workspace=1024"
fi

PREC_FLAG="--fp16"
if [ "$PRECISION" = "int8" ]; then
    PREC_FLAG="--fp16 --int8"
fi

echo "[2/3] Compiling TensorRT Engine ($PRECISION) -> $ENGINE_OUT ..."
"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_OUT" \
    $PREC_FLAG \
    $MEM_FLAG \
    --warmUp=500 \
    --duration=5

echo "[3/3] TensorRT Engine Ready: $ENGINE_OUT"
