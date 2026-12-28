"""Unit tests for FLIR Tactical HUD rendering and Standalone Jetson NumPy YOLO Decoder/NMS."""

from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "jetson"))

from jetson_trt_runtime import decode_yolo_output, numpy_multiclass_nms
from thermal_uav.tactical_hud import TacticalDetection, apply_flir_palette, render_tactical_frame
from thermal_uav.telemetry import parse_hit_uav_telemetry


def test_flir_palettes_and_hud_rendering():
    gray = np.linspace(0, 255, 512 * 640, dtype=np.uint8).reshape(512, 640)
    for pal in ["WHITE-HOT", "BLACK-HOT", "IRONBOW", "NVG-GREEN"]:
        colored = apply_flir_palette(gray, palette=pal, use_clahe=True)
        assert colored.shape == (512, 640, 3)
        assert colored.dtype == np.uint8

    # White-Hot and Black-Hot must have inverted intensity relationship when CLAHE is disabled
    wh = apply_flir_palette(gray, palette="WHITE-HOT", use_clahe=False)
    bh = apply_flir_palette(gray, palette="BLACK-HOT", use_clahe=False)
    assert np.all(wh.astype(np.int32) + bh.astype(np.int32) == 255)

    tel = parse_hit_uav_telemetry("1_110_60_0_01234.jpg")
    dets = [
        TacticalDetection(cls_id=0, conf=0.88, xyxy=(120, 200, 136, 224), track_id=7),
        TacticalDetection(cls_id=1, conf=0.93, xyxy=(300, 250, 360, 295), track_id=12),
    ]
    hud = render_tactical_frame(gray, dets, telemetry=tel, palette="IRONBOW", track_history={})
    assert hud.shape == (512, 640, 3)


def test_jetson_standalone_decoder_and_class_aware_nms():
    # Synthetic raw tensor [1, 8, 10] -> 4 box coords + 4 operational classes
    raw = np.zeros((1, 8, 10), dtype=np.float32)
    # Anchor 0 & 1: Heavily overlapping Person boxes -> NMS must keep only highest score (Anchor 0)
    raw[0, :4, 0] = [320.0, 256.0, 40.0, 60.0]
    raw[0, 4, 0] = 0.92  # Person
    raw[0, :4, 1] = [322.0, 257.0, 40.0, 60.0]
    raw[0, 4, 1] = 0.65  # Duplicate Person

    # Anchor 2: Overlapping Car box at same coords -> Different class, so class-aware NMS MUST keep it
    raw[0, :4, 2] = [320.0, 256.0, 42.0, 62.0]
    raw[0, 5, 2] = 0.85  # Car

    decoded = decode_yolo_output(raw, orig_hw=(512, 640), net_hw=(512, 640), conf_thresh=0.25, iou_thresh=0.45)
    assert len(decoded) == 2
    kept_classes = {d[0] for d in decoded}
    assert kept_classes == {0, 1}

    keep_empty = numpy_multiclass_nms(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)))
    assert keep_empty == []


def test_exported_jetson_onnx_standalone_runtime_if_present():
    onnx_file = ROOT / "weights" / "onnx" / "yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx"
    if not onnx_file.exists():
        return
    from jetson_trt_runtime import StandaloneEdgeDetector

    det = StandaloneEdgeDetector(onnx_file, net_hw=(512, 640))
    dummy_thermal = np.full((512, 640, 3), 110, dtype=np.uint8)
    preds, latency_ms = det.infer(dummy_thermal, conf_thresh=0.25)
    assert isinstance(preds, list)
    assert latency_ms > 0.0


def test_h264_video_writer_odd_dimensions_alignment(tmp_path):
    from thermal_uav.video_pipeline import H264VideoWriter

    out_mp4 = tmp_path / "odd_dim_test.mp4"
    # Pass odd dimensions (641x513) -> H264VideoWriter must align to 640x512 without libx264 failure
    with H264VideoWriter(out_mp4, fps=12.0, width=641, height=513) as vw:
        assert vw.width == 640 and vw.height == 512
        for i in range(6):
            frame = np.full((513, 641, 3), 40 + i * 20, dtype=np.uint8)
            vw.write(frame)

    assert out_mp4.exists() and out_mp4.stat().st_size > 200
    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    ok, read_back = cap.read()
    cap.release()
    assert ok and read_back.shape == (512, 640, 3)


