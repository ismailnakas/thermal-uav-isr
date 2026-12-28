"""
MIL-STD EO/IR Gimbal Tactical Heads-Up Display (HUD) Renderer & Multi-Target Tracker.

Simulates operational Electro-Optical / Infrared (EO/IR) gimbal payload symbology
and Tactical Ground Control Station (GCS) overlays:
- Radiometric Thermal Polarity Modes: WHITE-HOT, BLACK-HOT, IRONBOW, NVG-PHOSPHOR
- Optional CLAHE Local Contrast Enhancement
- Corner-Bracket Tactical Target Lock-On Reticles + Centroid Track Trails
- Real-Time Photogrammetric Slant Range (m) & Instantaneous GSD (cm/px) Overlay
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from thermal_uav import OPERATIONAL_CLASSES
from thermal_uav.data_pipeline import apply_thermal_clahe
from thermal_uav.telemetry import FrameTelemetry, estimate_target_geometry


# BGR Tactical Class Palette
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (80, 95, 255),   # Person: High-Alert Coral/Red
    1: (255, 220, 0),   # Car: Tactical Cyan
    2: (110, 240, 70),  # Bicycle: Tactical Lime
    3: (245, 130, 200), # OtherVehicle: Heavy Asset Magenta
}

SHORT_CLS = {0: "PER", 1: "CAR", 2: "BIC", 3: "OVH"}


@dataclass
class TacticalDetection:
    cls_id: int
    conf: float
    xyxy: Tuple[int, int, int, int]
    track_id: Optional[int] = None


def apply_flir_palette(
    img_bgr_or_gray: np.ndarray,
    palette: str = "WHITE-HOT",
    use_clahe: bool = False,
) -> np.ndarray:
    """Convert single-channel LWIR intensity into tactical EO/IR display palette (BGR)."""
    if img_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray.copy()

    if use_clahe:
        gray = apply_thermal_clahe(gray, clip_limit=2.2, tile_grid=8)

    mode = palette.upper()
    if mode == "BLACK-HOT":
        inv = 255 - gray
        return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    if mode == "IRONBOW":
        return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    if mode == "NVG-GREEN":
        zeros = np.zeros_like(gray)
        green = np.clip(gray.astype(np.float32) * 1.05, 0, 255).astype(np.uint8)
        tint = (gray * 0.22).astype(np.uint8)
        return cv2.merge([tint, green, tint])
    # Default: WHITE-HOT
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_corner_reticle(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    locked: bool = False,
) -> None:
    """Draw military L-bracket corner lock reticle instead of plain solid rectangles."""
    bw, bh = max(4, x2 - x1), max(4, y2 - y1)
    # Subtle faint bounding box frame
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    arm = max(3, min(10, int(min(bw, bh) * 0.32)))
    th = 2
    # Top-left
    cv2.line(canvas, (x1, y1), (x1 + arm, y1), color, th, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + arm), color, th, cv2.LINE_AA)
    # Top-right
    cv2.line(canvas, (x2, y1), (x2 - arm, y1), color, th, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + arm), color, th, cv2.LINE_AA)
    # Bottom-left
    cv2.line(canvas, (x1, y2), (x1 + arm, y2), color, th, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - arm), color, th, cv2.LINE_AA)
    # Bottom-right
    cv2.line(canvas, (x2, y2), (x2 - arm, y2), color, th, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - arm), color, th, cv2.LINE_AA)

    if locked and bw >= 12 and bh >= 12:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(canvas, (cx, cy), 1, color, -1, cv2.LINE_AA)


def draw_boresight_hud(
    canvas: np.ndarray,
    altitude_m: float,
    gimbal_pitch_deg: float,
    period_label: str,
    palette_name: str,
    model_label: str,
    latency_ms: float,
    detections: List[TacticalDetection],
) -> None:
    """Render EO/IR gimbal optical boresight reticle and top/bottom MIL-STD telemetry banners."""
    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    hud_cyan = (235, 225, 110)  # Crisp tactical HUD cyan-green

    # Center gimbal boresight crosshair with deadzone gap
    gap, span = 10, 26
    cv2.line(canvas, (cx - span, cy), (cx - gap, cy), hud_cyan, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx + gap, cy), (cx + span, cy), hud_cyan, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - span), (cx, cy - gap), hud_cyan, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy + gap), (cx, cy + span), hud_cyan, 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, hud_cyan, 1, cv2.LINE_AA)

    # Center optical axis slant range & GSD
    center_geo = estimate_target_geometry(altitude_m=altitude_m, gimbal_pitch_deg=gimbal_pitch_deg)

    # Semi-transparent top & bottom status bars
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 26), (16, 20, 28), -1)
    cv2.rectangle(overlay, (0, h - 26), (w, h), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, dst=canvas)

    top_txt = (
        f"EO/IR LWIR {w}x{h} | {palette_name} | ALT:{altitude_m:.0f}m AGL | "
        f"PITCH:-{gimbal_pitch_deg:.0f}deg | SLANT:{center_geo.slant_range_m:.0f}m | "
        f"GSD:{center_geo.gsd_cm_per_px:.1f}cm/px | {period_label.upper()}"
    )
    cv2.putText(canvas, top_txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 245, 250), 1, cv2.LINE_AA)

    cnt = Counter(d.cls_id for d in detections)
    fps = 1000.0 / max(0.1, latency_ms)
    bot_txt = (
        f"{model_label} | {fps:.1f} FPS ({latency_ms:.1f}ms) | "
        f"TRK:{len(detections)} [PER:{cnt[0]} CAR:{cnt[1]} BIC:{cnt[2]} OVH:{cnt[3]}] | "
        f"SYS:LOCK-ACTIVE"
    )
    cv2.putText(canvas, bot_txt, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.39, hud_cyan, 1, cv2.LINE_AA)


def render_tactical_frame(
    raw_img: np.ndarray,
    detections: List[TacticalDetection],
    telemetry: Optional[FrameTelemetry] = None,
    altitude_m: float = 100.0,
    gimbal_pitch_deg: float = 60.0,
    palette: str = "WHITE-HOT",
    use_clahe: bool = False,
    model_label: str = "YOLO11s-P2",
    latency_ms: float = 5.0,
    track_history: Optional[Dict[int, Deque[Tuple[int, int]]]] = None,
) -> np.ndarray:
    """Compose complete tactical EO/IR HUD frame with targets, slant ranges, and optional track trails."""
    if telemetry is not None:
        altitude_m = telemetry.altitude_m
        gimbal_pitch_deg = telemetry.gimbal_pitch_deg
        period_label = telemetry.period_label
    else:
        period_label = "THERMAL"

    canvas = apply_flir_palette(raw_img, palette=palette, use_clahe=use_clahe)
    h, w = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        color = CLASS_COLORS_BGR.get(det.cls_id, (0, 255, 180))
        draw_corner_reticle(canvas, x1, y1, x2, y2, color=color, locked=(det.conf >= 0.60))

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if det.track_id is not None and track_history is not None:
            pts = track_history.setdefault(det.track_id, deque(maxlen=18))
            pts.append((cx, cy))
            if len(pts) >= 2:
                pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts_arr], False, color, 1, cv2.LINE_AA)

        geo = estimate_target_geometry(
            altitude_m=altitude_m,
            gimbal_pitch_deg=gimbal_pitch_deg,
            norm_x=cx / float(w),
            norm_y=y2 / float(h),
        )
        tid_prefix = f"#{det.track_id} " if det.track_id is not None else ""
        tag = f"{tid_prefix}{SHORT_CLS.get(det.cls_id, 'TGT')} {int(det.conf * 100)}% {geo.slant_range_m:.0f}m"

        (tw, th_txt), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        ty = y1 - 4 if y1 > 34 else min(h - 30, y2 + th_txt + 5)
        cv2.rectangle(canvas, (x1, ty - th_txt - 2), (min(w - 2, x1 + tw + 4), ty + 2), (12, 16, 22), -1)
        cv2.putText(canvas, tag, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)

    draw_boresight_hud(
        canvas,
        altitude_m=altitude_m,
        gimbal_pitch_deg=gimbal_pitch_deg,
        period_label=period_label,
        palette_name=palette.upper(),
        model_label=model_label,
        latency_ms=latency_ms,
        detections=detections,
    )
    return canvas
