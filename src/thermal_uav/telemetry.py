"""
EO/IR Gimbal Telemetry Parser & Photogrammetric Ground-Target Geometry.

Parses embedded flight metadata from HIT-UAV filenames and computes physical
Slant Range, Ground Standoff Distance, and Instantaneous Ground Sample Distance (GSD)
based on the DJI Zenmuse XT2 (FLIR Tau 2 640x512 LWIR, 17 um pixel pitch) sensor model.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SensorOptics:
    """DJI Zenmuse XT2 (FLIR Tau 2 LWIR Uncooled VOx Microbolometer) specifications."""

    resolution_w: int = 640
    resolution_h: int = 512
    pixel_pitch_um: float = 17.0  # 17 micrometer detector pitch
    focal_length_mm: float = 19.0  # Standard 19mm LWIR lens configuration

    @property
    def sensor_width_mm(self) -> float:
        return (self.resolution_w * self.pixel_pitch_um) / 1000.0

    @property
    def sensor_height_mm(self) -> float:
        return (self.resolution_h * self.pixel_pitch_um) / 1000.0

    @property
    def hfov_rad(self) -> float:
        return 2.0 * math.atan(self.sensor_width_mm / (2.0 * self.focal_length_mm))

    @property
    def vfov_rad(self) -> float:
        return 2.0 * math.atan(self.sensor_height_mm / (2.0 * self.focal_length_mm))

    @property
    def hfov_deg(self) -> float:
        return math.degrees(self.hfov_rad)

    @property
    def vfov_deg(self) -> float:
        return math.degrees(self.vfov_rad)


@dataclass(frozen=True)
class FrameTelemetry:
    """Decoded UAV flight & EO/IR gimbal state for a single thermal frame."""

    filename: str
    is_night: bool
    altitude_m: float
    gimbal_pitch_deg: float  # Depression angle below horizon (30 deg oblique -> 90 deg nadir)
    scene_flag: int
    frame_id: str

    @property
    def period_label(self) -> str:
        return "Night" if self.is_night else "Day"

    @property
    def altitude_band(self) -> str:
        if self.altitude_m <= 70:
            return "Low (60-70m)"
        if self.altitude_m <= 100:
            return "Medium (80-100m)"
        return "High (110-130m)"


@dataclass(frozen=True)
class TargetRangeEstimate:
    """Photogrammetric slant range, ground standoff, and local GSD for an image point."""

    slant_range_m: float
    ground_distance_m: float
    gsd_cm_per_px: float
    ray_depression_deg: float


DEFAULT_XT2_OPTICS = SensorOptics()


def parse_hit_uav_telemetry(filepath_or_name: str) -> Optional[FrameTelemetry]:
    """
    Decode HIT-UAV filename format: `{day_night}_{altitude_m}_{gimbal_pitch_deg}_{flag}_{frame_id}.jpg`
    Example: `1_120_60_0_04512.jpg` -> Night, 120m altitude, 60 deg gimbal depression.
    """
    stem = os.path.splitext(os.path.basename(filepath_or_name))[0]
    # Strip synthetic augmentation suffix if present (e.g. `_aug0`)
    if "_aug" in stem:
        stem = stem.split("_aug")[0]
    parts = stem.split("_")
    if len(parts) < 5:
        return None
    try:
        day_night_code = int(parts[0])
        altitude_m = float(parts[1])
        gimbal_pitch_deg = float(parts[2])
        scene_flag = int(parts[3])
        frame_id = parts[4]
    except ValueError:
        return None

    return FrameTelemetry(
        filename=os.path.basename(filepath_or_name),
        is_night=bool(day_night_code == 1),
        altitude_m=altitude_m,
        gimbal_pitch_deg=gimbal_pitch_deg,
        scene_flag=scene_flag,
        frame_id=frame_id,
    )


def estimate_target_geometry(
    altitude_m: float,
    gimbal_pitch_deg: float,
    norm_x: float = 0.5,
    norm_y: float = 0.5,
    optics: SensorOptics = DEFAULT_XT2_OPTICS,
) -> TargetRangeEstimate:
    """
    Compute physical Slant Range (m), Horizontal Ground Standoff (m), and Instantaneous GSD (cm/px)
    via pinhole ray-ground plane intersection under flat-earth local tangent assumption.

    Args:
        altitude_m: UAV height above ground level (AGL) in meters (> 0).
        gimbal_pitch_deg: Gimbal depression angle below horizon in degrees [5, 90].
        norm_x: Normalized horizontal image coordinate in [0, 1] (0.5 = optical center).
        norm_y: Normalized vertical image coordinate in [0, 1] (0.0 = top/far, 1.0 = bottom/near).
        optics: EO/IR sensor intrinsics.
    """
    if altitude_m <= 0:
        raise ValueError(f"altitude_m must be positive, got {altitude_m}")

    # Vertical & horizontal angular offsets from optical axis
    dy_angle_rad = math.atan((norm_y - 0.5) * 2.0 * math.tan(optics.vfov_rad / 2.0))
    dx_angle_rad = math.atan((norm_x - 0.5) * 2.0 * math.tan(optics.hfov_rad / 2.0))

    # Clamp effective depression angle to [5 deg, 90 deg] to avoid horizon singularity
    ray_dep_deg = max(5.0, min(90.0, gimbal_pitch_deg + math.degrees(dy_angle_rad)))
    ray_dep_rad = math.radians(ray_dep_deg)

    vertical_plane_slant = altitude_m / math.sin(ray_dep_rad)
    slant_range_m = vertical_plane_slant / max(math.cos(dx_angle_rad), 1e-3)
    ground_distance_m = (altitude_m / math.tan(ray_dep_rad)) / max(math.cos(dx_angle_rad), 1e-3)

    # Instantaneous Ground Sample Distance (cm/pixel) at target slant range
    gsd_m_per_px = (slant_range_m * (optics.pixel_pitch_um * 1e-6)) / (optics.focal_length_mm * 1e-3)
    gsd_cm_per_px = gsd_m_per_px * 100.0

    return TargetRangeEstimate(
        slant_range_m=round(slant_range_m, 2),
        ground_distance_m=round(ground_distance_m, 2),
        gsd_cm_per_px=round(gsd_cm_per_px, 2),
        ray_depression_deg=round(ray_dep_deg, 2),
    )
