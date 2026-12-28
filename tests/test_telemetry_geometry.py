"""Unit tests for UAV telemetry parsing and DJI Zenmuse XT2 photogrammetric slant-range/GSD math."""

from __future__ import annotations

import math
import pytest

from thermal_uav.telemetry import (
    DEFAULT_XT2_OPTICS,
    estimate_target_geometry,
    parse_hit_uav_telemetry,
)


def test_parse_hit_uav_telemetry_standard_and_augmented():
    tel_day = parse_hit_uav_telemetry("0_60_30_0_01618.jpg")
    assert tel_day is not None
    assert not tel_day.is_night
    assert tel_day.period_label == "Day"
    assert tel_day.altitude_m == 60.0
    assert tel_day.gimbal_pitch_deg == 30.0
    assert tel_day.altitude_band == "Low (60-70m)"

    tel_night_aug = parse_hit_uav_telemetry("/tmp/1_130_80_0_04912_aug2.jpg")
    assert tel_night_aug is not None
    assert tel_night_aug.is_night
    assert tel_night_aug.period_label == "Night"
    assert tel_night_aug.altitude_m == 130.0
    assert tel_night_aug.gimbal_pitch_deg == 80.0
    assert tel_night_aug.altitude_band == "High (110-130m)"

    assert parse_hit_uav_telemetry("custom_thermal_frame.png") is None


def test_nadir_geometry_exact_invariants():
    # At 90 deg nadir (vertical look-down) on optical axis, slant range == altitude and ground standoff == 0
    geo = estimate_target_geometry(altitude_m=100.0, gimbal_pitch_deg=90.0, norm_x=0.5, norm_y=0.5)
    assert math.isclose(geo.slant_range_m, 100.0, abs_tol=0.05)
    assert math.isclose(geo.ground_distance_m, 0.0, abs_tol=0.05)
    expected_gsd_cm = (100.0 * 17e-6 / 19e-3) * 100.0
    assert math.isclose(geo.gsd_cm_per_px, expected_gsd_cm, abs_tol=0.05)


def test_oblique_30deg_slant_range():
    # sin(30 deg) == 0.5 -> slant range at optical center must be 2 * altitude
    geo = estimate_target_geometry(altitude_m=80.0, gimbal_pitch_deg=30.0, norm_x=0.5, norm_y=0.5)
    assert math.isclose(geo.slant_range_m, 160.0, abs_tol=0.1)
    assert geo.ground_distance_m > 130.0


def test_gsd_monotonic_with_altitude_and_invalid_altitude():
    g60 = estimate_target_geometry(60.0, 60.0)
    g130 = estimate_target_geometry(130.0, 60.0)
    assert g130.gsd_cm_per_px > g60.gsd_cm_per_px
    assert DEFAULT_XT2_OPTICS.hfov_deg > DEFAULT_XT2_OPTICS.vfov_deg

    with pytest.raises(ValueError):
        estimate_target_geometry(altitude_m=0.0, gimbal_pitch_deg=45.0)
