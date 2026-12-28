"""Unit tests for LWIR thermal DontCare annular background masking and bounding-box integrity."""

from __future__ import annotations

import numpy as np

from thermal_uav.data_pipeline import BoxRecord, box_iou_xyxy, mask_dontcare_regions_thermal


def test_annular_dontcare_masking_protects_valid_targets():
    rng = np.random.default_rng(123)
    # Uniform cool thermal background (intensity 90)
    img = np.full((512, 640), 90, dtype=np.uint8)

    # Inject an ambiguous hot DontCare anomaly at (100..140, 100..140)
    img[100:140, 100:140] = 245
    dc_box = BoxRecord(cls_id=4, xc=120.0 / 640.0, yc=120.0 / 512.0, w=40.0 / 640.0, h=40.0 / 512.0)

    # Inject a valid overlapping Person signature at (130..150, 130..150)
    img[130:150, 130:150] = 250
    valid_person = BoxRecord(cls_id=0, xc=140.0 / 640.0, yc=140.0 / 512.0, w=20.0 / 640.0, h=20.0 / 512.0)

    masked = mask_dontcare_regions_thermal(img, [dc_box], [valid_person], rng)

    # Unprotected DontCare core (105..125, 105..125) must now match ~90 thermal background, NOT 245
    assert float(masked[105:125, 105:125].mean()) < 110.0
    # Protected overlapping valid Person region (132..148, 132..148) must remain untouched at 250
    assert np.all(masked[132:148, 132:148] == 250)


def test_box_record_clamping_and_iou():
    b = BoxRecord(cls_id=1, xc=0.5, yc=0.5, w=0.2, h=0.2)
    x1, y1, x2, y2 = b.to_xyxy(640, 512)
    assert (x1, y1, x2, y2) == (256, 205, 384, 307)
    assert box_iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
