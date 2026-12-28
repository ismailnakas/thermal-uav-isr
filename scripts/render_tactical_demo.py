"""
CLI Entrypoint: Render Multi-Palette Tactical EO/IR HUD Showcase Grid & Animated
Multi-Target Tracking GIF on Test-Set Sortie Sequences for the GitHub README.
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Deque, Tuple

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_uav.tactical_hud import TacticalDetection, render_tactical_frame
from thermal_uav.telemetry import parse_hit_uav_telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Tactical EO/IR HUD showcase and GIF.")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "yolo11s_p2_highres.pt")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "datasets" / "hit_uav_4cls" / "images" / "test")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--imgsz", type=int, default=768)
    args = parser.parse_args()

    if not args.weights.exists():
        fallback = ROOT / "weights" / "yolo11n_p2_edge.pt"
        args.weights = fallback
        args.imgsz = 640

    model = YOLO(str(args.weights))
    model_label = "YOLO11s-P2 (768)" if "yolo11s" in args.weights.name else "YOLO11n-P2 (640)"
    test_imgs = sorted(glob.glob(str(args.test_dir / "*.jpg")))

    # Score frames by target diversity & altitude variety to pick 4 authentic operational scenes
    scored = []
    for ip in test_imgs:
        tel = parse_hit_uav_telemetry(ip)
        res = model.predict(ip, imgsz=args.imgsz, conf=0.30, verbose=False)[0]
        n_det = len(res.boxes) if res.boxes is not None else 0
        n_cls = len(set(res.boxes.cls.cpu().numpy().astype(int))) if n_det > 0 else 0
        scored.append((n_cls * 10 + min(n_det, 14), ip, tel, res))

    scored.sort(key=lambda x: x[0], reverse=True)
    palettes = ["WHITE-HOT", "IRONBOW", "BLACK-HOT", "NVG-GREEN"]
    chosen = []
    used_alts = set()
    for _, ip, tel, res in scored:
        alt_key = int(tel.altitude_m) if tel else 0
        if alt_key not in used_alts or len(chosen) < 4:
            chosen.append((ip, tel, res))
            used_alts.add(alt_key)
        if len(chosen) == 4:
            break

    panels = []
    for (ip, tel, res), pal in zip(chosen, palettes):
        raw = cv2.imread(ip)
        t0 = time.perf_counter()
        _ = model.predict(raw, imgsz=args.imgsz, conf=0.30, verbose=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, c, s in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
            ):
                dets.append(TacticalDetection(cls_id=int(c), conf=float(s), xyxy=tuple(map(int, np.round(b)))))

        hud = render_tactical_frame(
            raw,
            dets,
            telemetry=tel,
            palette=pal,
            use_clahe=(pal in ("WHITE-HOT", "NVG-GREEN")),
            model_label=model_label,
            latency_ms=dt_ms,
        )
        panels.append(hud)

    # Assemble 2x2 Tactical EO/IR Grid
    sep_v = np.full((panels[0].shape[0], 6, 3), (30, 41, 59), dtype=np.uint8)
    top_row = np.hstack([panels[0], sep_v, panels[1]])
    bot_row = np.hstack([panels[2], sep_v, panels[3]])
    sep_h = np.full((6, top_row.shape[1], 3), (30, 41, 59), dtype=np.uint8)
    grid = np.vstack([top_row, sep_h, bot_row])

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    showcase_path = args.assets_dir / "tactical_hud_showcase.png"
    cv2.imwrite(str(showcase_path), grid)
    print(f"[OK] Saved 4-palette Tactical HUD showcase -> {showcase_path}")

    # Build a contiguous frame sequence across all splits (val/test) for smooth ByteTrack animated GIF
    all_imgs = sorted(
        glob.glob(str(ROOT / "datasets" / "hit_uav_4cls" / "images" / "test" / "*.jpg"))
        + glob.glob(str(ROOT / "datasets" / "hit_uav_4cls" / "images" / "val" / "*.jpg")),
        key=lambda p: parse_hit_uav_telemetry(p).frame_id if parse_hit_uav_telemetry(p) else p,
    )

    # Find best consecutive frame-ID cluster (same altitude & gimbal angle, small frame_id delta)
    best_cluster = []
    cur_cluster = []
    prev_tel = None
    for ip in all_imgs:
        tel = parse_hit_uav_telemetry(ip)
        if tel is None:
            continue
        if (
            prev_tel is not None
            and tel.altitude_m == prev_tel.altitude_m
            and tel.gimbal_pitch_deg == prev_tel.gimbal_pitch_deg
            and tel.is_night == prev_tel.is_night
            and abs(int(tel.frame_id) - int(prev_tel.frame_id)) <= 25
        ):
            cur_cluster.append((ip, tel))
        else:
            if len(cur_cluster) > len(best_cluster):
                best_cluster = cur_cluster
            cur_cluster = [(ip, tel)]
        prev_tel = tel
    if len(cur_cluster) > len(best_cluster):
        best_cluster = cur_cluster

    seq_frames = best_cluster[:24] if len(best_cluster) >= 8 else [(p, parse_hit_uav_telemetry(p)) for p in test_imgs[:18]]
    tracker_model = YOLO(str(args.weights))
    history: Dict[int, Deque[Tuple[int, int]]] = {}
    pil_frames = []

    for idx, (ip, tel) in enumerate(seq_frames):
        raw = cv2.imread(ip)
        t0 = time.perf_counter()
        res = tracker_model.track(
            raw,
            imgsz=args.imgsz,
            conf=0.28,
            iou=0.5,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            ids = (
                res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None
                else [None] * len(res.boxes)
            )
            for b, c, s, tid in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
                ids,
            ):
                dets.append(
                    TacticalDetection(
                        cls_id=int(c),
                        conf=float(s),
                        xyxy=tuple(map(int, np.round(b))),
                        track_id=int(tid) if tid is not None else None,
                    )
                )

        pal_mode = "WHITE-HOT" if idx < len(seq_frames) // 2 else "IRONBOW"
        hud_bgr = render_tactical_frame(
            raw,
            dets,
            telemetry=tel,
            palette=pal_mode,
            use_clahe=True,
            model_label=model_label,
            latency_ms=dt_ms,
            track_history=history,
        )
        hud_rgb = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(hud_rgb))

    if pil_frames:
        gif_path = args.assets_dir / "tactical_hud_tracking.gif"
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=220,
            loop=0,
            optimize=True,
        )
        print(f"[OK] Saved animated Tactical EO/IR HUD GIF ({len(pil_frames)} frames) -> {gif_path}")


if __name__ == "__main__":
    main()
