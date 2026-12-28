"""
Tactical EO/IR Video Stream Processor, Multi-Target Tracker (ByteTrack / BoT-SORT)
& Browser-Native H.264 MP4 Encoder.
"""

from __future__ import annotations

import subprocess
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from thermal_uav import OPERATIONAL_CLASSES
from thermal_uav.tactical_hud import TacticalDetection, render_tactical_frame
from thermal_uav.telemetry import FrameTelemetry, estimate_target_geometry


class H264VideoWriter:
    """
    Universal H.264 (`libx264`, `yuv420p`, `+faststart`) MP4 encoder backed by `imageio-ffmpeg`
    so output videos play natively in all HTML5 web browsers (`st.video`), VLC, and mobile/desktop players.
    Automatically enforces even frame dimensions required by `yuv420p`.
    """

    def __init__(self, output_path: str | Path, fps: float, width: int, height: int):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, min(120.0, float(fps)))
        # yuv420p requires width & height divisible by 2
        self.width = width if width % 2 == 0 else width - 1
        self.height = height if height % 2 == 0 else height - 1
        self._proc: Optional[subprocess.Popen] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None

        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.width}x{self.height}",
                "-pix_fmt",
                "bgr24",
                "-r",
                f"{self.fps:.2f}",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = frame_bgr[: self.height, : self.width]
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=30)
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "H264VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


@dataclass
class TrackSummaryRecord:
    track_id: int
    cls_id: int
    frames_seen: int = 0
    peak_conf: float = 0.0
    min_slant_m: float = 99999.0
    max_slant_m: float = 0.0


@dataclass
class VideoMissionDebrief:
    output_video_path: Path
    source_fps: float
    output_fps: float
    processed_frames: int
    mean_latency_ms: float
    mean_inference_fps: float
    peak_simultaneous_targets: int
    unique_tracks_total: int
    unique_tracks_by_class: Dict[str, int] = field(default_factory=dict)
    frame_target_timeline: List[int] = field(default_factory=list)
    track_table: List[dict] = field(default_factory=list)


def process_tactical_video(
    video_source_path: str | Path,
    output_video_path: str | Path,
    weight_path: str | Path,
    imgsz: int = 768,
    conf_thresh: float = 0.28,
    tracker_name: str = "bytetrack.yaml",
    use_sahi: bool = False,
    palette: str = "WHITE-HOT",
    use_clahe: bool = True,
    altitude_m: float = 100.0,
    gimbal_pitch_deg: float = 60.0,
    telemetry: Optional[FrameTelemetry] = None,
    frame_stride: int = 1,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, np.ndarray, float, int, int], None]] = None,
) -> VideoMissionDebrief:
    """
    Process a thermal LWIR video file through YOLO11/YOLO11-P2 + ByteTrack/BoT-SORT (or SAHI),
    render MIL-STD EO/IR HUD symbology & trajectory trails, encode browser-playable H.264 MP4,
    and compile a Post-Sortie Mission Debrief.
    """
    cap = cv2.VideoCapture(str(video_source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video stream: {video_source_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or np.isnan(src_fps) or src_fps <= 1.0:
        src_fps = 15.0
    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_stride = max(1, int(frame_stride))
    out_fps = max(4.0, src_fps / float(frame_stride))

    expected_frames = total_raw_frames // frame_stride if total_raw_frames > 0 else 0
    if max_frames is not None and max_frames > 0:
        expected_frames = min(expected_frames, max_frames) if expected_frames > 0 else max_frames

    # Lazy-import Ultralytics/PyTorch so H264VideoWriter works standalone in lightweight/CI environments
    from ultralytics import YOLO
    from thermal_uav.evaluator import predict_sahi_sliced

    # Fresh model instance so tracker Kalman states never leak across separate video sorties
    tracker_model = YOLO(str(weight_path))
    mode_tag = "+SAHI" if use_sahi else f"+{Path(tracker_name).stem.upper()}"
    model_label = f"{Path(weight_path).stem}{mode_tag}"

    track_history: Dict[int, Deque[Tuple[int, int]]] = {}
    track_registry: Dict[int, TrackSummaryRecord] = {}
    latencies_ms: List[float] = []
    timeline_counts: List[int] = []
    peak_targets = 0
    processed_idx = 0
    raw_idx = 0

    eff_alt = telemetry.altitude_m if telemetry is not None else altitude_m
    eff_pitch = telemetry.gimbal_pitch_deg if telemetry is not None else gimbal_pitch_deg

    out_path = Path(output_video_path)
    try:
        with H264VideoWriter(out_path, fps=out_fps, width=width, height=height) as writer:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                raw_idx += 1
                if (raw_idx - 1) % frame_stride != 0:
                    continue
                if max_frames is not None and max_frames > 0 and processed_idx >= max_frames:
                    break

                t0 = time.perf_counter()
                dets: List[TacticalDetection] = []

                if use_sahi:
                    sahi_preds = predict_sahi_sliced(tracker_model, frame_bgr, imgsz=640, conf=conf_thresh)
                    for cid, sc, box in sahi_preds:
                        dets.append(
                            TacticalDetection(
                                cls_id=int(cid),
                                conf=float(sc),
                                xyxy=tuple(map(int, np.round(box))),
                                track_id=None,
                            )
                        )
                else:
                    res = tracker_model.track(
                        frame_bgr,
                        imgsz=imgsz,
                        conf=conf_thresh,
                        iou=0.50,
                        persist=True,
                        tracker=tracker_name,
                        verbose=False,
                    )[0]
                    if res.boxes is not None and len(res.boxes) > 0:
                        ids = (
                            res.boxes.id.detach().cpu().numpy().astype(int)
                            if res.boxes.id is not None
                            else [None] * len(res.boxes)
                        )
                        for box, cid, sc, tid in zip(
                            res.boxes.xyxy.detach().cpu().numpy(),
                            res.boxes.cls.detach().cpu().numpy().astype(int),
                            res.boxes.conf.detach().cpu().numpy(),
                            ids,
                        ):
                            xyxy = tuple(map(int, np.round(box)))
                            track_int = int(tid) if tid is not None else None
                            dets.append(
                                TacticalDetection(
                                    cls_id=int(cid),
                                    conf=float(sc),
                                    xyxy=xyxy,
                                    track_id=track_int,
                                )
                            )
                            if track_int is not None:
                                geo = estimate_target_geometry(
                                    eff_alt,
                                    eff_pitch,
                                    norm_x=((xyxy[0] + xyxy[2]) * 0.5) / float(width),
                                    norm_y=xyxy[3] / float(height),
                                )
                                rec = track_registry.setdefault(
                                    track_int, TrackSummaryRecord(track_id=track_int, cls_id=int(cid))
                                )
                                rec.frames_seen += 1
                                rec.peak_conf = max(rec.peak_conf, float(sc))
                                rec.min_slant_m = min(rec.min_slant_m, geo.slant_range_m)
                                rec.max_slant_m = max(rec.max_slant_m, geo.slant_range_m)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)

                hud_bgr = render_tactical_frame(
                    frame_bgr,
                    dets,
                    telemetry=telemetry,
                    altitude_m=eff_alt,
                    gimbal_pitch_deg=eff_pitch,
                    palette=palette,
                    use_clahe=use_clahe,
                    model_label=model_label,
                    latency_ms=dt_ms,
                    track_history=track_history,
                )
                writer.write(hud_bgr)

                processed_idx += 1
                n_cur = len(dets)
                timeline_counts.append(n_cur)
                peak_targets = max(peak_targets, n_cur)

                if progress_callback is not None:
                    progress_callback(
                        processed_idx,
                        max(processed_idx, expected_frames),
                        hud_bgr,
                        dt_ms,
                        n_cur,
                        len(track_registry),
                    )
    finally:
        cap.release()

    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    mean_fps = 1000.0 / max(0.1, mean_lat) if mean_lat > 0 else 0.0

    cls_track_counts = Counter(r.cls_id for r in track_registry.values())
    unique_by_cls = {OPERATIONAL_CLASSES[cid]: int(cls_track_counts[cid]) for cid in sorted(OPERATIONAL_CLASSES)}

    track_rows = []
    for tid in sorted(track_registry.keys()):
        r = track_registry[tid]
        track_rows.append(
            {
                "Track ID": f"#{r.track_id}",
                "Class": OPERATIONAL_CLASSES.get(r.cls_id, str(r.cls_id)),
                "Frames Locked": r.frames_seen,
                "Peak Conf": f"{r.peak_conf * 100:.1f}%",
                "Slant Range Span (m)": f"{r.min_slant_m:.1f} – {r.max_slant_m:.1f}",
            }
        )

    return VideoMissionDebrief(
        output_video_path=out_path,
        source_fps=round(src_fps, 2),
        output_fps=round(out_fps, 2),
        processed_frames=processed_idx,
        mean_latency_ms=round(mean_lat, 2),
        mean_inference_fps=round(mean_fps, 1),
        peak_simultaneous_targets=peak_targets,
        unique_tracks_total=len(track_registry),
        unique_tracks_by_class=unique_by_cls,
        frame_target_timeline=timeline_counts,
        track_table=track_rows,
    )
