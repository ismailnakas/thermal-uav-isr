"""
Tactical EO/IR Ground Control Station (GCS) Interactive Streamlit Dashboard.
Supports:
1. HIT-UAV Test Sortie Frame Browser
2. Custom LWIR Thermal Image Upload (.jpg, .png, .bmp, .tif)
3. Tactical LWIR Video Upload & Live Multi-Target Tracking (.mp4, .avi, .mov, .mkv, .webm)
   with ByteTrack / BoT-SORT trajectory trails, browser-native H.264 MP4 playback & download.

Run locally:
    streamlit run app/gcs_dashboard.py
"""

from __future__ import annotations

import glob
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_uav import OPERATIONAL_CLASSES
from thermal_uav.evaluator import predict_sahi_sliced
from thermal_uav.tactical_hud import TacticalDetection, render_tactical_frame
from thermal_uav.telemetry import estimate_target_geometry, parse_hit_uav_telemetry
from thermal_uav.video_pipeline import process_tactical_video


st.set_page_config(
    page_title="EO/IR Thermal UAV Ground Control Station",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 UAV EO/IR Thermal ISR — Tactical Ground Control Station")
st.caption(
    "High-Altitude LWIR Small-Target Detection (Stride-4 P2 Head), ByteTrack Multi-Target Video Tracking, "
    "SAHI Sliced Inference, Photogrammetric Slant-Range / GSD Telemetry & FLIR Radiometric Display"
)


@st.cache_resource
def load_detector(weight_path: str) -> YOLO:
    return YOLO(weight_path)


weights_dir = ROOT / "weights"
available_weights = sorted([p for p in weights_dir.glob("*.pt")]) if weights_dir.exists() else []

with st.sidebar:
    st.header("🛰️ Payload & Model Configuration")
    if available_weights:
        selected_pt = st.selectbox(
            "Detection Engine",
            options=available_weights,
            format_func=lambda p: p.name,
            index=len(available_weights) - 1,
        )
    else:
        st.warning("No trained checkpoints found in `weights/`. Run `python scripts/train.py` first.")
        st.stop()

    palette = st.selectbox("FLIR Thermal Polarity", ["WHITE-HOT", "IRONBOW", "BLACK-HOT", "NVG-GREEN"])
    use_clahe = st.checkbox("CLAHE Local Contrast Enhancement", value=True)
    use_sahi = st.checkbox("Enable SAHI High-Altitude Tiling (384×384)", value=False)
    conf_thresh = st.slider("Detection Confidence Threshold", 0.10, 0.85, 0.28, 0.02)

    st.divider()
    st.header("📐 Gimbal Flight Telemetry")
    override_tel = st.checkbox("Override Filename Telemetry", value=False)
    manual_alt = st.slider("UAV Altitude AGL [m]", 30, 250, 100, 5)
    manual_pitch = st.slider("Gimbal Depression Angle [deg]", 15, 90, 60, 5)

test_imgs = sorted(glob.glob(str(ROOT / "datasets" / "hit_uav_4cls" / "images" / "test" / "*.jpg")))
demo_video_path = ROOT / "assets" / "demo_thermal_sortie.mp4"

tab_live, tab_img, tab_video = st.tabs(
    [
        "📡 HIT-UAV Test Sortie Browser",
        "🖼️ Custom LWIR Image Upload",
        "🎬 Tactical Video Stream & Tracking",
    ]
)

model = load_detector(str(selected_pt))
default_imgsz = 768 if "highres" in selected_pt.name else 640


def process_and_display_image(img_bgr: np.ndarray, filename: str) -> None:
    tel = None if override_tel else parse_hit_uav_telemetry(filename)
    alt = tel.altitude_m if tel else float(manual_alt)
    pitch = tel.gimbal_pitch_deg if tel else float(manual_pitch)

    t0 = time.perf_counter()
    if use_sahi:
        raw_preds = predict_sahi_sliced(model, img_bgr, imgsz=640, conf=conf_thresh)
        dets = [
            TacticalDetection(cls_id=c, conf=s, xyxy=tuple(map(int, np.round(b))))
            for c, s, b in raw_preds
        ]
    else:
        res = model.predict(img_bgr, imgsz=default_imgsz, conf=conf_thresh, verbose=False)[0]
        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, c, s in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
            ):
                dets.append(TacticalDetection(cls_id=int(c), conf=float(s), xyxy=tuple(map(int, np.round(b)))))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    hud_bgr = render_tactical_frame(
        img_bgr,
        dets,
        telemetry=tel,
        altitude_m=alt,
        gimbal_pitch_deg=pitch,
        palette=palette,
        use_clahe=use_clahe,
        model_label=f"{selected_pt.stem}{'+SAHI' if use_sahi else ''}",
        latency_ms=dt_ms,
    )

    center_geo = estimate_target_geometry(altitude_m=alt, gimbal_pitch_deg=pitch)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Targets", len(dets))
    c2.metric("Inference Latency", f"{dt_ms:.1f} ms ({1000.0 / max(0.1, dt_ms):.1f} FPS)")
    c3.metric("Optical Axis Slant Range", f"{center_geo.slant_range_m:.1f} m")
    c4.metric("Instantaneous GSD", f"{center_geo.gsd_cm_per_px:.2f} cm/px")

    col_l, col_r = st.columns([1.55, 1.0])
    with col_l:
        st.image(
            cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB),
            caption=f"Tactical EO/IR HUD — {filename}",
            use_container_width=True,
        )
    with col_r:
        st.subheader("Target Lock Telemetry Table")
        if dets:
            ih, iw = img_bgr.shape[:2]
            rows = []
            for idx, d in enumerate(dets, 1):
                x1, y1, x2, y2 = d.xyxy
                geo = estimate_target_geometry(alt, pitch, norm_x=((x1 + x2) / 2.0) / iw, norm_y=y2 / float(ih))
                rows.append(
                    {
                        "Target #": idx,
                        "Class": OPERATIONAL_CLASSES.get(d.cls_id, str(d.cls_id)),
                        "Conf": f"{d.conf * 100:.1f}%",
                        "Size (px)": f"{x2 - x1}×{y2 - y1}",
                        "Slant Range (m)": geo.slant_range_m,
                        "Ground Dist (m)": geo.ground_distance_m,
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No thermal signatures above threshold.")


with tab_live:
    if test_imgs:
        idx = st.slider("Select Test Sortie Frame", 0, len(test_imgs) - 1, 15)
        chosen_path = Path(test_imgs[idx])
        process_and_display_image(cv2.imread(str(chosen_path)), chosen_path.name)
    else:
        st.warning("Test images not found in `datasets/hit_uav_4cls/images/test`.")

with tab_img:
    uploaded_img = st.file_uploader(
        "Upload Thermal LWIR Frame (.jpg, .jpeg, .png, .bmp, .tif, .tiff)",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key="img_uploader",
    )
    if uploaded_img is not None:
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        decoded = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if decoded is not None:
            process_and_display_image(decoded, uploaded_img.name)
        else:
            st.error("Could not decode the uploaded image file.")

with tab_video:
    st.subheader("🎬 EO/IR Gimbal Video Stream & Multi-Target Tracking (ByteTrack / BoT-SORT)")
    v_col1, v_col2, v_col3, v_col4 = st.columns([1.4, 1.1, 0.9, 1.0])
    with v_col1:
        source_mode = st.radio(
            "Video Source",
            options=["📤 Upload Custom Video", "🛩️ Built-in Demo Thermal Sortie"]
            if demo_video_path.exists()
            else ["📤 Upload Custom Video"],
            horizontal=True,
        )
    with v_col2:
        tracker_choice = st.selectbox(
            "Multi-Target Tracker",
            options=[
                ("ByteTrack (Kalman + Motion Trails)", "bytetrack.yaml"),
                ("BoT-SORT (Camera Motion Compensated)", "botsort.yaml"),
            ],
            format_func=lambda x: x[0],
            disabled=use_sahi,
        )
    with v_col3:
        frame_stride = st.selectbox("Frame Stride", options=[1, 2, 3], index=0, format_func=lambda s: f"{s}x (Every {s} frame)")
    with v_col4:
        max_frames_limit = st.number_input(
            "Max Frames (0 = Full Video)", min_value=0, max_value=5000, value=0, step=30
        )

    input_video_file: Path | None = None
    source_display_name = "sortie.mp4"

    if source_mode == "📤 Upload Custom Video":
        uploaded_vid = st.file_uploader(
            "Upload UAV Thermal / Aerial Video (.mp4, .avi, .mov, .mkv, .webm)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            key="video_uploader",
        )
        if uploaded_vid is not None:
            source_display_name = uploaded_vid.name
            tmp_dir = Path(tempfile.gettempdir()) / "thermal_uav_gcs"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_in = tmp_dir / f"upload_{uploaded_vid.name}"
            with open(tmp_in, "wb") as f:
                f.write(uploaded_vid.getbuffer())
            input_video_file = tmp_in
    else:
        input_video_file = demo_video_path
        source_display_name = "1_60_30_0_demo_thermal_sortie.mp4"
        st.info("Loaded built-in LWIR thermal UAV demo sortie: `assets/demo_thermal_sortie.mp4` (60m AGL, -30° Gimbal Pitch, Night)")

    if input_video_file is not None and input_video_file.exists():
        # Probe input video metadata
        probe_cap = cv2.VideoCapture(str(input_video_file))
        v_w = int(probe_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        v_h = int(probe_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        v_fps = float(probe_cap.get(cv2.CAP_PROP_FPS) or 15.0)
        v_cnt = int(probe_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        probe_cap.release()

        st.caption(
            f"**Input Stream:** `{source_display_name}` — Resolution: `{v_w}×{v_h}` | "
            f"FPS: `{v_fps:.1f}` | Total Frames: `{v_cnt}` | "
            f"Telemetry: `{manual_alt}m AGL, -{manual_pitch}° Pitch`"
        )

        start_btn = st.button("🚀 Start Tactical HUD Video Processing & Tracking", type="primary", use_container_width=True)

        if start_btn:
            out_dir = ROOT / "runs" / "gcs_videos"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = out_dir / f"tracked_{Path(source_display_name).stem}_{palette.lower()}.mp4"

            prog_bar = st.progress(0.0, text="Initializing EO/IR tracking pipeline...")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            m_frame = kpi1.empty()
            m_fps = kpi2.empty()
            m_active = kpi3.empty()
            m_unique = kpi4.empty()
            live_viewport = st.empty()

            def on_frame(done: int, total: int, hud_bgr: np.ndarray, dt_ms: float, active_n: int, uniq_n: int) -> None:
                frac = min(1.0, done / float(max(1, total)))
                prog_bar.progress(frac, text=f"Tracking frame {done}/{total} ({frac * 100:.0f}%)...")
                # Update live Streamlit HUD preview every 2 frames for smooth UI responsiveness
                if done == 1 or done % 2 == 0 or done == total:
                    m_frame.metric("Processed Frames", f"{done} / {total}")
                    m_fps.metric("Live Inference Speed", f"{1000.0 / max(0.1, dt_ms):.1f} FPS ({dt_ms:.1f} ms)")
                    m_active.metric("Active Locked Targets", active_n)
                    m_unique.metric("Unique Tracked IDs", uniq_n)
                    live_viewport.image(
                        cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB),
                        caption=f"LIVE EO/IR TACTICAL STREAM — Frame #{done}",
                        use_container_width=True,
                    )

            vid_tel = None if override_tel else parse_hit_uav_telemetry(source_display_name)
            debrief = process_tactical_video(
                video_source_path=input_video_file,
                output_video_path=out_mp4,
                weight_path=selected_pt,
                imgsz=default_imgsz,
                conf_thresh=conf_thresh,
                tracker_name=tracker_choice[1],
                use_sahi=use_sahi,
                palette=palette,
                use_clahe=use_clahe,
                altitude_m=float(manual_alt),
                gimbal_pitch_deg=float(manual_pitch),
                telemetry=vid_tel,
                frame_stride=int(frame_stride),
                max_frames=int(max_frames_limit) if max_frames_limit > 0 else None,
                progress_callback=on_frame,
            )

            prog_bar.progress(1.0, text="✅ Tactical EO/IR Video Processing Complete!")
            live_viewport.empty()
            st.session_state["last_video_debrief"] = debrief

        # Persist rendered H.264 video player & download button across Streamlit interactions
        if "last_video_debrief" in st.session_state:
            debrief = st.session_state["last_video_debrief"]
            if debrief.output_video_path.exists():
                st.success(
                    f"Sortie Processed: **{debrief.processed_frames} frames** @ **{debrief.mean_inference_fps} FPS** "
                    f"({debrief.mean_latency_ms} ms/frame) | **{debrief.unique_tracks_total} unique tracked targets**"
                )

                res_l, res_r = st.columns([1.55, 1.0])
                with res_l:
                    with open(debrief.output_video_path, "rb") as vf:
                        video_bytes = vf.read()
                    st.video(video_bytes, format="video/mp4")
                    st.download_button(
                        label="⬇️ Download Processed Tactical HUD Video (.mp4)",
                        data=video_bytes,
                        file_name=debrief.output_video_path.name,
                        mime="video/mp4",
                        use_container_width=True,
                    )
                with res_r:
                    st.markdown("#### 📊 Post-Sortie Mission Debrief")
                    d1, d2 = st.columns(2)
                    d1.metric("Unique Tracked Targets", debrief.unique_tracks_total)
                    d2.metric("Peak Simultaneous Lock", debrief.peak_simultaneous_targets)
                    st.write("**Unique Tracks by Operational Class:**", debrief.unique_tracks_by_class)

                    if debrief.frame_target_timeline:
                        st.markdown("**Target Density Timeline (Targets / Frame):**")
                        st.line_chart(debrief.frame_target_timeline, height=160)

                    if debrief.track_table:
                        st.markdown("**Persistent Multi-Target Track Log:**")
                        st.dataframe(debrief.track_table, use_container_width=True, hide_index=True, height=250)
