<div align="center">

# 🎯 Thermal-UAV ISR: High-Altitude EO/IR Small-Target Detection, Operational Envelope Analytics & Jetson TensorRT Suite

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Architecture](https://img.shields.io/badge/YOLO11--P2-Stride--4%20Small%20Target%20Head-10B981)](#2-custom-stride-4-p24-small-target-architecture)
[![Edge Ready](https://img.shields.io/badge/NVIDIA%20Jetson-Nano%20%7C%20Orin%20TensorRT%20FP16%2FINT8-76B900?logo=nvidia&logoColor=white)](#5-edge-deployment-sensor-native-512640-onnx--jetson-nanoorin-tensorrt)
[![CI](https://github.com/ismailnakas/thermal-uav-isr/actions/workflows/ci.yml/badge.svg)](https://github.com/ismailnakas/thermal-uav-isr/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Pytest-10%2F10%20Passing-22C55E)](#8-project-architecture--reproducibility)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Defense-grade Electro-Optical / Infrared (EO/IR) airborne ground-target perception pipeline built on the [HIT-UAV](https://www.kaggle.com/datasets/pandrii000/hituav-a-highaltitude-infrared-thermal-dataset) Long-Wave Infrared (LWIR) benchmark — engineered from radiometric data hygiene and Stride-4 (`P2/4`) micro-target heads down to zero-PyTorch NVIDIA Jetson Nano / Orin TensorRT deployment.**

<br/>

![Animated Tactical EO/IR Gimbal Tracking HUD](assets/tactical_hud_tracking.gif)

*Real-time `YOLO11s-P2` + `ByteTrack` multi-target tracking across consecutive night LWIR frames with MIL-STD L-bracket lock reticles, FLIR White-Hot / Ironbow polarity switching, and live photogrammetric Slant-Range (m) & GSD (cm/px) telemetry.*

</div>

---

## 🇹🇷 Savunma Sanayii Mühendislik Özeti (Executive Summary — TR)

Bu proje, **İHA platformlarına entegre edilmiş elektro-optik/kızılötesi (EO/IR) sistemlerin icra ettiği Havadan-Karaya ISR görevlerinde** alınan `640×512` termal görüntüler üzerinde **yüksek irtifa (`60m – 130m`) küçük hedef tespiti, çoklu hedef takibi (`ByteTrack`), uçuş telemetrisi bazlı operasyonel zarf analizi ve gömülü uç birim (`NVIDIA Jetson Nano / Orin`) TensorRT/ONNX hızlandırması** sunar.

Standart YOLO eğitimlerinden ayrışan **6 temel mühendislik katkısı**:
1. **`DontCare` Sınıf Tuzağının Giderilmesi ve Halkasal (Annular) Termal Maskeleme:** Veri setindeki belirsiz termal izleri temsil eden `DontCare` etiketlerini 5. sınıf olarak eğitmek `mAP` değerini yapay biçimde düşürür; yalnızca etiket satırını silmek ise gerçek hedeflere benzeyen pikselleri *yanlış negatif (background)* olarak modele öğretir. Eğitim setinde bu bölgeler, çevredeki 8 piksellik halkasal arka planın medyan/standart sapma istatistikleriyle yumuşak biçimde maskelenmiş, `OtherVehicle` nadir sınıfı (83× dengesizlik) tüylü eliptik **Termal Copy-Paste** ile güçlendirilmiş, doğrulama/test piksellerine ise `%100` dokunulmamıştır.
2. **Mikro Termal Hedefler İçin Özel `P2/4` (Stride-4) Tespit Katmanı:** Hedeflerin **%70.1'i `<32×32` piksel** olup `Person` medyan boyutu yalnızca **`14.9 px`**'tir. Geliştirilen özel **`YOLO11n-P2`** ve **`YOLO11s-P2`** mimarileri, `<16×16` piksellik mikro hedeflerde `AP@50` başarısını **`%39.08 → %45.99` (+%17.7 bağıl artış)** seviyesine, yaya (`Person`) tespitini **`%93.55 AP@50`**'ye, araç (`Car`) tespitini **`%97.34 AP@50`**'ye taşımıştır.
3. **LWIR Termal Fizik Uyumlu Eğitim & Güneşsel Termal Geçiş (Thermal Crossover) Analizi:** Tek kanallı radyometrik termal yoğunlukta fiziksel karşılığı olmayan renk tonu/doygunluk bozulmaları (`hsv_h=0, hsv_s=0`) kapatılmış; gece görevlerinde yüksek $\Delta T$ kontrastı sayesinde **`%96.25 mAP@50`** elde edilirken gündüz güneş yüklenmesi kaynaklı termal karmaşa kantitatif olarak modellenmiştir.
4. **Telemetri Kırılımlı Operasyonel Tespit Zarfı & SAHI:** Tek bir `mAP` skoru yerine `60m–130m` irtifa × `30°–90°` gimbal bakış açısı matrisinde **Operasyonel Tespit Zarfı (Detection Envelope)** çıkarılmış; `110m–130m` yüksek irtifada **SAHI** dilimli çıkarım ile mikro hedef (`<16px`) yakalama oranı (Recall) **`%93.19`**'a yükseltilmiştir.
5. **Sensör-Doğal `512×640` Dikdörtgen ONNX & Jetson Nano / Orin TensorRT Kiti:** `640×512` sensör çıktısını kare `640×640` dolguya (letterbox) zorlamak yerine doğrudan `stride=32` tam katı olan **`[1, 3, 512, 640]`** statik graf olarak dışa aktarmak **%20.3 gereksiz MAC/FLOP yükünü sıfırlamış**, ONNXRuntime GPU üzerinde **`304.0 FPS (3.29 ms)`** hıza ve `0.9999999` PyTorch↔ONNX sayısal eşliğine ulaşmıştır. Klasik **Jetson Nano (JetPack 4.6, TensorRT 8.2, Opset-12)** ve **Jetson Orin (Opset-17, FP16/INT8 Entropi Kalibratörü)** için `<250 MB RAM` tüketen **sıfır-PyTorch bağımsız çalışma zamanı** dahildir.
6. **Fotogrametrik Eğik Menzil (Slant Range) & GSD Hesaplamalı MIL-STD Taktik HUD ve Streamlit Yer Kontrol İstasyonu (GCS).**

---

## 📸 Multi-Mode EO/IR FLIR Tactical HUD Showcase

![4-Palette Tactical EO/IR Gimbal HUD](assets/tactical_hud_showcase.png)

*Four operational EO/IR display polarities rendered by [`src/thermal_uav/tactical_hud.py`](src/thermal_uav/tactical_hud.py) on unseen test frames: **Top-Left:** `WHITE-HOT` + CLAHE at 70m Nadir (`-90°`, GSD `6.3 cm/px`); **Top-Right:** `IRONBOW` radiometric false-color; **Bottom-Left:** `BLACK-HOT` at 100m Oblique (`-40°`, Slant Range `156m–215m`); **Bottom-Right:** `NVG-GREEN` locking onto 22 targets simultaneously.*

---

## 🔬 1. Dataset Telemetry Audit & Radiometric Data Engineering

The **HIT-UAV** dataset comprises **2,866 LWIR thermal frames** (`640×512`, 8-bit grayscale) captured by a **DJI Zenmuse XT2** (FLIR Tau 2 uncooled VOx microbolometer, `17 µm` detector pitch) mounted on a DJI Matrice M210 V2 UAV (`train: 2,008`, `val: 287`, `test: 571`). Every filename (`{period}_{altitude}_{pitch}_{flag}_{id}.jpg`) encodes live flight telemetry across **60m–130m AGL** and **30°–90° gimbal depression angles**.

![HIT-UAV Telemetry & Target Signature EDA](assets/eda_telemetry_overview.png)

### Key Data Pipeline Innovations ([`src/thermal_uav/data_pipeline.py`](src/thermal_uav/data_pipeline.py))
* **Annular Thermal Inpainting of `DontCare` Regions (Train Only):** Simply stripping class `4: DontCare` annotations leaves person/vehicle-like thermal blobs unlabelled in the image, teaching the detector false-negative suppression. Our pipeline samples an 8-pixel surrounding annular ring around each `DontCare` box (while strictly protecting any overlapping valid ground-truth pixels) and synthesizes local background thermal noise ($\mu_{\text{ring}}, \sigma_{\text{ring}}$) with Gaussian feathering.
* **Strict Val/Test Pixel Integrity + Ignore-Region IoP Evaluation:** Validation (`287`) and Test (`571`) images are **100% unmodified** byte-for-byte copies; `DontCare` coordinates are exported to `ignore_regions.json` so predictions falling inside ambiguous regions ($\text{IoP} \ge 0.50$) are neither rewarded nor falsely penalized.
* **Feathered Elliptical Thermal Copy-Paste for Long-Tail `OtherVehicle`:** Resolves the **83.6× class imbalance** (`8,533 Person` vs. `102 OtherVehicle` in raw train) by harvesting clean `OtherVehicle` thermal patches and blending them onto non-overlapping (`IoU = 0`) ground zones with sensor AGC gain/offset perturbation (`102 → 645` instances), lifting unseen Test `OtherVehicle AP@50` to **`65.4%–70.0%`**.

---

## 🧠 2. Custom Stride-4 (`P2/4`) Small-Target Architecture

In standard `P3/8–P5/32` detectors, an `8×` spatial downsample reduces a `12×14 px` high-altitude pedestrian thermal signature to barely `1.5×1.7` feature cells. We designed custom 4-head FPN+PAN architectures ([`configs/models/yolo11n-p2.yaml`](configs/models/yolo11n-p2.yaml) and [`configs/models/yolo11s-p2.yaml`](configs/models/yolo11s-p2.yaml)) that preserve 100% pretrained backbone + top-down FPN weight transfer while fusing `P2/4` (`160×128` at native `640×512`) high-frequency thermal edge features:

```mermaid
flowchart LR
    IN["LWIR Input<br/>512×640 / 640×768"] --> P1["Stem Conv<br/>P1/2"]
    P1 --> P2B["C3k2 High-Res Edges<br/>Backbone P2/4"]
    P2B --> P3B["C3k2<br/>Backbone P3/8"]
    P3B --> P4B["C3k2<br/>Backbone P4/16"]
    P4B --> P5B["C3k2 + SPPF + C2PSA<br/>Backbone P5/32"]

    P5B --> FPN4["Top-Down FPN P4"]
    P4B --> FPN4
    FPN4 --> FPN3["Top-Down FPN P3"]
    P3B --> FPN3
    FPN3 --> FPN2["Upsample + Concat<br/>High-Res P2/4 Head"]
    P2B --> FPN2

    FPN2 --> DET["4-Scale Anchor-Free Detect<br/>P2/4 (Tiny <16px) | P3/8 | P4/16 | P5/32"]
    FPN2 --> PAN3["Bottom-Up PAN P3/8"] --> DET
    PAN3 --> PAN4["Bottom-Up PAN P4/16"] --> DET
    PAN4 --> PAN5["Bottom-Up PAN P5/32"] --> DET
```

![Training Convergence Ablation](assets/training_convergence_ablation.png)

---

## 📊 3. Experimental Ablation & Telemetry-Stratified Operational Envelope

All evaluations below are measured on the **untouched 571-image `test` split (`4,780` ground-truth targets)** via [`scripts/evaluate_envelope.py`](scripts/evaluate_envelope.py).

### 3.1 Controlled Model Ablation on Unseen Test Split

| Model Tier | Scale & Heads | Native Export Shape | Params | GFLOPs (5:4) | `Person` AP@50 | `Car` AP@50 | `Bicycle` AP@50 | `OtherVehicle` AP@50 | Macro mAP@50 | Tiny `<16px` AP@50 | Total Target Recall@0.25 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yolo11n_baseline`** *(Jetson Nano Fast)* | Nano `P3–P5` | `512×640` | 2.60M | **5.1** | 91.59% | 96.82% | 91.34% | **70.01%** | **87.44%** | 39.08% | 92.20% |
| **`yolo11n_p2_edge`** *(Jetson Nano/Orin P2)* | Nano `P2–P5` | `512×640` | 2.67M | 8.2 | 92.35% | 96.99% | 89.51% | 65.75% | 86.15% | 38.31% *(90.4% Rec)* | 92.80% |
| **`yolo11s_p2_highres`** *(Flagship ISR)* | Small `P2–P5` | `640×768` | 9.58M | 34.5 | **93.55%** | **97.34%** | **91.56%** | 65.38% | 86.96% | **45.99%** *(+17.7%)* | **93.72%** |
| **`yolo11s_p2_highres` + SAHI** *(110–130m)* | Sliced `384²` | `384×384` tiles | 9.58M | — | — | — | — | — | *79.18% (Hi-Alt)* | — | **95.03%** *(Tiny: **93.19%**)* |

> **Engineering Analysis of the Macro vs. Micro Trade-off:** Notice why reporting only unweighted 4-class macro `mAP@50` hides critical operational behavior: `OtherVehicle` contains only **34 large instances** (`0.7%` of test targets, median `62.9 px`), so a 1–2 box variance shifts `OtherVehicle` AP by ~4.5%, slightly nudging unweighted 4-class macro mean. Meanwhile, across the **2,611 `Person` targets** (`54.6%` of all targets, median `14.9 px`) and **1,339 `Car` targets**, **`YOLO11s-P2` dominates (`93.55%` Person AP@50, `97.34%` Car AP@50, `+6.91 pp` jump on `<16×16 px` micro-targets, and `93.72%` total operational recall across all 4,780 targets)**.

![Operational Envelope Analytics](assets/operational_envelope_analytics.png)

### 3.2 Physical LWIR Insight: Daytime Solar Loading vs. Nighttime Thermal Contrast
Stratifying the test split by embedded time-of-day telemetry reveals a textbook LWIR radiometric phenomenon (`YOLO11s-P2`):
* **Nighttime LWIR (`388` test frames): `96.25% mAP@50` (`94.68%` Recall)** — Ambient asphalt and soil cool rapidly after sunset, yielding high positive radiant contrast ($\Delta T > 10^\circ\text{C}$) against warm pedestrians and active vehicle powertrains.
* **Daytime LWIR (`183` test frames): `76.64% mAP@50` (`90.69%` Recall)** — Solar irradiance heats roofs, pavement, and metallic clutter to $35^\circ\text{C}\text{–}50^\circ\text{C}$, inducing **thermal crossover** ($\Delta T \to 0$) where background clutter mimics human/vehicle signatures.

---

## 📐 4. Photogrammetric Slant-Range & GSD Sensor Geometry

Rather than displaying purely pixel-space boxes, [`src/thermal_uav/telemetry.py`](src/thermal_uav/telemetry.py) models the **DJI Zenmuse XT2** pinhole optics ($W=640, H=512$, detector pitch $p = 17\,\mu\text{m}$, focal length $f = 19\,\text{mm}$) to estimate real-time **Slant Range ($R_{\text{slant}}$)**, **Horizontal Standoff ($D_{\text{ground}}$)**, and **Instantaneous Ground Sample Distance ($\text{GSD}$)** for every tracked target at normalized image coordinate $(u, v) \in [0, 1]^2$:

$$\alpha(v) = \theta_{\text{pitch}} + \arctan\!\Big((2v - 1)\tan\frac{\text{VFOV}}{2}\Big), \qquad R_{\text{slant}}(u, v) = \frac{H_{\text{AGL}}}{\sin\alpha(v)\,\cos\beta(u)}$$

$$\text{GSD}(u, v) = \frac{R_{\text{slant}}(u, v) \cdot p}{f} \times 100 \quad [\text{cm/pixel}]$$

---

## ⚡ 5. Edge Deployment: Sensor-Native `512×640` ONNX & Jetson Nano/Orin TensorRT

### Why Sensor-Native `512×640` Rectangular Graphs Beat Square `640×640` by +25% FPS
Thermal LWIR sensors output native **`640×512` (5:4)** frames. Both `512` ($16 \times 32$) and `640` ($20 \times 32$) are exact multiples of YOLO's maximum stride (`32`). Standard `640×640` letterbox export pads `128` blank rows (`64` top + `64` bottom), wasting **20.0% of TensorRT MACs** on zero-information padding (`8,400` vs. `6,720` anchor cells).

![Edge Deployment Benchmark](assets/edge_deployment_benchmark.png)

### Verified Benchmark & Numerical Parity (`NVIDIA GeForce RTX 4070 Laptop GPU`)

| Exported Model | Tensor Shape | ONNX Size | Jetson Target Opset | PyTorch↔ONNX Cosine Parity | ONNXRuntime CUDA Latency (p50 / Mean) | Throughput (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yolo11n_baseline`** | `1×3×512×640` | **10.14 MB** | Opset 12 & 17 | `0.9999999` (`max Δ = 7.9e-4`) | **3.16 ms** / 3.29 ms | **304.0 FPS** |
| **`yolo11n_p2_edge`** | `1×3×512×640` | **10.78 MB** | Opset 12 & 17 | `1.0000000` (`max Δ = 2.1e-4`) | **4.26 ms** / 4.39 ms | **227.8 FPS** |
| **`yolo11s_p2_highres`** | `1×3×640×768` | **37.37 MB** | Opset 12 & 17 | `1.0000000` (`max Δ = 2.1e-4`) | **7.04 ms** / 7.09 ms | **140.9 FPS** |

### Deploying on NVIDIA Jetson Nano (4GB), Jetson Orin & Mini-PCs (TR / EN Guide)

> 📘 **Detaylı Türkçe Adım Adım Jetson Kurulum Rehberi:** **[`deploy/jetson/README.md`](deploy/jetson/README.md)**  
> Repoyu klonladığınızda [`weights/onnx/`](weights/onnx/) klasöründeki **6 adet hazır ONNX modeli** doğrudan indirilir — **yeniden eğitim veya dışa aktarım yapmanıza gerek yoktur.**

#### 🧭 Cihazınıza Göre Hazır ONNX Model Seçim Tablosu (Which ONNX File Should I Use?)

| Hedef Cihaz (Target Device) | Hazır ONNX Dosyası (`weights/onnx/`) | Giriş Tensörü | Opset | Neden Bu Model? |
| :--- | :--- | :---: | :---: | :--- |
| **Jetson Nano (4GB)** *(JetPack 4.6 / TRT 8.2)* | `yolo11n_baseline_jetson_nano_512x640_opset12.onnx` | `1×3×512×640` | **Opset 12** | JetPack 4.6 TRT 8.2 uyumlu, maksimum FPS (`5.1 GFLOPs`) |
| **Jetson Nano (4GB)** *(Yüksek İrtifa P2)* | `yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx` | `1×3×512×640` | **Opset 12** | **Stride-4 (`P2/4`)** küçük hedef katmanı + TRT 8.2 uyumu (`8.2 GFLOPs`) |
| **Jetson Orin Nano / NX** *(JetPack 5/6)* | `yolo11n_p2_edge_orin_gpu_512x640_opset17.onnx` | `1×3×512×640` | **Opset 17** | Yüksek FPS uç birim + FP16 / INT8 kalibrasyon desteği |
| **Jetson Orin NX / AGX / Masaüstü GPU** | `yolo11s_p2_highres_orin_gpu_640x768_opset17.onnx` | `1×3×640×768` | **Opset 17** | **Maksimum doğruluk** (`%93.55 Person`, `%97.34 Car AP@50`) |
| **Raspberry Pi 5 / Mini-PC (CPU)** | `yolo11n_baseline_jetson_nano_512x640_opset12.onnx` | `1×3×512×640` | **Opset 12** | PyTorch kurmadan `onnxruntime` ile CPU üzerinde hafif çalışma |

> **Hardware Architecture Note:** Serialized TensorRT `.engine` plans are bound to the target GPU's Streaming Multiprocessor architecture (`SM 5.3` Maxwell on Jetson Nano vs. `SM 8.7` Ampere on Jetson Orin). Always compile the `.engine` directly on the target Jetson from our pre-slimmed static ONNX files in [`weights/onnx/`](weights/onnx/):

1. **Option A — Run Immediately via ONNXRuntime (Zero Compilation, Zero PyTorch, `<250 MB RAM`):**
   ```bash
   pip install numpy opencv-python onnxruntime-gpu  # (or 'onnxruntime' on Raspberry Pi / CPU)

   # Works on single images, .mp4/.avi videos, OR live USB thermal cameras (--source 0):
   python deploy/jetson/jetson_trt_runtime.py \
       --model weights/onnx/yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx \
       --source assets/demo_thermal_sortie.mp4 \
       --out runs/jetson_onnx_out.mp4
   ```

2. **Option B — Compile Maximum-Speed FP16 TensorRT `.engine` on Jetson Nano / Orin (`trtexec`):**
   ```bash
   # Automatically locks MAXN power mode (nvpmodel -m 0), engages jetson_clocks, and runs trtexec
   chmod +x deploy/jetson/build_trt_engine.sh
   ./deploy/jetson/build_trt_engine.sh \
       weights/onnx/yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx \
       weights/yolo11n_p2_edge_fp16.engine \
       fp16
   ```

3. **Option C — INT8 Entropy Calibration on Jetson Orin (`IInt8EntropyCalibrator2`):**
   ```bash
   python deploy/jetson/trt_calibrator.py \
       --onnx weights/onnx/yolo11n_p2_edge_orin_gpu_512x640_opset17.onnx \
       --calib-dir datasets/hit_uav_4cls/images/val \
       --engine weights/yolo11n_p2_edge_int8.engine
   ```

4. **Run Compiled TensorRT `.engine` on Live USB/CSI Thermal Camera or Video (`<250 MB RAM`):**
   ```bash
   python deploy/jetson/jetson_trt_runtime.py \
       --model weights/yolo11n_p2_edge_fp16.engine \
       --source 0 \
       --show
   ```

---

## 🖥️ 6. Interactive Tactical Ground Control Station (GCS)

Launch the interactive **Streamlit Tactical Ground Control Station** ([`app/gcs_dashboard.py`](app/gcs_dashboard.py)) featuring three operational modes:
1. **📡 HIT-UAV Test Sortie Browser:** Frame-by-frame inspection with automatic flight telemetry decoding.
2. **🖼️ Custom LWIR Image Upload:** Instant tactical HUD & photogrammetric slant-range analysis on `.jpg / .png / .bmp / .tif` thermal frames.
3. **🎬 Tactical Video Stream & Multi-Target Tracking (`ByteTrack` / `BoT-SORT`):** Upload custom `.mp4 / .avi / .mov / .mkv / .webm` drone videos (or run the built-in `assets/demo_thermal_sortie.mp4`), stream live L-bracket HUD tracking with trajectory trails, view Post-Sortie Mission Debrief analytics, and download browser-native **H.264 `.mp4`** HUD recordings:

```bash
streamlit run app/gcs_dashboard.py
```

---

## 🚀 7. End-to-End Quickstart & Reproduction

```bash
# 1. Install dependencies (editable package mode)
pip install -r requirements.txt
pip install -e .

# 2. Audit raw HIT-UAV data, apply annular thermal DontCare masking & rare-class Copy-Paste, and plot EDA
python scripts/prepare_dataset.py --raw-dir iha-dataset/hit-uav --out-dir datasets/hit_uav_4cls

# 3. Train full ablation suite (or choose: yolo11n_baseline | yolo11n_p2_edge | yolo11s_p2_highres)
python scripts/train.py --preset all

# 4. Run 571-image test evaluation, telemetry envelope heatmaps & high-altitude SAHI benchmark
python scripts/evaluate_envelope.py

# 5. Export sensor-native 512x640 Opset-12 (Jetson Nano) & Opset-17 (Orin/GPU) ONNX + latency benchmark
python scripts/export_edge.py

# 6. Render 4-palette Tactical EO/IR HUD grid & ByteTrack animated GIF
python scripts/render_tactical_demo.py

# 7. Run automated unit & ONNX runtime integration test suite
pytest -v
```

---

## 📂 8. Project Architecture & Reproducibility

```text
iha-tespit/
├── app/
│   └── gcs_dashboard.py              # Interactive Streamlit Tactical Ground Control Station (GCS)
├── assets/                           # High-DPI telemetry charts, operational envelopes, HUD renders & JSON reports
├── configs/
│   ├── models/
│   │   ├── yolo11n-p2.yaml           # Custom Stride-4 (P2/4-P5/32) Nano architecture (2.67M params)
│   │   └── yolo11s-p2.yaml           # Custom Stride-4 (P2/4-P5/32) Small architecture (9.58M params)
│   └── train_thermal.yaml            # Radiometric LWIR domain hyperparameters (hsv_h=0, hsv_s=0)
├── deploy/
│   └── jetson/
│       ├── build_trt_engine.sh       # Automated JetPack 4.6 / 5.x / 6.x trtexec FP16/INT8 builder + jetson_clocks
│       ├── trt_calibrator.py         # TensorRT IInt8EntropyCalibrator2 for thermal dynamic-range preservation
│       └── jetson_trt_runtime.py     # Zero-PyTorch (<250 MB RAM) standalone TensorRT / ONNXRuntime + NumPy NMS runner
├── scripts/                          # Reproducible CLI pipelines (prepare, train, evaluate, export, HUD demo)
├── src/
│   └── thermal_uav/
│       ├── data_pipeline.py          # Annular thermal DontCare inpainting, 4-class conversion & Copy-Paste
│       ├── eda_plots.py              # Telemetry & target scale distribution analytics
│       ├── evaluator.py              # Telemetry-stratified Detection Envelope & GPU-batched SAHI evaluator
│       ├── export_benchmark.py       # 5:4 rectangular ONNX Opset 12/17 exporter, parity verifier & GPU benchmark
│       ├── tactical_hud.py           # MIL-STD EO/IR FLIR HUD renderer, L-bracket reticles & ByteTrack trails
│       └── telemetry.py              # Filename telemetry parser & Zenmuse XT2 photogrammetric slant-range/GSD math
├── tests/                            # Pytest suite (photogrammetry invariants, annular masking, HUD & Jetson NMS)
├── weights/                          # Trained PyTorch (.pt) & pre-exported Jetson Nano/Orin (.onnx) checkpoints
├── .github/workflows/ci.yml          # Automated GitHub Actions CI pipeline
├── pyproject.toml                    # PEP 621 package configuration
└── requirements.txt
```

---

## 📚 References & Citation

* **Dataset:** Suo, J., Wang, T., Zhang, X., Chen, H., Zhou, W., & Shi, W. (2023). *HIT-UAV: A high-altitude infrared thermal dataset for Unmanned Aerial Vehicle-based object detection*. **Scientific Data (Nature Portfolio)**, 10, 227. [https://doi.org/10.1038/s41597-023-02066-6](https://doi.org/10.1038/s41597-023-02066-6)
* **Sliced Inference:** Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection*. **IEEE ICIP**.
