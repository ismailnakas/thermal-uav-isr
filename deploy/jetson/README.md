# ⚡ NVIDIA Jetson Nano / Jetson Orin / Mini-PC — ONNX & TensorRT Dağıtım Rehberi

Bu klasör, eğitilmiş LWIR termal İHA hedef tespit modellerini **NVIDIA Jetson Nano (4GB)**, **Jetson Orin Nano / Orin NX**, **Xavier NX** veya **Raspberry Pi 5 / Mini-PC** gibi gömülü görev bilgisayarlarında **PyTorch veya Ultralytics kurmadan (`<250 MB RAM`)** maksimum FPS ile çalıştırmak isteyen geliştiriciler için hazırlanmıştır.

---

## 1. Cihazınıza Göre Hangi Hazır ONNX Modelini Seçmelisiniz?

Repodaki [`weights/onnx/`](../../weights/onnx/) klasörü içinde tüm modeller önceden `onnxslim` ile sadeleştirilmiş ve **sensörün doğal `512×640` (5:4) dikdörtgen boyutunda** dışa aktarılmıştır. Kare `640×640` dolgu (letterbox) kullanılmadığı için **%20 gereksiz GPU hesaplaması sıfırlanır ve ~%25 ekstra FPS kazanılır.**

| Hedef Donanım | Önerilen Hazır ONNX Dosyası | Giriş Boyutu | Opset | Boyut | Mimari & Kullanım Senaryosu |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Jetson Nano (4GB)** *(JetPack 4.6 / TRT 8.2)* | `yolo11n_baseline_jetson_nano_512x640_opset12.onnx` | `1×3×512×640` | **12** | 10.1 MB | Maksimum FPS (~35-45 FPS TensorRT FP16) |
| **Jetson Nano (4GB)** *(Küçük Hedef Odaklı)* | `yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx` | `1×3×512×640` | **12** | 10.8 MB | **Stride-4 (P2) katmanlı** yüksek irtifa küçük hedef tespiti |
| **Jetson Orin Nano / NX** *(JetPack 5.x / 6.x)* | `yolo11n_p2_edge_orin_gpu_512x640_opset17.onnx` | `1×3×512×640` | **17** | 10.8 MB | Çok yüksek hız + FP16 / INT8 TensorRT |
| **Jetson Orin NX / AGX** *(Yüksek Çözünürlük)* | `yolo11s_p2_highres_orin_gpu_640x768_opset17.onnx` | `1×3×640×768` | **17** | 37.4 MB | **Amiral gemisi doğruluk** (`%93.55 Person`, `%97.34 Car AP50`) |
| **Raspberry Pi 5 / Mini-PC** *(CPU ONNXRuntime)* | `yolo11n_baseline_jetson_nano_512x640_opset12.onnx` | `1×3×512×640` | **12** | 10.1 MB | GPU gerektirmeden doğrudan CPU ONNXRuntime |

> **Neden Opset-12 ve Opset-17 Ayrı Sunuluyor?**
> Klasik **Jetson Nano (4GB)** resmi olarak JetPack 4.6.x (CUDA 10.2, TensorRT 8.2.1) ile çalışır. TensorRT 8.2 ayrıştırıcısı modern `opset=17+` düğümlerini desteklemez. Bu nedenle `*_opset12.onnx` dosyaları doğrudan klasik Jetson Nano'da hatasız derlenecek şekilde üretilmiştir.

---

## 2. Seçenek A: TensorRT `.engine` (FP16) Derleyerek Maksimum Performans (Jetson Önerilen)

> **Önemli Donanım Kuralı:** TensorRT `.engine` dosyaları üretildikleri GPU'nun SM mimarisine kilitlidir (Jetson Nano = `SM 5.3 Maxwell`, Jetson Orin = `SM 8.7 Ampere`). Bu yüzden `.engine` dosyasını kendi Jetson cihazınızda aşağıdaki tek komutla (~2-4 dakika sürer) derleyin:

```bash
# 1. Repoyu Jetson cihazınıza klonlayın (ONNX modelleri hazır gelir)
git clone https://github.com/ismailnakas/thermal-uav-isr.git
cd thermal-uav-isr

# 2. Maksimum güç modunu (MAXN + jetson_clocks) açıp FP16 TensorRT motorunu derleyin:
chmod +x deploy/jetson/build_trt_engine.sh

# Klasik Jetson Nano (4GB) için:
./deploy/jetson/build_trt_engine.sh \
    weights/onnx/yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx \
    weights/yolo11n_p2_edge_fp16.engine \
    fp16

# VEYA Jetson Orin Nano / Orin NX için:
./deploy/jetson/build_trt_engine.sh \
    weights/onnx/yolo11n_p2_edge_orin_gpu_512x640_opset17.onnx \
    weights/yolo11n_p2_edge_fp16.engine \
    fp16
```

### Opsiyonel: Jetson Orin Üzerinde INT8 Entropi Kalibrasyonu (`IInt8EntropyCalibrator2`)
Termal görüntülerde `<16px` insan izlerinin kuantizasyon sırasında kaybolmaması için gerçek LWIR kareleriyle INT8 kalibrasyonu yapabilirsiniz:
```bash
python3 deploy/jetson/trt_calibrator.py \
    --onnx weights/onnx/yolo11n_p2_edge_orin_gpu_512x640_opset17.onnx \
    --calib-dir path/to/sample_thermal_images \
    --engine weights/yolo11n_p2_edge_int8.engine
```

---

## 3. Seçenek B: Sıfır-PyTorch Bağımsız Çıkarım Motoru (`<250 MB RAM`)

4 GB paylaşımlı RAM'e sahip Jetson Nano'da `torch` + `ultralytics` yüklemek daha model çalışmadan ~1.8 GB bellek tüketir. [`jetson_trt_runtime.py`](jetson_trt_runtime.py) **yalnızca `numpy`, `opencv-python` ve TensorRT (`.engine`) veya `onnxruntime` (`.onnx`)** kullanır:

```bash
# ONNX ile doğrudan çalıştırmak için (TensorRT derlemeden bile anında çalışır):
pip install numpy opencv-python onnxruntime-gpu  # (CPU cihazlarda: pip install onnxruntime)

# 1) Tekil Termal Görsel Üzerinde Çıkarım:
python3 deploy/jetson/jetson_trt_runtime.py \
    --model weights/onnx/yolo11n_p2_edge_jetson_nano_512x640_opset12.onnx \
    --source image.jpg \
    --out result.jpg

# 2) Termal Video (.mp4 / .avi) Üzerinde Çıkarım:
python3 deploy/jetson/jetson_trt_runtime.py \
    --model weights/yolo11n_p2_edge_fp16.engine \
    --source assets/demo_thermal_sortie.mp4 \
    --out tracked_jetson.mp4

# 3) Canlı USB / V4L2 Termal Kamera (ör. FLIR Boson / /dev/video0) Akışı:
python3 deploy/jetson/jetson_trt_runtime.py \
    --model weights/yolo11n_p2_edge_fp16.engine \
    --source 0 \
    --show

# Not: 640x768 boyutlu Flagship (yolo11s_p2_highres) modelini kullanırken boyut bayraklarını ekleyin:
python3 deploy/jetson/jetson_trt_runtime.py \
    --model weights/onnx/yolo11s_p2_highres_orin_gpu_640x768_opset17.onnx \
    --height 640 --width 768 \
    --source assets/demo_thermal_sortie.mp4 \
    --out highres_out.mp4
```
