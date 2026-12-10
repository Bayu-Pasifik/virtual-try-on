# Design Doc — Live Virtual Try-On (Windows Desktop App)

**Versi:** 0.2 (draft)
**Terkait:** [PRD.md](PRD.md), [TASKS.md](TASKS.md)

---

## 1. Keputusan Stack

**Pilihan: satu aplikasi Python — PySide6 (Qt) + OpenCV + MediaPipe + PyTorch.**

| Opsi | Kelebihan | Kekurangan | Keputusan |
|------|-----------|------------|-----------|
| **Python + PySide6** | Satu bahasa & satu proses; BiRefNet/CatVTON (PyTorch) langsung dipanggil; OpenCV untuk warp | MediaPipe Python di Windows hanya CPU; packaging besar | ✅ Dipilih |
| Electron/Tauri + web (MediaPipe WebGL GPU) | Pose di GPU via WebGL | Tetap butuh Python sidecar untuk PyTorch; 2 bahasa, 2 proses | Cadangan |
| C# WinUI / C++ | Native, ringan | Ekosistem ML lemah, paling lama dikerjakan | ✗ |

Jika pose di CPU tidak mencapai target FPS, opsi upgrade: ganti pose model ke ONNX (misal RTMPose) via `onnxruntime-gpu` di RTX 5070, tanpa mengubah arsitektur.

## 2. Arsitektur

```
┌───────────────────────── VirtualTryOn.exe (Python) ─────────────────────────┐
│                                                                             │
│  CaptureThread ──frame──► InferenceThread ──pose+mask──► Renderer (UI thread)│
│  (OpenCV, MSMF/DSHOW)     (MediaPipe CPU)                (OpenCV composite → │
│   1280×720 @30/60         pose tiap frame                 QImage / QOpenGL)  │
│                           segmenter tiap 2 frame                             │
│                                                                             │
│  GarmentService (QThreadPool worker)                                        │
│   input: drop / paste / file / URL                                          │
│   → download (httpx) → BiRefNet cutout (PyTorch CUDA) → anchor extraction   │
│   → Wardrobe (folder + JSON)                                                │
│                                                                             │
│  HDService (fase 2): CatVTON (PyTorch CUDA, lazy load)                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Threading
- **CaptureThread:** loop `cv2.VideoCapture.read()`, simpan frame terbaru di slot "latest" (drop frame lama, tidak antre).
- **InferenceThread:** ambil frame terbaru → MediaPipe PoseLandmarker (`RunningMode.VIDEO`, `detect_for_video`, timestamp monoton) → setiap 2 frame jalankan ImageSegmenter multiclass → publish `TrackingResult` (landmark + mask + timestamp).
- **UI thread (QTimer ~16 ms):** ambil frame terbaru + tracking terbaru → smoothing → mapping → warp → composite → tampilkan.
- **Worker pool:** persiapan garment & HD snapshot, supaya UI tidak freeze.
- MediaPipe & OpenCV melepas GIL saat komputasi berat, jadi thread Python cukup (tidak perlu multiprocessing di MVP).

## 3. Komponen

### 3.1 Input baju
| Sumber | Implementasi |
|--------|--------------|
| Drag & drop | `dragEnterEvent/dropEvent`; cek `mimeData.hasImage()` → pakai langsung; kalau `hasUrls()` → file lokal atau unduh URL |
| Paste | `QClipboard` — gambar atau teks URL |
| File | `QFileDialog` (png/jpg/webp) |
| URL | Kolom input → unduh via `httpx` dengan User-Agent browser umum |

Gambar lebih kecil dari 300 px → peringatan "resolusi rendah".

### 3.2 Cutout garment
- **BiRefNet** (PyTorch, CUDA, fp16) dimuat saat pertama dibutuhkan, tetap di VRAM.
- **PyTorch wajib build cu128** (RTX 5070 = Blackwell, sm_120).
- Fallback tanpa GPU: `rembg` CPU.
- Output: RGBA, di-crop ke bounding box alpha + padding 4%.

### 3.3 Ekstraksi anchor garment
Anchor: `LS, RS` (bahu kiri/kanan), `LH, RH` (pinggang kiri/kanan); fase 1.5 tambah `LSleeveEnd, RSleeveEnd`.

**A. Foto dipakai model ("worn"):**
1. PoseLandmarker mode IMAGE pada foto produk.
2. Landmark 11/12 (bahu), 23/24 (pinggul).
3. Segmentasi multiclass → ambil kelas `clothes` (4), AND dengan alpha BiRefNet → kulit/kepala model hilang.

**B. Flat-lay / ghost mannequin:**
1. Scan alpha mask per baris.
2. Bahu: baris di ~8–12% tinggi; tepi torso (abaikan lengan dengan mencari lebar dominan).
3. Pinggang: baris ~92% tinggi.

**Klasifikasi:** pose terdeteksi dengan confidence > 0.5 → worn, selain itu flat-lay.

**C. Editor manual:** dialog menampilkan garment + titik yang bisa di-drag (QGraphicsView).

### 3.4 Tracking (MediaPipe Tasks, Python)

| Task | Model | Mode |
|------|-------|------|
| Pose | `pose_landmarker_full.task` (fallback `lite`) | `VIDEO`, `num_poses=1` |
| Segmentasi | `selfie_multiclass_256x256.tflite` — kelas: 0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others | `VIDEO` |

Catatan: di Windows, MediaPipe Python berjalan di CPU (tidak ada GPU delegate).

### 3.5 Mapping anchor ke tubuh

Landmark: 11 L-shoulder, 12 R-shoulder, 13/14 elbow, 15/16 wrist, 23/24 hip.

```
S_L, S_R = landmark 11, 12 (piksel)
H_L, H_R = landmark 23, 24
torsoH   = |mid(S) - mid(H)|

shoulderPad = 0.12 * |S_L - S_R|
target.LS = S_L + dir(S_R→S_L) * shoulderPad + up * 0.05 * torsoH
target.RS = S_R + dir(S_L→S_R) * shoulderPad + up * 0.05 * torsoH
target.LH = H_L + dir(H_R→H_L) * hipPad
target.RH = H_R + dir(H_L→H_R) * hipPad
```

Parameter pad, offset, skala → slider di UI. Mirror mode: frame di-flip sebelum inference, jadi koordinat sudah konsisten dengan tampilan.

### 3.6 Warp & composite

**MVP (OpenCV, CPU):**
1. `H = cv2.getPerspectiveTransform(garmentAnchors, targetPoints)`.
2. `cv2.warpPerspective(garmentRGBA, H, frameSize)` — hanya di ROI bounding box target agar cepat.
3. Alpha blend garment ke frame (numpy, uint16 math di ROI).
4. Occlusion (3.7) ditempel di atasnya.

**M1.5 — lengan baju:**
- Garment dipecah: torso, sleeve kiri, sleeve kanan.
- Sleeve: transform affine (rotasi + skala) mengikuti vektor bahu→siku.
- Sambungan di-feather 8–12 px.

**Upgrade jika lambat:** pindahkan composite ke GPU via `QOpenGLWidget` + shader (homography di vertex shader, alpha blend + occlusion di fragment shader).

**Shading (opsional):** luminance frame di area torso (blur besar) di-multiply tipis (20–30%) ke garment.

### 3.7 Occlusion lengan
1. Mask kelas `body-skin` (2) dari segmenter.
2. Batasi ke radius ~0.15 × torsoH di sekitar siku/pergelangan (supaya leher/dada tidak menutupi baju).
3. Resize mask ke ukuran frame + Gaussian blur kecil.
4. Piksel frame asli di area mask digambar ulang **di atas** garment.

### 3.8 Smoothing
**One Euro Filter** per koordinat (`minCutoff=1.0`, `beta=0.007`, `dCutoff=1.0`, tuning saat test).
Visibility landmark < 0.5 selama > 300 ms → garment fade out + hint "Mundur sedikit, pastikan bahu dan pinggang terlihat".

## 4. Data

**Lokasi: portable, tidak di drive C.** Semua data disimpan di folder `data\` di samping aplikasi (default `D:\Coding\windows\virtual-tryon\data\`).

Urutan penentuan folder data (`app/core/paths.py`):
1. Environment variable `VTO_DATA_DIR` jika di-set.
2. Field `dataDir` di `config.json` di samping `main.py` / `.exe`.
3. Default: `<folder app>\data\`.

Folder bisa dipindah dari menu Settings → "Lokasi data" (app memindahkan isi folder lalu restart).

```
data\
  models\
    mediapipe\     pose_landmarker_full.task, selfie_multiclass_256x256.tflite
    hf\            cache Hugging Face (BiRefNet, CatVTON)
    torch\         cache torch hub
  wardrobe\
    <id>\garment.png
    <id>\original.jpg
    <id>\meta.json
  screenshots\
  hd\              hasil HD snapshot (fase 2)
  logs\
  settings.json    (kamera terpilih, mirror, resolusi)
```

**Mencegah cache tersembunyi ke drive C:** library ML secara default menyimpan cache di `C:\Users\<user>\.cache\`. Saat startup (sebelum import torch / huggingface), app men-set:
```
HF_HOME     = <data>\models\hf
TORCH_HOME  = <data>\models\torch
```
**Tooling di `D:\program`:** Python dan cache paket tidak di drive C.
```
D:\program\python\      Python 3.11 (managed by uv)
D:\program\uv-cache\    cache uv (wheel PyTorch dll)
D:\program\pip-cache\   cache pip
```
`env.bat` di root project men-set `UV_PYTHON_INSTALL_DIR`, `UV_PYTHON_INSTALL_BIN=0` (tidak membuat shim di `C:\Users\...\.local\bin`), `UV_CACHE_DIR`, `PIP_CACHE_DIR`; `run.bat` memanggil `env.bat` lebih dulu. Venv di `D:\Coding\windows\virtual-tryon\.venv`, sehingga instalasi PyTorch (±3 GB) tidak memenuhi drive C.

Catatan: jika nanti app di-install ke `C:\Program Files` (M3), folder itu tidak bisa ditulis tanpa admin → installer meminta pengguna memilih lokasi data (default drive non-C jika ada).

**meta.json:**
```json
{
  "id": "uuid",
  "source": "https://... | file | clipboard",
  "type": "flatlay | worn",
  "size": [w, h],
  "anchors": { "LS": [x, y], "RS": [x, y], "LH": [x, y], "RH": [x, y] },
  "userAdjust": { "scale": 1.0, "offsetY": 0.0, "widthMul": 1.0 },
  "createdAt": "2026-12-10T10:00:00"
}
```

Screenshot → `<data>\screenshots\`.

## 5. UI

```
┌──────────────────────────────────────────────────────┬──────────────┐
│  [Kamera ▾] [Mirror ☑]                       FPS 42  │ Wardrobe     │
│                                                      │ ┌──┐ ┌──┐    │
│                                                      │ │  │ │  │    │
│               VIDEO + GARMENT                        │ └──┘ └──┘    │
│                                                      │ [+ Tambah]   │
│        "Drop gambar baju di sini"                    │              │
│                                                      │ Adjust       │
│                                                      │ scale  ──●── │
├──────────────────────────────────────────────────────┤ offset ─●─── │
│ [📷 Screenshot] [✨ HD Snapshot] [📍 Edit Anchor]      │ width  ──●── │
└──────────────────────────────────────────────────────┴──────────────┘
```

- Tema gelap, video sebagai fokus.
- Seluruh area video menerima drop.
- Shortcut: Ctrl+V paste, Space screenshot, M mirror, ←/→ ganti baju.

## 6. Struktur Repo

```
virtual-tryon/
├─ docs/                    PRD.md, DESIGN.md, TASKS.md
├─ app/
│  ├─ main.py               entry point
│  ├─ ui/
│  │  ├─ main_window.py
│  │  ├─ video_view.py      (drop target, tampilan frame)
│  │  ├─ wardrobe_panel.py
│  │  └─ anchor_editor.py
│  ├─ core/
│  │  ├─ paths.py           lokasi folder data + env cache
│  │  ├─ capture.py         CaptureThread
│  │  ├─ tracking.py        InferenceThread (MediaPipe)
│  │  ├─ one_euro.py
│  │  ├─ mapping.py
│  │  ├─ warp.py            homography + composite
│  │  └─ occlusion.py
│  ├─ garment/
│  │  ├─ ingest.py          drop/paste/file/URL
│  │  ├─ cutout.py          BiRefNet / rembg
│  │  ├─ anchors.py
│  │  └─ wardrobe.py
│  └─ hd/
│     └─ catvton.py         (fase 2)
├─ tests/
│  ├─ fixtures/             10 gambar produk
│  └─ test_*.py
├─ scripts/
│  └─ download_models.py
├─ data\                   (gitignored) model, wardrobe, screenshot, settings
├─ config.json             (opsional) override dataDir
├─ requirements.txt
└─ run.bat
```

## 7. Tech Stack

| Layer | Pilihan |
|-------|---------|
| Bahasa | Python 3.11 |
| UI | PySide6 (Qt 6) |
| Kamera & warp | OpenCV (`opencv-python`), numpy |
| Tracking | `mediapipe` (Tasks API) |
| Cutout | BiRefNet (PyTorch cu128), fallback `rembg` |
| HD | CatVTON (fase 2) |
| HTTP | `httpx` |
| Test | `pytest` |
| Packaging (M3) | PyInstaller `--onedir` |

## 8. Performance Budget (720p, target ≤ 33 ms/frame)

| Tahap | Thread | Budget |
|-------|--------|--------|
| Capture | Capture | paralel |
| Pose (CPU) | Inference | ≤ 20 ms |
| Segmenter 256² (tiap 2 frame) | Inference | ≤ 8 ms rata-rata |
| Smoothing + mapping | UI | < 1 ms |
| Warp ROI + blend + occlusion | UI | ≤ 8 ms |
| Konversi ke QImage + paint | UI | ≤ 3 ms |

Inference dan render berjalan paralel; render memakai hasil tracking terakhir sehingga UI tetap mulus walau pose sedikit lebih lambat.

## 9. Testing
- **Unit (pytest):** One Euro Filter, mapping, anchor scanner flat-lay, homography ROI warp.
- **Fixture:** 10 gambar produk (5 flat-lay, 5 worn) → bandingkan anchor otomatis vs manual (toleransi 5% lebar garment).
- **Manual checklist:** berdiri tegak, miring 30°, tangan menyilang, angkat tangan, maju/mundur, keluar frame, cabut webcam.
- **Performa:** overlay waktu per tahap (debug mode, tombol F3).

## 10. Keputusan Terbuka
- Pose CPU cukup? → **Ya** (T0.6): `full` 12.5 ms/frame (~80 FPS) di 720p; lihat [BENCHMARKS.md](BENCHMARKS.md).
- Segmenter multiclass CPU ~75–120 ms → jalankan di thread sendiri (~8 Hz), bukan tiap 2 frame di InferenceThread (T1.5).
- Composite OpenCV cukup? → ukur di M1. Jika > 10 ms, pindah ke QOpenGLWidget.
