# Tasks — Live Virtual Try-On (Windows Desktop App)

**Terkait:** [PRD.md](PRD.md), [DESIGN.md](DESIGN.md)
Estimasi: S = ≤ 2 jam, M = ½–1 hari, L = 1–2 hari.

---

## M0 — Fondasi (Minggu 1)

- [x] **T0.1** Init repo `virtual-tryon/` + git, struktur folder sesuai DESIGN §6 — S
- [x] **T0.2a** Python 3.11.16 di-install via `uv` ke `D:\program\python\`; `env.bat` men-set `UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR=D:\program\uv-cache`, `PIP_CACHE_DIR=D:\program\pip-cache`, `UV_PYTHON_INSTALL_BIN=0` — S
- [x] **T0.2** venv `.venv` dalam folder project (Python dari `D:\program\python`), `requirements.txt` (PySide6, opencv-python, mediapipe, numpy, httpx, pytest), `run.bat` memanggil `env.bat` dulu — S
- [x] **T0.2b** `paths.py`: resolve folder data (`VTO_DATA_DIR` → `config.json` → `<app>\data\`), set `HF_HOME` & `TORCH_HOME` sebelum import library ML, `data\` masuk `.gitignore` — S
- [x] **T0.3** `scripts/download_models.py`: unduh `pose_landmarker_full.task`, `pose_landmarker_lite.task`, `selfie_multiclass_256x256.tflite` ke `<data>\models\mediapipe\` — S
- [x] **T0.4** `capture.py`: CaptureThread 1280×720, slot frame terbaru, pilih kamera, handle kamera hilang — M
- [x] **T0.5** `main_window.py` + `video_view.py`: tampilkan frame, mirror toggle, overlay FPS — M
- [x] **T0.6** `tracking.py`: InferenceThread PoseLandmarker VIDEO mode, gambar skeleton debug; **ukur FPS `full` vs `lite`** — M

**Done when:** app terbuka, webcam + skeleton tampil real-time; angka FPS pose CPU tercatat (keputusan model pose).

## M1 — Overlay torso (Minggu 2–3)

### Render dulu (pakai PNG baju manual)
- [x] **T1.1** `one_euro.py` + unit test — S
- [x] **T1.2** `mapping.py`: landmark → target points (pad bahu/pinggul) + unit test — S
- [x] **T1.3** `warp.py`: homography 4 titik, warp ROI, alpha blend + unit test — M
- [x] **T1.4** Hubungkan: PNG kaos + anchor hardcode → tampil menempel di torso — S
- [x] **T1.5** Segmenter multiclass di `SegmentThread` sendiri (~11 FPS, input 384×216; lihat BENCHMARKS.md) — S
- [x] **T1.6** `occlusion.py`: mask body-skin dekat lengan, composite di atas garment — M
- [x] **T1.7** Fade out + hint saat bahu/pinggang tidak terlihat — S
- [x] **T1.8** Ukur waktu composite; kalau > 10 ms → catat untuk upgrade QOpenGLWidget — S

### Input & persiapan baju
- [ ] **T1.9** PyTorch **cu128**, verifikasi `torch.cuda.is_available()` + nama GPU RTX 5070 — S
- [ ] **T1.10** `cutout.py`: BiRefNet fp16 CUDA (lazy load), fallback `rembg` — M
- [ ] **T1.11** `ingest.py`: drag & drop (image data / URL / file), paste Ctrl+V, dialog file, input URL — M
- [x] **T1.12** `anchors.py` flat-lay: scanner alpha mask → LS/RS/LH/RH + test 5 fixture — M
- [ ] **T1.13** Jalankan persiapan garment di worker (QThreadPool) + loading indicator — S

### Wardrobe & UI
- [x] **T1.14** `wardrobe.py`: simpan/muat folder + `meta.json` — S
- [ ] **T1.15** `wardrobe_panel.py`: thumbnail, klik ganti baju, hapus item — M
- [ ] **T1.16** Slider scale / offsetY / width → simpan ke `userAdjust` — S
- [ ] **T1.17** Screenshot ke `<data>\screenshots\` + shortcut (Space, M, ←/→, Ctrl+V) — S
- [x] **T1.18** Settings persisten (kamera, mirror) di `<data>\settings.json` — S
- [x] **T1.19** Menu Settings → "Lokasi data": pilih folder baru, pindahkan isi, restart — M

**Done when:** drag gambar kaos flat-lay dari browser → dalam ≤ 3 detik kaos menempel di torso, ikut gerak, tangan menyilang tetap terlihat, ≥ 30 FPS.

## M1.5 — Lengan & foto "worn" (Minggu 4)

- [ ] **T1.5.1** `anchors.py` worn: pose pada foto produk + mask kelas `clothes` AND alpha BiRefNet — M
- [ ] **T1.5.2** Auto-klasifikasi flat-lay vs worn — S
- [ ] **T1.5.3** Potong region sleeve kiri/kanan dari mask — M
- [ ] **T1.5.4** Transform sleeve mengikuti bahu→siku + feather sambungan — L
- [ ] **T1.5.5** `anchor_editor.py`: drag titik anchor, simpan — M
- [ ] **T1.5.6** Shading tipis dari luminance frame (opsional) — S
- [ ] **T1.5.7** Uji 10 fixture (5 flat-lay, 5 worn) dari berbagai toko, catat hasil — M

**Done when:** kemeja lengan pendek & panjang ikut gerak lengan atas; foto produk dipakai model bisa dipakai.

## M2 — HD Snapshot (Minggu 5–6)

- [ ] **T2.1** Install CatVTON, sesuaikan dependency ke torch cu128 — M
- [ ] **T2.2** `hd/catvton.py`: frame + garment → hasil, fp16, lazy load, ukur waktu & VRAM (BiRefNet + CatVTON muat bersamaan di 12 GB?) — M
- [ ] **T2.3** Tombol "HD Snapshot" + panel hasil + progress — S
- [ ] **T2.4** Simpan hasil HD ke galeri — S

**Done when:** HD snapshot ≤ 15 detik di RTX 5070, tanpa out-of-memory.

## M3 — Packaging (nanti)

- [ ] **T3.1** PyInstaller `--onedir`, model diunduh saat first run — M
- [ ] **T3.2** Installer (Inno Setup) + shortcut Start Menu — M
- [ ] **T3.3** Uji di PC bersih (tanpa Python) — S

## Backlog

- [ ] Composite di GPU (QOpenGLWidget + shader)
- [ ] Pose ONNX di GPU (RTMPose via onnxruntime-gpu) jika CPU kurang
- [ ] Output virtual camera (Zoom/OBS)
- [ ] Rekam video pendek
- [ ] Outerwear (jaket terbuka), bawahan (celana/rok)
- [ ] Mesh deformation MLS/ARAP untuk torso

## Urutan Kerja yang Disarankan

T0.1 → T0.6 (ukur FPS pose) → T1.1–T1.8 (render dengan PNG manual) → T1.9–T1.13 → T1.14–T1.18 → M1.5 → M2.

Alasan: bagian paling berisiko (performa pose di CPU + kualitas warp real-time) dibuktikan dulu sebelum mengerjakan alur input baju.
