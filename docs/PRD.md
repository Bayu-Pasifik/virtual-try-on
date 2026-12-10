# PRD — Live Virtual Try-On (Windows Desktop App)

**Versi:** 0.2 (draft) — diganti dari Chrome extension ke aplikasi Windows
**Tanggal:** 2026-12-10
**Mode:** Real-time (webcam)
**Platform target:** Windows 11, GPU NVIDIA RTX 5070 12 GB, Ryzen 7 8700F, RAM 32 GB

---

## 1. Ringkasan

Aplikasi desktop Windows untuk mencoba pakaian secara **real-time lewat webcam**, seperti cermin virtual. Pengguna memasukkan gambar baju (drag & drop dari browser, paste, URL, atau file), lalu melihat dirinya memakai baju tersebut di layar, mengikuti gerakan tubuh.

Semua proses berjalan **lokal di PC** — tidak ada foto/video yang dikirim ke internet.

## 2. Masalah

- Belanja baju online sulit membayangkan bagaimana baju terlihat di badan sendiri.
- Layanan virtual try-on yang ada memproses foto di cloud: masalah privasi, butuh akun/kuota, tidak real-time.

## 3. Tujuan

| # | Tujuan | Ukuran keberhasilan |
|---|--------|---------------------|
| G1 | Try-on real-time responsif | ≥ 30 FPS pada 720p, latency < 80 ms |
| G2 | 100% lokal / privasi | Tidak ada request jaringan selain mengunduh gambar produk yang diminta pengguna |
| G3 | Input baju mudah | Drag gambar dari browser ke app → baju tampil ≤ 3 detik |
| G4 | Hasil meyakinkan untuk atasan (kaos, kemeja, jaket) | Baju menempel bahu–pinggang, ikut gerak, lengan pengguna tidak tertutup baju |

## 4. Non-Goals (MVP)

- Kualitas fotorealistik setara model diffusion (fase 2: "HD Snapshot").
- Celana, rok, dress, sepatu, aksesori.
- Simulasi kain 3D.
- Rekomendasi ukuran.
- Integrasi otomatis dengan browser / toko online.
- Installer & auto-update (MVP cukup `run.bat`).

## 5. Persona

**Pembeli online** yang sering belanja fashion, punya PC dengan webcam, peduli privasi, ingin cepat tahu "cocok atau tidak" sebelum beli.

## 6. User Stories

1. Sebagai pembeli, saya bisa **drag gambar produk dari browser** ke jendela app untuk langsung mencobanya.
2. Sebagai pembeli, saya bisa **paste** (Ctrl+V) gambar atau URL gambar, atau memilih file dari disk.
3. Sebagai pembeli, saya melihat diri saya di webcam memakai baju itu, dan baju ikut bergerak.
4. Sebagai pembeli, saya bisa mengganti baju dari **wardrobe** (daftar baju yang pernah saya masukkan).
5. Sebagai pembeli, saya bisa mengatur skala/posisi baju jika kurang pas, dan mengoreksi titik bahu/pinggang baju.
6. Sebagai pembeli, saya bisa mengambil screenshot hasil try-on.
7. *(Fase 2)* Sebagai pembeli, saya bisa klik "HD Snapshot" untuk gambar fotorealistik (CatVTON) dalam beberapa detik.

## 7. Kebutuhan Fungsional

### 7.1 Input baju
- **F1.** Drag & drop gambar dari browser atau Explorer ke jendela app (menerima data gambar maupun URL).
- **F2.** Paste dari clipboard (gambar atau URL).
- **F3.** Dialog "Open file" (PNG/JPG/WEBP).
- **F4.** Kolom input URL gambar.

### 7.2 Persiapan garment
- **F5.** Background gambar dihapus otomatis (cutout transparan).
- **F6.** Sistem menentukan anchor garment: bahu kiri/kanan, pinggang kiri/kanan (ujung lengan di fase 1.5).
- **F7.** Mendukung foto **flat-lay / ghost mannequin** dan foto **dipakai model**.
- **F8.** Garment disimpan di wardrobe lokal, di folder data portable `data\` di samping aplikasi (default bukan drive C); lokasi bisa diganti pengguna.

### 7.3 Try-on real-time
- **F9.** Pilih webcam (jika lebih dari satu), resolusi default 1280×720.
- **F10.** Pose tracking tubuh setiap frame.
- **F11.** Garment di-warp mengikuti bahu–pinggang (lengan atas di fase 1.5).
- **F12.** Lengan/tangan pengguna di depan badan tetap terlihat di atas baju (occlusion).
- **F13.** Smoothing agar baju tidak bergetar.
- **F14.** Kontrol manual: skala, offset vertikal, lebar.
- **F15.** Screenshot (simpan PNG ke folder Pictures).
- **F16.** Indikator FPS (debug) dan hint jika tubuh tidak terdeteksi.
- **F17.** Mode cermin (mirror) on/off.

### 7.4 Fase 2
- **F18.** "HD Snapshot": frame + garment → CatVTON → hasil fotorealistik di panel samping.

## 8. Kebutuhan Non-Fungsional

| Kategori | Kebutuhan |
|----------|-----------|
| Performa | ≥ 30 FPS 720p; persiapan garment ≤ 3 detik; startup ≤ 10 detik |
| Privasi | Video tidak pernah disimpan/dikirim kecuali screenshot oleh pengguna |
| Offline | Semua model disimpan lokal setelah unduhan pertama |
| Kompatibilitas | Windows 10/11 64-bit, GPU NVIDIA (CUDA 12.8+ untuk RTX 50-series) |
| Stabilitas | Webcam dicabut / tidak ada → pesan jelas, app tidak crash |

## 9. Asumsi & Batasan

- Bahu dan pinggang pengguna terlihat di kamera.
- Pencahayaan cukup.
- Hasil real-time adalah **overlay 2D**, bukan rendering fotorealistik.
- MediaPipe Python di Windows hanya jalan di **CPU** (tidak ada GPU delegate) — Ryzen 7 8700F diperkirakan cukup, perlu diukur di M0.

## 10. Risiko

| Risiko | Dampak | Mitigasi |
|--------|--------|----------|
| Pose CPU terlalu lambat | FPS < 30 | Model `lite`, inference di thread terpisah, atau ganti pose model ONNX di GPU |
| Anchor garment salah | Baju miring | Editor anchor manual |
| Jitter pose | Baju bergetar | One Euro Filter |
| Lengan tertutup baju | Tidak realistis | Segmentasi multiclass (body-skin) |
| Situs memblokir unduh gambar via URL | Gagal ambil | Drag data gambar langsung / paste gambar / simpan file manual |
| Ukuran app besar (PyTorch ±3 GB) | Distribusi berat | MVP jalan dari venv; packaging di belakang |
| Lisensi model (BiRefNet, CatVTON) | Tidak boleh komersial | Pemakaian pribadi; cek lisensi sebelum distribusi |

## 11. Milestone

| Fase | Isi | Target |
|------|-----|--------|
| M0 | Setup project, jendela app + webcam + pose tracking | Minggu 1 |
| M1 | Input baju, cutout, overlay torso, occlusion, smoothing, wardrobe | Minggu 2–3 |
| M1.5 | Lengan baju, foto "dipakai model", editor anchor | Minggu 4 |
| M2 | HD Snapshot (CatVTON) | Minggu 5–6 |
| M3 | Packaging (PyInstaller / installer) | Nanti |

## 12. Open Questions

- Perlu output sebagai **virtual camera** (dipakai di Zoom/OBS)?
- Perlu dukungan jaket terbuka di atas baju yang sedang dipakai?
