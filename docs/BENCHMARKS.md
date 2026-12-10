# Benchmarks

Host: Ryzen 7 8700F, RTX 5070, 31.6 GB RAM, Windows 11. Python 3.11.16, mediapipe 1.3.0, opencv 5.1.0.
Command: `.venv\Scripts\python.exe -m scripts.bench_pose [--image tests\fixtures\person_pose.jpg]`

## M0 — T0.6 Pose on CPU (1280×720, 2026-12-10)

| Model | Source | Mean | p95 | ~FPS | Pose found |
|-------|--------|------|-----|------|------------|
| pose full | photo (person visible) | 12.5 ms | 13.2 ms | 80 | 150/150 |
| pose lite | photo (person visible) | 9.9 ms | 10.6 ms | 101 | 150/150 |
| pose full | webcam (dark, no person) | 8.8 ms | 9.5 ms | 114 | 0/150 |
| segmenter multiclass 256 | photo | 122.7 ms | 128.5 ms | 8 | — |

Segmenter input size barely matters (model cost dominates): 1280×720 115 ms, 640×360 86 ms, 256×144 77 ms.

In the app (still image source at 30 FPS): render 30.1 FPS, pose 30.1 FPS, 12.8 ms per pose call.

**Decision:** use `pose_landmarker_full` (budget ≤ 20 ms met with margin). `lite` stays as an option in the UI.

**Open issue for T1.5:** the multiclass segmenter needs ~75–120 ms on CPU, far over the 8 ms budget.
Run it on its own thread at its own rate (~8 Hz) so it never blocks pose, and reuse the latest mask.

## Webcam

Built-in webcam index 0: no MJPG; YUY2 only. 1280×720: MSMF ~17 FPS, DSHOW ~10 FPS. Capture uses MSMF first, DSHOW as fallback.
During the first test the frames were almost black (mean 1.6/255, lens cover closed): ~17 FPS through auto-exposure.
With the cover open (mean 36/255): MSMF delivers 30 FPS at 1280×720.

Live webcam, person in frame (2026-12-10): pose full 12.4 ms (150/150 found), lite 10.6 ms, segmenter 128 ms.
App live: pose 27 FPS, segmenter 13 FPS, warp 4.1 ms.

## M1 — T1.8 Render cost (1280×720, 2026-12-10)

Command: `.venv\Scripts\python.exe -m scripts.bench_render` (random frame and random segmentation mask = worst case for occlusion).
Torso scale 1.0 = shoulders 240 px apart (user ~1.5 m from the webcam); 1.5 = very close.

| Torso scale | Occlusion | Render (warp + blend + occlusion) | QImage |
|-------------|-----------|-----------------------------------|--------|
| 0.6 | off | 1.1 ms | 0.3 ms |
| 0.6 | on | 1.8 ms | 0.3 ms |
| 1.0 | off | 2.6 ms | 0.3 ms |
| 1.0 | on | 4.5 ms | 0.4 ms |
| 1.5 | off | 5.4 ms | 0.4 ms |
| 1.5 | on | 10.0 ms | 0.4 ms |

First version used uint16 numpy math for blending: 17 ms at scale 1.0 and 37 ms at scale 1.5. Switching to OpenCV
saturating ops (`cv2.multiply`/`cv2.add`) and limiting the occlusion mix to the arm bounding box cut it 4×.

**Decision:** stay on the CPU (OpenCV) compositor. Typical distance is well under the 8 ms budget; only the very-close
worst case touches 10 ms. Move to `QOpenGLWidget` (backlog) only if real webcam use shows frame drops.

## Garment cutout (T1.10) — RTX 5070, torch 2.11.0+cu128

| Backend | Cold (model load) | Warm per image | Peak VRAM |
|---------|-------------------|----------------|-----------|
| BiRefNet fp16 CUDA, 1024 input | 6.3 s (first ever run adds ~900 MB download) | 152–156 ms | 1.58 GB |
| rembg `isnet-general-use` CPU fallback | ~7 min first run (model download) | 0.66 s | — |

Test photo: `flat_blue_tee_floor.jpg` (Wikimedia). Images that already have a useful alpha channel skip the model (`existing-alpha`).

## Real product photos (T1.5.7)

`scripts/fetch_real_fixtures.py` downloads 10 Wikimedia Commons photos listed in `tests/real/manifest.json`
(5 flat-lay, 5 worn); `scripts/eval_fixtures.py` runs the full pipeline and renders each onto
`tests/fixtures/person_pose.jpg` (arms horizontal, the hardest case for sleeves). Contact sheet: `data/logs/eval_fixtures.png`.

| Photo | Kind | Detected | Cutout | Prepare (warm) | Result |
|-------|------|----------|--------|----------------|--------|
| flat_white_tee_carpet | flat-lay | flat-lay | birefnet-cuda | 0.3 s* | good; carpet removed cleanly |
| flat_puzzle_blue | flat-lay | flat-lay | existing-alpha | 0.31 s | good |
| flat_puzzle_black | flat-lay | flat-lay | existing-alpha | 0.22 s | good |
| flat_blue_tee_floor | flat-lay | flat-lay | birefnet-cuda | 0.33 s | good |
| flat_white_tee_mockup | flat-lay | flat-lay | birefnet-cuda | 0.29 s | good |
| worn_man_longsleeve | worn | worn | birefnet-cuda | 0.58 s | good; long sleeves follow the arms |
| worn_man_green | worn | worn | birefnet-cuda | 0.61 s | ok; hands at the hem leave small skin patches |
| worn_woman_vneck | worn | worn | birefnet-cuda | 0.48 s | ok; a strand of hair stays on the shoulder |
| worn_woman_red | worn | worn | birefnet-cuda | 0.56 s | poor; long hair and arms across the shirt cut holes and leave hair |
| worn_woman_polo | worn | worn | birefnet-cuda | 0.63 s | ok; short sleeves are thin strips when arms are raised |

\* first photo of a run also loads BiRefNet (~6 s; ~25 s when Windows file cache is cold).

Classification flat-lay vs worn: **10/10**. Flat-lay photos give the best overlays. Worn photos work when the
arms hang clear of the torso and hair is behind the shoulders; hair over the shirt and arms crossing it are the
main failure cases (the anchor editor can fix placement, not missing cloth).

Fixed while running this: sleeve pivot sat at mid-torso for long sleeves (now capped near the armhole) and
arm-skin occlusion erased sleeves over the user's own arm.

## Packaged build (T3.1)

`packaging\build.bat` → `D:\program\vto-build\dist\VirtualTryOn\` (PyInstaller 6.22 `--onedir`, 621 MB, CPU build
without torch). Run with an empty data folder: the three MediaPipe models (31 MB) downloaded on first start, then
`--image tests\fixtures\person_pose.jpg --smoke 8` gave render 30 FPS, pose 29.8 FPS / 17.7 ms, segmenter 11 FPS.
In this build garment cutout uses rembg on the CPU and HD snapshot is disabled.

## Installer (T3.2)

`ISCC.exe packaging\installer.iss` (Inno Setup 6.7.3) → `D:\program\vto-build\installer\VirtualTryOn-Setup-0.1.0.exe`,
170 MB (lzma2/max, 108 s). Per-user install, no admin; the folder page lets it go on drive D.
Silent install to `D:\program\vto-install-test`: Start Menu entries "Virtual Try-On" and "Uninstall Virtual Try-On"
created; the installed exe downloaded the models on first start and ran the smoke test at 30 FPS.
Silent uninstall removed the program files and shortcuts and kept the `data\` folder (wardrobe, models).

## HD snapshot — CatVTON (T2.1–T2.4), RTX 5070

Weights: `stable-diffusion-v1-5/stable-diffusion-inpainting` UNet (fp16 safetensors), `stabilityai/sd-vae-ft-mse`,
`zhengchong/CatVTON` `mix-48k-1024` attention (CC BY-NC-SA 4.0). ~2 GB download (`scripts/fetch_hd_models.py`).
The upstream CatVTON repository is gone (404); inference is reimplemented in `app/hd/catvton.py` from the
published pipeline, with the try-on mask from MediaPipe (no DensePose/SCHP/detectron2).

`scripts/bench_hd.py`, 768×1024, 30 DDIM steps, CFG 2.5, fp16:

| | Load | 30 steps | Peak VRAM |
|---|------|----------|-----------|
| CatVTON alone | 2.3–2.9 s | 22.1 s | 3.57 GB |
| CatVTON + BiRefNet resident | 2.9 s | 22.1 s | 4.00 GB |

BiRefNet and CatVTON fit together in 12 GB with ~8 GB to spare. In the app (button → worker → result dialog →
`data\hd\`): 34 s for the first snapshot including model load, 30 progress updates.
Forearms and hands are kept out of the mask; without that the model turned T-shirts into long sleeves.
