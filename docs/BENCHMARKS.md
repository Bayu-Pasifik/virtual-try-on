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
During the test the frames were almost black (mean 1.6/255): lens cover closed or room dark, which also lowers FPS through auto-exposure.
