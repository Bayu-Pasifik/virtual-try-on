# Live Virtual Try-On (Windows)

Desktop app (PySide6 + OpenCV + MediaPipe) that puts a garment photo on your webcam image in real time.
An optional HD snapshot re-renders one frame with CatVTON on the GPU.

Planning docs: [PRD](docs/PRD.md), [design](docs/DESIGN.md), [tasks](docs/TASKS.md), [benchmarks](docs/BENCHMARKS.md).

## Setup

Requires Windows 10/11, [uv](https://docs.astral.sh/uv/), and for the GPU features an NVIDIA GPU with a CUDA 12.8 driver.

```bat
setup.bat                                   rem .venv + base requirements (Python 3.11 via uv, kept off drive C)
.venv\Scripts\python.exe -m scripts.download_models   rem MediaPipe pose + segmentation models
```

GPU stack (garment cutout with BiRefNet, HD snapshot). Install from the PyTorch index only; PyPI ships CPU-only Windows wheels:

```bat
call env.bat
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 -r requirements-gpu.txt
uv pip install --python .venv\Scripts\python.exe -r requirements-ml.txt
```

## Run

```bat
run.bat                       rem webcam (last used camera)
run.bat --image photo.jpg     rem still photo instead of the webcam, for testing
```

Add a garment by dropping an image (file, or straight from a browser) onto the video, pasting with Ctrl+V,
the **Buka gambar baju…** button, or the URL box. Flat-lay photos and photos of a person wearing the top both work.

| Key | Action |
|-----|--------|
| Ctrl+V | paste image or image URL |
| Space | screenshot to `data\screenshots\` |
| M | mirror on/off |
| ← / → | previous / next garment |
| Del | delete selected garment |

## Data

Everything the app writes (models, wardrobe, screenshots, HD results, settings) lives in `data\` next to the app.
Override with the `VTO_DATA_DIR` environment variable or `{"dataDir": "E:\\vto"}` in `config.json`,
or move it from **Settings → Lokasi data…**. ML caches (`HF_HOME`, `TORCH_HOME`, `U2NET_HOME`) point into `data\models\`.

## Tests

```bat
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m scripts.bench_pose      rem pose speed on the webcam
.venv\Scripts\python.exe -m scripts.bench_render    rem overlay compositing cost
.venv\Scripts\python.exe -m scripts.fetch_real_fixtures && .venv\Scripts\python.exe -m scripts.eval_fixtures
```

## Packaging (CPU build)

```bat
packaginguild.bat                                    rem PyInstaller onedir -> D:\programto-build\dist
"%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" packaging\installer.iss   rem -> D:\programto-build\installer
```

The packaged app has no PyTorch: garment cutout runs on the CPU (rembg) and HD snapshot is disabled.

## Model licences

- MediaPipe pose / segmentation models: Apache 2.0.
- BiRefNet (garment cutout): MIT.
- CatVTON attention weights (`zhengchong/CatVTON`): **CC BY-NC-SA 4.0, non-commercial use only.**
  The HD snapshot feature inherits that restriction.
- Real-photo test fixtures are downloaded from Wikimedia Commons; licences are listed in `tests/real/manifest.json`.
