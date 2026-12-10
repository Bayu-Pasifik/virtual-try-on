# Live Virtual Try-On (Windows)

Desktop app (PySide6 + OpenCV + MediaPipe) that overlays a garment image on your webcam feed in real time.

See [docs/PRD.md](docs/PRD.md), [docs/DESIGN.md](docs/DESIGN.md), [docs/TASKS.md](docs/TASKS.md).

## Setup

```bat
setup.bat        rem create .venv and install requirements
run.bat          rem start the app
```

All data (models, wardrobe, screenshots, settings) lives in `data\` next to the app, or in `VTO_DATA_DIR`.
