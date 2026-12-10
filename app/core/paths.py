"""Resolve the portable data folder and keep ML caches off drive C.

Order: VTO_DATA_DIR env var -> "dataDir" in config.json next to the app -> <app>/data.
Call init() before importing torch / huggingface libraries.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def app_root() -> Path:
    """Folder that holds main.py (source) or the .exe (frozen build)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _config_data_dir(root: Path) -> Path | None:
    cfg = root / "config.json"
    if not cfg.is_file():
        return None
    try:
        value = json.loads(cfg.read_text(encoding="utf-8")).get("dataDir")
    except (OSError, ValueError, AttributeError):
        return None
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else root / p


def resolve_data_dir(root: Path | None = None) -> Path:
    root = root or app_root()
    env = os.environ.get("VTO_DATA_DIR")
    if env:
        return Path(env)
    return _config_data_dir(root) or root / "data"


_data_dir: Path | None = None


def data_dir() -> Path:
    global _data_dir
    if _data_dir is None:
        _data_dir = resolve_data_dir()
    return _data_dir


def models_dir() -> Path:
    return data_dir() / "models"


def mediapipe_dir() -> Path:
    return models_dir() / "mediapipe"


def wardrobe_dir() -> Path:
    return data_dir() / "wardrobe"


def screenshots_dir() -> Path:
    return data_dir() / "screenshots"


def hd_dir() -> Path:
    return data_dir() / "hd"


def logs_dir() -> Path:
    return data_dir() / "logs"


def settings_file() -> Path:
    return data_dir() / "settings.json"


def init(root: Path | None = None) -> Path:
    """Create the data folder tree and point ML caches into it."""
    global _data_dir
    _data_dir = resolve_data_dir(root)
    for d in (mediapipe_dir(), models_dir() / "hf", models_dir() / "torch",
              wardrobe_dir(), screenshots_dir(), hd_dir(), logs_dir()):
        d.mkdir(parents=True, exist_ok=True)
    # VTO_ML_CACHE lets tests share the large ML downloads while using a temp data folder.
    cache = Path(os.environ["VTO_ML_CACHE"]) if os.environ.get("VTO_ML_CACHE") else models_dir()
    os.environ["HF_HOME"] = str(cache / "hf")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["U2NET_HOME"] = str(cache / "u2net")  # rembg fallback models
    return _data_dir


class RelocateError(Exception):
    pass


def relocate_data(new_dir: Path, root: Path | None = None) -> Path:
    """Move the data folder to new_dir and record it in config.json.

    Contents are copied first, then config.json is updated, then the old folder is removed,
    so a failure part-way leaves the old location in use. Restart the app afterwards.
    """
    import shutil

    root = root or app_root()
    old = resolve_data_dir(root).resolve()
    new = Path(new_dir).resolve()
    if new == old:
        return new
    if new.is_relative_to(old) or old.is_relative_to(new):
        raise RelocateError("Folder baru tidak boleh berada di dalam folder data lama (atau sebaliknya)")
    if new.exists() and any(new.iterdir()):
        raise RelocateError(f"Folder tujuan tidak kosong: {new}")
    if os.environ.get("VTO_DATA_DIR"):
        raise RelocateError("VTO_DATA_DIR di-set; ubah environment variable itu untuk memindah data")
    new.parent.mkdir(parents=True, exist_ok=True)
    if old.is_dir():
        shutil.copytree(old, new, dirs_exist_ok=True)
    else:
        new.mkdir(parents=True, exist_ok=True)
    cfg = root / "config.json"
    data = {}
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data["dataDir"] = str(new)
    cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if old.is_dir():
        shutil.rmtree(old, ignore_errors=True)
    return new
