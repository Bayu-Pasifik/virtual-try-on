"""Run tests against a temporary data folder so the real wardrobe/settings stay untouched.

MediaPipe models are copied from the real data folder when present (tests needing them skip otherwise).
"""
import os
import shutil
from pathlib import Path

import pytest

from app.core import paths

REAL_DATA = paths.resolve_data_dir()


@pytest.fixture(scope="session", autouse=True)
def _temp_data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("vto-data")
    src = REAL_DATA / "models" / "mediapipe"
    if src.is_dir():
        shutil.copytree(src, d / "models" / "mediapipe")
    os.environ.setdefault("VTO_ML_CACHE", str(REAL_DATA / "models"))  # no 1 GB re-downloads
    old = os.environ.get("VTO_DATA_DIR")
    os.environ["VTO_DATA_DIR"] = str(d)
    paths.init()
    yield d
    if old is None:
        os.environ.pop("VTO_DATA_DIR", None)
    else:
        os.environ["VTO_DATA_DIR"] = old


@pytest.fixture(autouse=True)
def _restore_data_dir(_temp_data_dir):
    """Tests that call paths.init() with their own VTO_DATA_DIR must not leak it."""
    yield
    paths._data_dir = _temp_data_dir
