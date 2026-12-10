import json
import os

from app.core import paths


def test_default_is_app_data(tmp_path, monkeypatch):
    monkeypatch.delenv("VTO_DATA_DIR", raising=False)
    assert paths.resolve_data_dir(tmp_path) == tmp_path / "data"


def test_config_json_overrides_default(tmp_path, monkeypatch):
    monkeypatch.delenv("VTO_DATA_DIR", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"dataDir": "E:/vto"}), encoding="utf-8")
    assert paths.resolve_data_dir(tmp_path).as_posix() == "E:/vto"


def test_config_relative_path(tmp_path, monkeypatch):
    monkeypatch.delenv("VTO_DATA_DIR", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"dataDir": "store"}), encoding="utf-8")
    assert paths.resolve_data_dir(tmp_path) == tmp_path / "store"


def test_env_overrides_config(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"dataDir": "E:/vto"}), encoding="utf-8")
    monkeypatch.setenv("VTO_DATA_DIR", str(tmp_path / "env"))
    assert paths.resolve_data_dir(tmp_path) == tmp_path / "env"


def test_broken_config_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("VTO_DATA_DIR", raising=False)
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
    assert paths.resolve_data_dir(tmp_path) == tmp_path / "data"


def test_init_creates_tree_and_sets_cache_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VTO_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    d = paths.init()
    assert d == tmp_path / "d"
    assert (d / "models" / "mediapipe").is_dir()
    assert (d / "wardrobe").is_dir()
    assert os.environ["HF_HOME"] == str(d / "models" / "hf")
    assert os.environ["TORCH_HOME"] == str(d / "models" / "torch")
