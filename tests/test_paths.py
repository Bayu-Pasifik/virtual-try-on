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
    monkeypatch.delenv("VTO_ML_CACHE", raising=False)
    d = paths.init()
    assert d == tmp_path / "d"
    assert (d / "models" / "mediapipe").is_dir()
    assert (d / "wardrobe").is_dir()
    assert os.environ["HF_HOME"] == str(d / "models" / "hf")
    assert os.environ["TORCH_HOME"] == str(d / "models" / "torch")


def test_relocate_moves_contents_and_writes_config(tmp_path, monkeypatch):
    monkeypatch.delenv("VTO_DATA_DIR", raising=False)
    old = tmp_path / "data"
    (old / "wardrobe" / "abc").mkdir(parents=True)
    (old / "wardrobe" / "abc" / "meta.json").write_text("{}")
    new = tmp_path / "elsewhere" / "vto"
    assert paths.relocate_data(new, tmp_path) == new.resolve()
    assert (new / "wardrobe" / "abc" / "meta.json").is_file()
    assert not old.exists()
    assert paths.resolve_data_dir(tmp_path).resolve() == new.resolve()


def test_relocate_rejects_nested_and_nonempty(tmp_path, monkeypatch):
    import pytest
    monkeypatch.delenv("VTO_DATA_DIR", raising=False)
    (tmp_path / "data").mkdir()
    with pytest.raises(paths.RelocateError):
        paths.relocate_data(tmp_path / "data" / "inner", tmp_path)
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("1")
    with pytest.raises(paths.RelocateError):
        paths.relocate_data(full, tmp_path)
    assert (tmp_path / "data").is_dir()
