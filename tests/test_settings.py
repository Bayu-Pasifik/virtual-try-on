import json

import pytest

from app.core.settings import DEFAULTS, Settings


def test_defaults_when_missing(tmp_path):
    s = Settings(tmp_path / "settings.json")
    assert s.values == DEFAULTS


def test_roundtrip(tmp_path):
    p = tmp_path / "settings.json"
    s = Settings(p)
    s.set("camera", 2)
    s.set("mirror", False)
    s2 = Settings(p)
    assert s2["camera"] == 2 and s2["mirror"] is False


def test_bad_types_and_unknown_keys_ignored(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"camera": "x", "mirror": False, "evil": 1}))
    s = Settings(p)
    assert s["camera"] == 0 and s["mirror"] is False and "evil" not in s.values


def test_corrupt_file(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text("{nope")
    assert Settings(p).values == DEFAULTS


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(KeyError):
        Settings(tmp_path / "s.json").set("nope", 1)
