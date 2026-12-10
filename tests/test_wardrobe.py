import json

import numpy as np

from app.garment.wardrobe import Wardrobe, WardrobeItem

ANCH = {"LS": [90, 10], "RS": [10, 10], "RH": [10, 90], "LH": [90, 90]}


def garment():
    g = np.zeros((120, 100, 4), np.uint8)
    g[10:110, 10:90] = (0, 0, 255, 255)
    return g


def test_add_and_reload(tmp_path):
    w = Wardrobe(tmp_path)
    item = w.add(garment(), ANCH, "https://x/a.jpg", original=b"\xff\xd8jpeg")
    d = tmp_path / item.id
    assert (d / "garment.png").is_file() and (d / "original.jpg").read_bytes() == b"\xff\xd8jpeg"
    meta = json.loads((d / "meta.json").read_text())
    assert meta["size"] == [100, 120] and meta["anchors"] == ANCH
    assert meta["userAdjust"] == {"scale": 1.0, "offsetY": 0.0, "widthMul": 1.0}
    again = Wardrobe(tmp_path)
    [loaded] = again.items()
    assert loaded == item
    assert again.load_image(loaded).shape == (120, 100, 4)


def test_items_sorted_and_remove(tmp_path):
    w = Wardrobe(tmp_path)
    a = w.add(garment(), ANCH, "a")
    b = w.add(garment(), ANCH, "b")
    a.createdAt, b.createdAt = "2026-01-02T00:00:00", "2026-01-01T00:00:00"
    w.save_meta(a)
    w.save_meta(b)
    assert [i.id for i in w.items()] == [b.id, a.id]
    w.remove(b.id)
    assert [i.id for i in w.items()] == [a.id]
    assert not (tmp_path / b.id).exists()


def test_user_adjust_persists(tmp_path):
    w = Wardrobe(tmp_path)
    item = w.add(garment(), ANCH, "a")
    item.userAdjust["scale"] = 1.2
    w.save_meta(item)
    assert w.get(item.id).userAdjust["scale"] == 1.2


def test_broken_folders_skipped(tmp_path):
    w = Wardrobe(tmp_path)
    w.add(garment(), ANCH, "ok")
    (tmp_path / "junk").mkdir()
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "garment.png").write_bytes(b"")
    (tmp_path / "bad" / "meta.json").write_text("{oops")
    assert len(w.items()) == 1


def test_old_meta_without_adjust():
    item = WardrobeItem.from_json({"id": "x", "anchors": ANCH})
    assert item.userAdjust["widthMul"] == 1.0 and item.type == "flatlay"
