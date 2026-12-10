"""Wardrobe storage: one folder per garment under <data>/wardrobe/<id>/.

garment.png   BGRA cutout
original.jpg  source image (as given)
meta.json     id, source, type, size, anchors, userAdjust, createdAt
"""
from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ADJUST = {"scale": 1.0, "offsetY": 0.0, "widthMul": 1.0}


@dataclass
class WardrobeItem:
    id: str
    source: str
    type: str                                # "flatlay" | "worn"
    size: list[int]                          # [w, h] of garment.png
    anchors: dict[str, list[float]]
    userAdjust: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ADJUST))
    createdAt: str = ""

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "WardrobeItem":
        adjust = dict(DEFAULT_ADJUST)
        adjust.update(d.get("userAdjust") or {})
        return cls(id=d["id"], source=d.get("source", ""), type=d.get("type", "flatlay"),
                   size=list(d.get("size", [0, 0])), anchors=d["anchors"],
                   userAdjust=adjust, createdAt=d.get("createdAt", ""))


class Wardrobe:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, item_id: str) -> Path:
        return self.root / item_id

    def add(self, garment_bgra: np.ndarray, anchors: dict, source: str, gtype: str = "flatlay",
            original: np.ndarray | bytes | None = None) -> WardrobeItem:
        item_id = uuid.uuid4().hex[:12]
        d = self.folder(item_id)
        d.mkdir(parents=True)
        if not cv2.imwrite(str(d / "garment.png"), garment_bgra):
            raise OSError(f"Gagal menyimpan {d / 'garment.png'}")
        if isinstance(original, bytes):
            (d / "original.jpg").write_bytes(original)
        elif original is not None:
            cv2.imwrite(str(d / "original.jpg"), original[..., :3])
        h, w = garment_bgra.shape[:2]
        item = WardrobeItem(item_id, source, gtype, [w, h], anchors,
                            createdAt=datetime.now().isoformat(timespec="microseconds"))
        self.save_meta(item)
        return item

    def save_meta(self, item: WardrobeItem) -> None:
        p = self.folder(item.id) / "meta.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(item.to_json(), indent=2), encoding="utf-8")
        tmp.replace(p)

    def items(self) -> list[WardrobeItem]:
        """All valid items, oldest first. Broken folders are skipped."""
        out = []
        for d in self.root.iterdir() if self.root.is_dir() else []:
            meta = d / "meta.json"
            if not (meta.is_file() and (d / "garment.png").is_file()):
                continue
            try:
                out.append(WardrobeItem.from_json(json.loads(meta.read_text(encoding="utf-8"))))
            except (ValueError, KeyError):
                continue
        return sorted(out, key=lambda i: (i.createdAt, i.id))

    def get(self, item_id: str) -> WardrobeItem | None:
        return next((i for i in self.items() if i.id == item_id), None)

    def load_image(self, item: WardrobeItem) -> np.ndarray:
        img = cv2.imread(str(self.folder(item.id) / "garment.png"), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise OSError(f"garment.png hilang untuk {item.id}")
        return img

    def thumbnail_path(self, item: WardrobeItem) -> Path:
        return self.folder(item.id) / "garment.png"

    def remove(self, item_id: str) -> None:
        d = self.folder(item_id)
        if d.is_dir() and d.parent == self.root:
            shutil.rmtree(d)
