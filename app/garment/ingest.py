"""Turn drops, pastes, files and URLs into images.

Pure functions (bytes / path / URL -> image) are separate from the Qt glue (QMimeData,
QClipboard) so they can be tested without a GUI.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import httpx
import numpy as np

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
MAX_BYTES = 30 * 1024 * 1024
LOW_RES_PX = 300
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class IngestError(Exception):
    pass


@dataclass
class Source:
    """What the user gave us, before loading."""
    kind: str                       # "image" | "file" | "url"
    image: np.ndarray | None = None  # BGR/BGRA when kind == "image"
    value: str = ""                 # path or URL


@dataclass
class Loaded:
    image: np.ndarray   # BGR or BGRA uint8
    source: str         # URL, file path, or "clipboard"
    raw: bytes | None = None  # original encoded bytes, when available

    @property
    def low_res(self) -> bool:
        return min(self.image.shape[:2]) < LOW_RES_PX


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IngestError("Bukan file gambar yang didukung (png/jpg/webp)")
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def load_file(path: str | Path) -> Loaded:
    p = Path(path)
    if not p.is_file():
        raise IngestError(f"File tidak ditemukan: {p}")
    if p.stat().st_size > MAX_BYTES:
        raise IngestError("File terlalu besar (> 30 MB)")
    data = p.read_bytes()
    return Loaded(decode_image(data), str(p), data)


def _data_url(url: str) -> bytes:
    m = re.match(r"data:image/[\w.+-]+;base64,(.*)$", url, re.S)
    if not m:
        raise IngestError("data: URL tidak berisi gambar base64")
    return base64.b64decode(m.group(1))


def download(url: str, client: httpx.Client | None = None, timeout: float = 20.0) -> Loaded:
    if url.startswith("data:"):
        data = _data_url(url)
        return Loaded(decode_image(data), "data-url", data)
    if urlparse(url).scheme not in ("http", "https"):
        raise IngestError(f"URL tidak didukung: {url[:80]}")
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=timeout,
                                    headers={"User-Agent": USER_AGENT, "Accept": "image/*,*/*;q=0.8"})
    try:
        with client.stream("GET", url) as r:
            if r.status_code >= 400:
                raise IngestError(f"Gagal mengunduh (HTTP {r.status_code})")
            chunks, total = [], 0
            for chunk in r.iter_bytes():
                total += len(chunk)
                if total > MAX_BYTES:
                    raise IngestError("Gambar terlalu besar (> 30 MB)")
                chunks.append(chunk)
    except httpx.HTTPError as e:
        raise IngestError(f"Gagal mengunduh: {e}") from e
    finally:
        if own:
            client.close()
    data = b"".join(chunks)
    return Loaded(decode_image(data), url, data)


def looks_like_url(text: str) -> bool:
    t = text.strip()
    return t.startswith(("http://", "https://", "data:image/"))


def file_from_url(url: str) -> str | None:
    """Local path for a file:// URL, else None."""
    u = urlparse(url)
    if u.scheme != "file":
        return None
    path = unquote(u.path)
    if re.match(r"^/[A-Za-z]:", path):  # /C:/x -> C:/x
        path = path[1:]
    return path


def load(src: Source) -> Loaded:
    if src.kind == "image":
        assert src.image is not None
        return Loaded(src.image, "clipboard")
    if src.kind == "file":
        return load_file(src.value)
    if src.kind == "url":
        return download(src.value)
    raise IngestError(f"Sumber tidak dikenal: {src.kind}")


# --- Qt glue -------------------------------------------------------------------------------

def qimage_to_numpy(qimg) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    arr = np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes()).reshape(h, img.bytesPerLine())
    rgba = arr[:, :w * 4].reshape(h, w, 4)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    if bgra[..., 3].min() == 255:
        return np.ascontiguousarray(bgra[..., :3])
    return bgra


def _img_src_from_html(html: str) -> str | None:
    m = re.search(r"<img[^>]+src=[\"']([^\"']+)[\"']", html, re.I)
    return m.group(1) if m else None


def source_from_mime(md) -> Source | None:
    """Pick the best source from QMimeData (drop or clipboard).

    Order: local image file > image URL (full resolution) > inline image data > text URL.
    Browsers put the <img> src in the HTML and the page link in urls(); prefer the image src.
    """
    urls = [u.toString() for u in md.urls()] if md.hasUrls() else []
    for u in urls:
        path = file_from_url(u)
        if path and Path(path).suffix.lower() in IMAGE_EXTS:
            return Source("file", value=path)
    if md.hasHtml():
        src = _img_src_from_html(md.html())
        if src and looks_like_url(src):
            return Source("url", value=src)
    for u in urls:
        if looks_like_url(u) and Path(urlparse(u).path).suffix.lower() in IMAGE_EXTS:
            return Source("url", value=u)
    if md.hasImage():
        qimg = md.imageData()
        if qimg is not None and not qimg.isNull():
            return Source("image", image=qimage_to_numpy(qimg))
    for u in urls:
        if looks_like_url(u):
            return Source("url", value=u)
    if md.hasText() and looks_like_url(md.text()):
        return Source("url", value=md.text().strip())
    return None
