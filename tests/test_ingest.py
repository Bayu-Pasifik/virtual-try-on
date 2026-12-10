import base64
import os

import cv2
import httpx
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.garment import ingest  # noqa: E402


def png_bytes(w=400, h=500, alpha=False):
    img = np.zeros((h, w, 4 if alpha else 3), np.uint8)
    img[..., 2] = 200
    if alpha:
        img[..., 3] = 255
        img[:10] = 0
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_decode_png_keeps_alpha():
    img = ingest.decode_image(png_bytes(alpha=True))
    assert img.shape == (500, 400, 4)


def test_decode_garbage_raises():
    with pytest.raises(ingest.IngestError):
        ingest.decode_image(b"not an image")


def test_load_file_and_low_res(tmp_path):
    p = tmp_path / "small.png"
    p.write_bytes(png_bytes(200, 250))
    item = ingest.load_file(p)
    assert item.image.shape[:2] == (250, 200)
    assert item.low_res
    p2 = tmp_path / "big.png"
    p2.write_bytes(png_bytes())
    assert not ingest.load_file(p2).low_res


def test_load_missing_file():
    with pytest.raises(ingest.IngestError):
        ingest.load_file("Z:/nope/missing.png")


def test_download_ok_sends_browser_user_agent():
    seen = {}

    def handler(req):
        seen["ua"] = req.headers.get("user-agent")
        return httpx.Response(200, content=png_bytes())

    client = mock_client(handler)
    client.headers["User-Agent"] = ingest.USER_AGENT
    item = ingest.download("https://shop.example/shirt.png", client=client)
    assert item.image.shape[:2] == (500, 400)
    assert "Mozilla" in seen["ua"]


def test_download_http_error():
    with pytest.raises(ingest.IngestError, match="403"):
        ingest.download("https://x.example/a.png", client=mock_client(lambda r: httpx.Response(403)))


def test_download_too_big(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_BYTES", 100)
    with pytest.raises(ingest.IngestError, match="besar"):
        ingest.download("https://x.example/a.png",
                        client=mock_client(lambda r: httpx.Response(200, content=png_bytes())))


def test_data_url():
    url = "data:image/png;base64," + base64.b64encode(png_bytes()).decode()
    assert ingest.download(url).image.shape[:2] == (500, 400)


def test_reject_non_http():
    with pytest.raises(ingest.IngestError):
        ingest.download("ftp://x/a.png")


def test_file_from_url():
    assert ingest.file_from_url("file:///C:/Users/me/shirt%201.png") == "C:/Users/me/shirt 1.png"
    assert ingest.file_from_url("https://x/a.png") is None


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_mime_prefers_local_file(qapp, tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    p = tmp_path / "s.png"
    p.write_bytes(png_bytes())
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(p))])
    src = ingest.source_from_mime(md)
    assert src.kind == "file" and src.value.endswith("s.png")


def test_mime_browser_drag_uses_img_src(qapp):
    from PySide6.QtCore import QMimeData, QUrl
    md = QMimeData()
    md.setUrls([QUrl("https://shop.example/product/123")])
    md.setHtml('<a href="https://shop.example/product/123"><img src="https://cdn.example/shirt.jpg"></a>')
    src = ingest.source_from_mime(md)
    assert (src.kind, src.value) == ("url", "https://cdn.example/shirt.jpg")


def test_mime_image_data(qapp):
    from PySide6.QtCore import QMimeData
    from PySide6.QtGui import QColor, QImage
    q = QImage(320, 400, QImage.Format.Format_RGB32)
    q.fill(QColor(10, 20, 30))
    md = QMimeData()
    md.setImageData(q)
    src = ingest.source_from_mime(md)
    assert src.kind == "image"
    assert src.image.shape == (400, 320, 3)
    assert tuple(src.image[0, 0]) == (30, 20, 10)  # BGR


def test_mime_text_url_and_nothing(qapp):
    from PySide6.QtCore import QMimeData
    md = QMimeData()
    md.setText("  https://cdn.example/a.webp ")
    assert ingest.source_from_mime(md).value == "https://cdn.example/a.webp"
    md2 = QMimeData()
    md2.setText("hello")
    assert ingest.source_from_mime(md2) is None
