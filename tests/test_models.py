import httpx

from app.core import models, paths


def test_missing_and_ensure_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("VTO_DATA_DIR", str(tmp_path))
    paths.init()
    assert set(models.missing()) == set(models.MODELS)
    payload = b"x" * 200_000

    def fake_stream(method, url, **kw):
        return httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})
        )).stream(method, url)

    monkeypatch.setattr(models.httpx, "stream", fake_stream)
    seen = []
    out = models.ensure(progress=lambda n, a, b: seen.append((n, a, b)))
    assert models.missing() == []
    assert all(p.stat().st_size == len(payload) for p in out)
    assert seen[-1][1] == seen[-1][2] == len(payload)
    assert not list(paths.mediapipe_dir().glob("*.part"))
