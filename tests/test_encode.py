import os
from io import BytesIO

import pytest
from PIL import Image

from ocrmypdf_documentai.encode import MAX_PIXELS, MAX_REQUEST_BYTES, encode_page


def noisy_png(path, size=(800, 1000), mode="RGB"):
    channels = len(mode)
    image = Image.frombytes(mode, size, os.urandom(size[0] * size[1] * channels))
    image.save(path, format="PNG", dpi=(600, 600))
    return path.stat().st_size


def test_small_page_is_sent_unchanged(tmp_path):
    path = tmp_path / "page.png"
    noisy_png(path, size=(50, 50))
    content, mime_type = encode_page(path)
    assert mime_type == "image/png"
    assert content == path.read_bytes()


def test_oversized_page_becomes_jpeg_under_the_limit(tmp_path):
    path = tmp_path / "page.png"
    png_size = noisy_png(path)
    limit = png_size // 3
    content, mime_type = encode_page(path, limit=limit)
    assert mime_type == "image/jpeg"
    assert len(content) <= limit
    with Image.open(BytesIO(content)) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"


def test_page_is_shrunk_when_jpeg_alone_is_not_enough(tmp_path):
    path = tmp_path / "page.png"
    noisy_png(path)
    limit = 60_000
    content, _ = encode_page(path, limit=limit)
    assert len(content) <= limit
    with Image.open(BytesIO(content)) as image:
        assert image.width < 800
        assert image.width / image.height == pytest.approx(0.8, abs=0.01)


def test_greyscale_stays_greyscale(tmp_path):
    path = tmp_path / "page.png"
    png_size = noisy_png(path, mode="L")
    content, _ = encode_page(path, limit=png_size // 2)
    with Image.open(BytesIO(content)) as image:
        assert image.mode == "L"


def test_reencoding_is_logged_under_ocrmypdf(tmp_path, caplog):
    path = tmp_path / "page.png"
    png_size = noisy_png(path)
    with caplog.at_level("INFO", logger="ocrmypdf"):
        encode_page(path, limit=png_size // 3)
    assert any(
        r.name.startswith("ocrmypdf.") and "JPEG" in r.getMessage() for r in caplog.records
    )


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_page_over_the_pixel_limit_is_shrunk_despite_small_file(tmp_path, mode):
    path = tmp_path / "page.png"
    Image.new(mode, (5960, 8428), "white").save(path)
    assert path.stat().st_size < MAX_REQUEST_BYTES
    content, mime_type = encode_page(path)
    assert mime_type == "image/jpeg"
    with Image.open(BytesIO(content)) as image:
        assert 0.99 * MAX_PIXELS < image.width * image.height <= MAX_PIXELS
        assert image.width / image.height == pytest.approx(5960 / 8428, abs=0.001)
