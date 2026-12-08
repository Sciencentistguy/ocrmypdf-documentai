"""Run the real OCRmyPDF pipeline with a stubbed Document AI backend."""

import re
import shutil
import subprocess
from io import BytesIO

import ocrmypdf
import pikepdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from fakes import make_document
from ocrmypdf_documentai import plugin

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not all(shutil.which(tool) for tool in ("tesseract", "gs", "pdftotext")),
        reason="needs tesseract, ghostscript, and poppler",
    ),
]

DPI = 200
PAGE_PX = (1700, 2200)  # US Letter at 200 dpi
# Text Tesseract would never produce from the drawn image, proving where it came from.
FAKE_WORDS = [("Recognised", (0.10, 0.10, 0.30, 0.13)), ("remotely", (0.32, 0.10, 0.48, 0.13))]


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("DOCUMENTAI_PROCESSOR", "projects/p/locations/eu/processors/abc")
    plugin.load_config.cache_clear()
    yield
    plugin.load_config.cache_clear()


@pytest.fixture
def scan(tmp_path):
    image = Image.new("L", PAGE_PX, 255)
    ImageDraw.Draw(image).text(
        (170, 220), "Scanned page", fill=0, font=ImageFont.load_default(size=70)
    )
    path = tmp_path / "scan.pdf"
    image.save(path, resolution=DPI)
    return path


def fake_process_image(calls):
    def process(content, mime_type, config):
        with Image.open(BytesIO(content)) as image:
            width, height = image.size
        calls.append((mime_type, width, height))
        lines = [
            [
                (word, (l * width, t * height, r * width, b * height))
                for word, (l, t, r, b) in FAKE_WORDS
            ]
        ]
        return make_document(lines, (width, height))

    return process


def word_boxes(pdf):
    html = subprocess.run(
        ["pdftotext", "-bbox", str(pdf), "-"], check=True, capture_output=True, text=True
    ).stdout
    pattern = r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]+)</word>'
    return {m[4]: tuple(map(float, m[:4])) for m in re.findall(pattern, html)}


def test_paperless_style_run_uses_document_ai(enabled, monkeypatch, scan, tmp_path):
    calls = []
    monkeypatch.setattr(plugin, "process_image", fake_process_image(calls))
    output = tmp_path / "archive.pdf"
    sidecar = tmp_path / "sidecar.txt"

    # Mirrors the arguments paperless-ngx passes for a scanned document.
    ocrmypdf.ocr(
        scan,
        output,
        language="eng",
        output_type="pdfa",
        rotate_pages=True,
        rotate_pages_threshold=12.0,
        deskew=True,
        sidecar=sidecar,
        progress_bar=False,
        use_threads=True,
        jobs=1,
    )

    assert len(calls) == 1
    assert "Recognised remotely" in sidecar.read_text()

    boxes = word_boxes(output)
    page_pt = (PAGE_PX[0] * 72 / DPI, PAGE_PX[1] * 72 / DPI)
    for word, (l, t, r, b) in FAKE_WORDS:
        x_min, y_min, x_max, y_max = boxes[word]
        assert x_min == pytest.approx(l * page_pt[0], abs=6)
        assert x_max == pytest.approx(r * page_pt[0], abs=6)
        assert y_min < b * page_pt[1] and y_max > t * page_pt[1]
    assert "Scanned" not in boxes

    with pikepdf.open(output) as pdf:
        assert "Google Document AI" in str(pdf.open_metadata()["xmp:CreatorTool"])
