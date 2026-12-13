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


SKEW = 3.0
# Lines as they sit on the straight page, in fractions of its size.
SKEWED_LINES = [
    [(f"Parcel{n}", (0.10, top, 0.40, top + 0.03)), (f"waiting{n}", (0.42, top, 0.80, top + 0.03))]
    for n, top in enumerate((0.20, 0.30, 0.40, 0.50))
]
BAR = (0.10, 0.70, 0.90, 0.72)


@pytest.fixture
def skewed_scan(tmp_path):
    """A page with a level black bar, scanned at an angle of SKEW degrees."""
    width, height = PAGE_PX
    image = Image.new("L", PAGE_PX, 255)
    l, t, r, b = BAR
    ImageDraw.Draw(image).rectangle((l * width, t * height, r * width, b * height), fill=0)
    image = image.rotate(SKEW, resample=Image.Resampling.BICUBIC, fillcolor=255)
    path = tmp_path / "skewed.pdf"
    image.save(path, resolution=DPI)
    return path


def bar_tilt(pdf, tmp_path):
    """Return how far the bar's top edge rises from its left end to its right, in pixels."""
    subprocess.run(
        ["pdftoppm", "-r", str(DPI), "-gray", "-singlefile", str(pdf), str(tmp_path / "page")],
        check=True,
    )
    with Image.open(tmp_path / "page.pgm") as page:
        width, height = page.size
        pixels = page.load()

        def top_of_bar(x):
            return next(y for y in range(height) if pixels[x, y] < 128)

        return top_of_bar(int(0.2 * width)) - top_of_bar(int(0.8 * width))


def test_deskew_uses_document_ai_once_per_page(enabled, monkeypatch, skewed_scan, tmp_path):
    calls = []

    def process(content, mime_type, config):
        with Image.open(BytesIO(content)) as image:
            width, height = image.size
        calls.append((width, height))
        lines = [
            [(word, (l * width, t * height, r * width, b * height)) for word, (l, t, r, b) in line]
            for line in SKEWED_LINES
        ]
        return make_document(lines, (width, height), skew=SKEW)

    monkeypatch.setattr(plugin, "process_image", process)
    output = tmp_path / "archive.pdf"

    ocrmypdf.ocr(
        skewed_scan,
        output,
        language="eng",
        output_type="pdfa",
        rotate_pages=True,
        rotate_pages_threshold=12.0,
        deskew=True,
        clean=shutil.which("unpaper") is not None,
        progress_bar=False,
        use_threads=True,
        jobs=1,
    )

    assert len(calls) == 1
    assert abs(bar_tilt(skewed_scan, tmp_path)) > 30
    assert abs(bar_tilt(output, tmp_path)) <= 2

    boxes = word_boxes(output)
    page_pt = (PAGE_PX[0] * 72 / DPI, PAGE_PX[1] * 72 / DPI)
    l, t, r, b = SKEWED_LINES[0][0][1]
    x_min, y_min, x_max, y_max = boxes["Parcel0"]
    assert x_min == pytest.approx(l * page_pt[0], abs=3)
    assert x_max == pytest.approx(r * page_pt[0], abs=3)
    assert y_min < b * page_pt[1] and y_max > t * page_pt[1]
