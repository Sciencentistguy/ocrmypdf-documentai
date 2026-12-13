from types import SimpleNamespace

import pytest
from ocrmypdf._plugin_manager import get_plugin_manager
from ocrmypdf.exceptions import BadArgsError
from PIL import Image

from fakes import make_document
from ocrmypdf_documentai import plugin

PROCESSOR = "projects/p/locations/eu/processors/abc"


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("DOCUMENTAI_PROCESSOR", PROCESSOR)
    plugin.load_config.cache_clear()
    yield
    plugin.load_config.cache_clear()


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.delenv("DOCUMENTAI_PROCESSOR", raising=False)
    plugin.load_config.cache_clear()
    yield
    plugin.load_config.cache_clear()


def options(**overrides):
    return SimpleNamespace(**({"ocr_engine": "auto", "pdf_renderer": "auto"} | overrides))


def test_entry_point_takes_precedence_over_tesseract(enabled):
    engine = get_plugin_manager().get_ocr_engine(options=options())
    assert isinstance(engine, plugin.DocumentAiOcrEngine)
    assert engine.supports_generate_ocr()


def test_inert_without_configuration(disabled):
    engine = get_plugin_manager().get_ocr_engine(options=options())
    assert not isinstance(engine, plugin.DocumentAiOcrEngine)


def test_explicit_engine_choice_is_respected(enabled):
    engine = get_plugin_manager().get_ocr_engine(options=options(ocr_engine="tesseract"))
    assert not isinstance(engine, plugin.DocumentAiOcrEngine)


def test_sandwich_renderer_is_rejected(enabled):
    with pytest.raises(BadArgsError):
        plugin.check_options(options(pdf_renderer="sandwich"))


def test_sandwich_renderer_is_fine_when_disabled(disabled):
    plugin.check_options(options(pdf_renderer="sandwich"))


@pytest.fixture
def recorded(enabled, monkeypatch):
    """Stub Document AI with a page skewed by 2°, recording each request."""
    calls = []

    def process(content, mime_type, config):
        calls.append(mime_type)
        return make_document(LINES, SIZE, skew=2.0)

    monkeypatch.setattr(plugin, "process_image", process)
    return calls


SIZE = (1200, 1600)
LINES = [
    [("First", (100, 100 + 100 * i, 400, 140 + 100 * i)), ("line", (420, 100 + 100 * i, 700, 140 + 100 * i))]
    for i in range(4)
]


def page_image(folder, name):
    path = folder / name
    Image.new("L", SIZE, 255).save(path)
    return path


def test_deskew_and_recognition_share_one_request(recorded, tmp_path):
    raster = page_image(tmp_path, "000002_rasterize.png")
    ocr = page_image(tmp_path, "000002_ocr.png")
    engine = plugin.DocumentAiOcrEngine()

    assert engine.get_deskew(raster, options()) == pytest.approx(-2.0, abs=0.01)
    assert engine.get_deskew(raster, options()) == pytest.approx(-2.0, abs=0.01)
    page, text = engine.generate_ocr(ocr, options(), page_number=1)

    assert len(recorded) == 1
    assert text.startswith("First line")
    first = page.words[0].bbox
    assert (first.left, first.top, first.right, first.bottom) == pytest.approx(
        (100, 100, 400, 140), abs=1.0
    )


def test_recognition_without_deskew_sends_the_page(recorded, tmp_path):
    ocr = page_image(tmp_path, "000001_ocr.png")
    plugin.DocumentAiOcrEngine().generate_ocr(ocr, options(), page_number=0)
    assert len(recorded) == 1


def test_measurements_are_not_reused_across_pages(recorded, tmp_path):
    engine = plugin.DocumentAiOcrEngine()
    engine.get_deskew(page_image(tmp_path, "000001_rasterize.png"), options())
    engine.generate_ocr(page_image(tmp_path, "000002_ocr.png"), options(), page_number=1)
    assert len(recorded) == 2
