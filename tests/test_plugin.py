from types import SimpleNamespace

import pytest
from ocrmypdf._plugin_manager import get_plugin_manager
from ocrmypdf.exceptions import BadArgsError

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
