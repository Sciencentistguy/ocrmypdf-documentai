import pytest

from ocrmypdf_documentai.config import Config, ConfigError

PROCESSOR = "projects/my-project/locations/eu/processors/abc123"


def test_disabled_without_processor():
    assert Config.from_env({}) is None
    assert Config.from_env({"DOCUMENTAI_PROCESSOR": "  "}) is None


def test_parses_location_and_endpoint():
    config = Config.from_env({"DOCUMENTAI_PROCESSOR": PROCESSOR})
    assert config.location == "eu"
    assert config.api_endpoint == "eu-documentai.googleapis.com"
    assert config.timeout == 120.0


def test_accepts_processor_version():
    processor = f"{PROCESSOR}/processorVersions/pretrained-ocr-v2.1-2024-08-07"
    assert Config.from_env({"DOCUMENTAI_PROCESSOR": processor}).processor == processor


def test_timeout_override():
    env = {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_TIMEOUT": "30"}
    assert Config.from_env(env).timeout == 30.0


def test_deskew_limits():
    config = Config.from_env({"DOCUMENTAI_PROCESSOR": PROCESSOR})
    assert (config.deskew_min_angle, config.deskew_max_angle) == (0.2, 5.0)
    env = {
        "DOCUMENTAI_PROCESSOR": PROCESSOR,
        "DOCUMENTAI_DESKEW_MIN_ANGLE": "0.1",
        "DOCUMENTAI_DESKEW_MAX_ANGLE": "2",
    }
    config = Config.from_env(env)
    assert (config.deskew_min_angle, config.deskew_max_angle) == (0.1, 2.0)


@pytest.mark.parametrize(
    "env",
    [
        {"DOCUMENTAI_PROCESSOR": "abc123"},
        {"DOCUMENTAI_PROCESSOR": "projects/p/processors/abc"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_TIMEOUT": "soon"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_TIMEOUT": "0"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_DESKEW_MAX_ANGLE": "steep"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_DESKEW_MAX_ANGLE": "nan"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_DESKEW_MAX_ANGLE": "0.1"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_DESKEW_MAX_ANGLE": "90"},
        {"DOCUMENTAI_PROCESSOR": PROCESSOR, "DOCUMENTAI_DESKEW_MIN_ANGLE": "-1"},
    ],
)
def test_rejects_invalid_configuration(env):
    with pytest.raises(ConfigError):
        Config.from_env(env)
