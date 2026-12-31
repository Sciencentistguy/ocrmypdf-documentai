from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

PROCESSOR_ENV = "DOCUMENTAI_PROCESSOR"
TIMEOUT_ENV = "DOCUMENTAI_TIMEOUT"
DESKEW_MIN_ENV = "DOCUMENTAI_DESKEW_MIN_ANGLE"
DESKEW_MAX_ENV = "DOCUMENTAI_DESKEW_MAX_ANGLE"

_PROCESSOR_PATTERN = re.compile(
    r"^projects/[^/]+/locations/(?P<location>[^/]+)/processors/[^/]+"
    r"(?:/processorVersions/[^/]+)?$"
)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    processor: str
    location: str
    timeout: float = 120.0
    deskew_min_angle: float = 0.2
    """Skews below this many degrees are left alone, as rotating blurs the image."""
    deskew_max_angle: float = 5.0
    """Lines steeper than this many degrees are not used to measure skew."""

    @property
    def api_endpoint(self) -> str:
        return f"{self.location}-documentai.googleapis.com"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Config | None:
        """Read configuration, returning None when the plugin is not enabled."""
        processor = env.get(PROCESSOR_ENV, "").strip()
        if not processor:
            return None

        match = _PROCESSOR_PATTERN.fullmatch(processor)
        if match is None:
            raise ConfigError(
                f"{PROCESSOR_ENV} must look like "
                "projects/<project>/locations/<location>/processors/<id>"
                f"[/processorVersions/<version>], got {processor!r}"
            )

        timeout = _number(env, TIMEOUT_ENV, cls.timeout, "seconds")
        if timeout <= 0:
            raise ConfigError(f"{TIMEOUT_ENV} must be positive, got {timeout}")

        min_angle = _number(env, DESKEW_MIN_ENV, cls.deskew_min_angle, "degrees")
        max_angle = _number(env, DESKEW_MAX_ENV, cls.deskew_max_angle, "degrees")
        if not 0 <= min_angle < max_angle <= 45:
            raise ConfigError(
                f"{DESKEW_MIN_ENV} must be at least 0 and less than {DESKEW_MAX_ENV}, "
                f"which must be at most 45, got {min_angle:g} and {max_angle:g}"
            )

        return cls(
            processor=processor,
            location=match["location"],
            timeout=timeout,
            deskew_min_angle=min_angle,
            deskew_max_angle=max_angle,
        )


def _number(env: Mapping[str, str], name: str, default: float, unit: str) -> float:
    text = env.get(name, "").strip()
    try:
        return float(text) if text else default
    except ValueError:
        raise ConfigError(f"{name} must be a number of {unit}, got {text!r}") from None
