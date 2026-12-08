from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

PROCESSOR_ENV = "DOCUMENTAI_PROCESSOR"
TIMEOUT_ENV = "DOCUMENTAI_TIMEOUT"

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

        timeout_text = env.get(TIMEOUT_ENV, "").strip()
        try:
            timeout = float(timeout_text) if timeout_text else cls.timeout
        except ValueError:
            raise ConfigError(
                f"{TIMEOUT_ENV} must be a number of seconds, got {timeout_text!r}"
            ) from None
        if timeout <= 0:
            raise ConfigError(f"{TIMEOUT_ENV} must be positive, got {timeout}")

        return cls(processor=processor, location=match["location"], timeout=timeout)
