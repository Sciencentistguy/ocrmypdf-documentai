"""Fit a page image within Document AI's request size limit."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

from PIL import Image

# Under OCRmyPDF's logger so hosts that configure it (e.g. paperless-ngx) show it.
log = logging.getLogger("ocrmypdf.documentai.encode")

# Online processing rejects raw documents larger than 40 MiB.
MAX_REQUEST_BYTES = 40 * 1024 * 1024
JPEG_QUALITY = 90
# Each further attempt shrinks the image by this factor in each dimension.
SHRINK = 0.8


def encode_page(path: Path, limit: int = MAX_REQUEST_BYTES) -> tuple[bytes, str]:
    """Return the page image bytes and MIME type, re-encoded only if too large.

    Oversized pages (typically noisy 600 dpi colour scans saved as PNG) become a
    high-quality JPEG, shrunk further only if needed. Document AI reports word
    positions relative to the page, so the sent resolution does not matter to
    the caller.
    """
    content = path.read_bytes()
    with Image.open(path) as image:
        if len(content) <= limit:
            return content, Image.MIME[image.format]
        greyscale = image.mode in ("1", "L", "LA", "I", "I;16")
        page = image.convert("L" if greyscale else "RGB")

    while True:
        buffer = BytesIO()
        page.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        if buffer.tell() <= limit:
            log.info(
                "Page image is %.1f MB, over Document AI's %.0f MB limit; "
                "sending a %dx%d JPEG (%.1f MB) instead",
                len(content) / 1e6,
                limit / 1e6,
                *page.size,
                buffer.tell() / 1e6,
            )
            return buffer.getvalue(), "image/jpeg"
        width, height = page.size
        page = page.resize(
            (max(1, round(width * SHRINK)), max(1, round(height * SHRINK))),
            Image.Resampling.LANCZOS,
        )
