"""Fit a page image within Document AI's file size and resolution limits."""

from __future__ import annotations

import logging
import math
from io import BytesIO
from pathlib import Path

from PIL import Image

# Under OCRmyPDF's logger so hosts that configure it (e.g. paperless-ngx) show it.
log = logging.getLogger("ocrmypdf.documentai.encode")

# Online processing rejects raw documents larger than 40 MiB.
MAX_REQUEST_BYTES = 40 * 1024 * 1024
# It also rejects images over 40 megapixels, whatever their file size, with the
# same "Input Document too large" error.
MAX_PIXELS = 40_000_000
JPEG_QUALITY = 90
# Each further attempt shrinks the image by this factor in each dimension.
SHRINK = 0.8


def encode_page(
    path: Path, limit: int = MAX_REQUEST_BYTES, max_pixels: int = MAX_PIXELS
) -> tuple[bytes, str]:
    """Return the page image bytes and MIME type, re-encoded only if too large.

    Oversized pages (typically noisy 600 dpi colour scans saved as PNG) become a
    high-quality JPEG, shrunk to the resolution limit and then further only if
    needed. Document AI reports word
    positions relative to the page, so the sent resolution does not matter to
    the caller.
    """
    content = path.read_bytes()
    with Image.open(path) as image:
        original_size = image.size
        pixels = image.width * image.height
        if len(content) <= limit and pixels <= max_pixels:
            return content, Image.MIME[image.format]
        greyscale = image.mode in ("1", "L", "LA", "I", "I;16")
        page = image.convert("L" if greyscale else "RGB")

    if pixels > max_pixels:
        page = _shrink(page, math.sqrt(max_pixels / pixels))

    while True:
        buffer = BytesIO()
        page.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        if buffer.tell() <= limit:
            log.info(
                "Page image is %dx%d (%.1f megapixels, %.1f MB), over Document AI's "
                "limit of %.0f megapixels or %.0f MB; "
                "sending a %dx%d JPEG (%.1f MB) instead",
                *original_size,
                pixels / 1e6,
                len(content) / 1e6,
                max_pixels / 1e6,
                limit / 1e6,
                *page.size,
                buffer.tell() / 1e6,
            )
            return buffer.getvalue(), "image/jpeg"
        page = _shrink(page, SHRINK)


def _shrink(image: Image.Image, factor: float) -> Image.Image:
    width, height = image.size
    return image.resize(
        (max(1, int(width * factor)), max(1, int(height * factor))),
        Image.Resampling.LANCZOS,
    )
