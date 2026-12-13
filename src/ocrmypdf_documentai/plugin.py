"""OCRmyPDF plugin that replaces Tesseract text recognition with Google Document AI.

Page orientation and language validation are inherited from the Tesseract
engine: they run locally and are cheap. Deskew uses Document AI's line boxes,
which are far more reliable than Tesseract's estimate on mixed layouts, and the
same response is reused for recognition so each page is still billed once.

The plugin is inert unless ``DOCUMENTAI_PROCESSOR`` is set, so installing it
never changes OCRmyPDF's behaviour on its own.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from google.api_core import exceptions as gexc
from google.api_core.client_options import ClientOptions
from google.api_core.retry import Retry, if_exception_type
from google.cloud import documentai
from google.protobuf.field_mask_pb2 import FieldMask
from ocrmypdf import hookimpl
from ocrmypdf.builtin_plugins.tesseract_ocr import TesseractOcrEngine
from ocrmypdf.exceptions import BadArgsError
from PIL import Image

from ocrmypdf_documentai import __version__
from ocrmypdf_documentai.config import Config
from ocrmypdf_documentai.convert import PageGeometry, document_to_ocr_tree
from ocrmypdf_documentai.deskew import rotate_layouts, skew_angle
from ocrmypdf_documentai.encode import encode_page

if TYPE_CHECKING:
    from ocrmypdf._options import OcrOptions
    from ocrmypdf.models.ocr_element import OcrElement

# Under OCRmyPDF's logger so hosts that configure it (e.g. paperless-ngx) show it.
log = logging.getLogger("ocrmypdf.documentai")

_DEFAULT_DPI = 300.0

# Without a mask the response echoes the page image back, which for a 600 dpi
# scan is tens of megabytes of download per page.
_RESPONSE_FIELDS = FieldMask(
    paths=[
        "text",
        "pages.page_number",
        "pages.dimension",
        "pages.paragraphs",
        "pages.lines",
        "pages.tokens",
    ]
)

_TRANSIENT_ERRORS = if_exception_type(
    gexc.DeadlineExceeded,
    gexc.InternalServerError,
    gexc.ResourceExhausted,
    gexc.ServiceUnavailable,
)


@cache
def load_config() -> Config | None:
    return Config.from_env()


@cache
def _client(api_endpoint: str, pid: int) -> documentai.DocumentProcessorServiceClient:
    """Return a client for this process.

    Keyed on the PID because OCRmyPDF forks workers, and the REST transport is
    used because gRPC channels do not survive ``fork()``.
    """
    return documentai.DocumentProcessorServiceClient(
        client_options=ClientOptions(api_endpoint=api_endpoint),
        transport="rest",
    )


def process_image(content: bytes, mime_type: str, config: Config) -> documentai.Document:
    client = _client(config.api_endpoint, os.getpid())
    request = documentai.ProcessRequest(
        name=config.processor,
        raw_document=documentai.RawDocument(content=content, mime_type=mime_type),
        skip_human_review=True,
        field_mask=_RESPONSE_FIELDS,
    )
    retry = Retry(predicate=_TRANSIENT_ERRORS, timeout=config.timeout * 3)
    return client.process_document(
        request=request, timeout=config.timeout, retry=retry
    ).document


# OCRmyPDF names each page's work files with a zero-padded one-based prefix.
_PAGE_FILE = re.compile(r"^(?P<page>\d+)_")


@dataclass
class _Measured:
    """A response obtained while deskewing, awaiting reuse for recognition."""

    image: Path
    document: documentai.Document
    size: tuple[int, int]
    angle: float


# Keyed by (work folder, zero-based page). A page's deskew and recognition run
# in the same worker, so a process-local cache suffices.
_measured: dict[tuple[Path, int], _Measured] = {}
_measured_lock = threading.Lock()


def _page_key(image: Path) -> tuple[Path, int] | None:
    match = _PAGE_FILE.match(image.name)
    return (image.parent, int(match["page"]) - 1) if match else None


def _recognise(image: Path, config: Config) -> documentai.Document:
    content, mime_type = encode_page(image)
    return process_image(content, mime_type, config)


def _config() -> Config:
    config = load_config()
    if config is None:
        raise RuntimeError("Document AI engine selected without configuration")
    return config


class DocumentAiOcrEngine(TesseractOcrEngine):
    @staticmethod
    def version() -> str:
        return __version__

    @staticmethod
    def creator_tag(options: OcrOptions) -> str:
        return f"Google Document AI (ocrmypdf-documentai {__version__})"

    def __str__(self) -> str:
        return "Google Document AI"

    @staticmethod
    def supports_generate_ocr() -> bool:
        return True

    @staticmethod
    def get_deskew(input_file: Path, options: OcrOptions) -> float:
        """Measure skew from Document AI's line boxes, keeping the response.

        OCRmyPDF may ask twice for the same image (for the visible and the OCR
        image), so the measurement is cached per page and image.
        """
        key = _page_key(Path(input_file))
        with _measured_lock:
            cached = _measured.get(key) if key else None
        if cached is not None and cached.image == Path(input_file):
            return cached.angle

        with Image.open(input_file) as image:
            size = image.size
        log.debug("Sending %s (%dx%d px) to Document AI for deskew", input_file, *size)
        document = _recognise(Path(input_file), _config())
        angle = skew_angle(document, size)
        log.info("Document AI deskew angle: %.2f°", angle)
        if key is not None:
            with _measured_lock:
                _measured[key] = _Measured(Path(input_file), document, size, angle)
        return angle

    @staticmethod
    def generate_ocr(
        input_file: Path,
        options: OcrOptions,
        page_number: int = 0,
    ) -> tuple[OcrElement, str]:
        with Image.open(input_file) as image:
            width, height = image.size
            dpi = image.info.get("dpi", (_DEFAULT_DPI,))[0] or _DEFAULT_DPI

        with _measured_lock:
            measured = _measured.pop((Path(input_file).parent, page_number), None)
        if measured is not None:
            # The OCR image is the measured image rotated by the deskew angle
            # (then perhaps cleaned or downsampled, which keeps its geometry).
            document = measured.document
            if measured.angle:
                rotate_layouts(document, measured.angle, measured.size)
        else:
            log.debug(
                "Sending page %d (%dx%d px) to Document AI", page_number + 1, width, height
            )
            document = _recognise(Path(input_file), _config())
        return document_to_ocr_tree(
            document,
            PageGeometry(width=width, height=height, dpi=float(dpi)),
            page_number,
        )

    @staticmethod
    def generate_hocr(input_file, output_hocr, output_text, options) -> None:
        raise NotImplementedError("Document AI engine only supports generate_ocr()")

    @staticmethod
    def generate_pdf(input_file, output_pdf, output_text, options) -> None:
        raise NotImplementedError(
            "Document AI engine cannot use the sandwich renderer; use fpdf2"
        )


def _selected(options: OcrOptions | None) -> bool:
    if options is not None and getattr(options, "ocr_engine", "auto") != "auto":
        return False
    return load_config() is not None


@hookimpl
def check_options(options: OcrOptions) -> None:
    if _selected(options) and options.pdf_renderer == "sandwich":
        raise BadArgsError(
            "Document AI engine needs --pdf-renderer auto or fpdf2, not sandwich"
        )


@hookimpl
def get_ocr_engine(options: OcrOptions | None) -> DocumentAiOcrEngine | None:
    return DocumentAiOcrEngine() if _selected(options) else None
