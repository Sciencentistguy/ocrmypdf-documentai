# Agent notes

`ocrmypdf-documentai` is an OCRmyPDF 17 OCR-engine plugin that sends page images to
Google Cloud Document AI. Its target is paperless-ngx, which calls OCRmyPDF
in-process and passes no plugin options, so all configuration is by environment
variable. See `README.md` for user-facing setup.

## Design

- **Why an OCRmyPDF plugin, not a paperless parser.** Paperless's own remote-OCR
  parser (`paperless/parsers/remote.py`) only supports Azure, because Azure returns
  a searchable PDF. Document AI returns text and boxes only, so hooking in at the
  OCRmyPDF engine level reuses OCRmyPDF's rasterising, PDF/A output, and text
  layer rendering, and paperless's skip/redo logic, unchanged.
- **Selection.** Registered under the `ocrmypdf` entry-point group. Setuptools
  plugins register after the built-in ones, and pluggy calls `firstresult` hooks
  in LIFO order, so `get_ocr_engine` here wins over Tesseract. It only claims
  `ocr_engine == "auto"` and only when `DOCUMENTAI_PROCESSOR` is set; otherwise
  it returns `None` and Tesseract is used.
- **Engine.** `DocumentAiOcrEngine` subclasses OCRmyPDF's `TesseractOcrEngine` so
  orientation, deskew, and language validation stay local (avoiding a second
  billed request per page). It implements only `generate_ocr()`, the OcrElement
  API used by the default fpdf2 renderer; `generate_hocr`/`generate_pdf` raise,
  and `check_options` rejects `--pdf-renderer sandwich`.
- **Conversion** (`convert.py`). Document AI gives flat per-page lists of
  paragraphs, lines, and tokens anchored to spans of `Document.text`. Children
  are nested into the parent whose span contains their start offset (bisect).
  Lines without a paragraph become their own paragraph. Boxes come from
  normalised vertices scaled to the image size (absolute vertices as a fallback),
  clamped to the page, and degenerate boxes are dropped. The sidecar text is
  `Document.text`, which paperless stores as content.
- **Transport.** The client uses REST, not gRPC, and is cached per PID, because
  OCRmyPDF forks worker processes and gRPC channels do not survive `fork()`.
  Transient errors are retried for up to three times `DOCUMENTAI_TIMEOUT`.
- **Deployment.** `Containerfile` extends the pinned paperless image and installs
  with the image's own `uv pip freeze` as constraints, so no paperless dependency
  changes version.

## Testing

Tests need Tesseract, Ghostscript, and Poppler; run them inside the paperless
image (command in `README.md`). On NixOS, PyPI wheels such as pikepdf fail to
load in a plain venv (missing `libstdc++`), which is another reason to use the
container. `tests/fakes.py` builds Document AI responses shaped like the real
API. `tests/test_pipeline.py` runs the full OCRmyPDF pipeline with paperless's
arguments and a stubbed `plugin.process_image`.

No test exercises the live API; there are no credentials in CI.
