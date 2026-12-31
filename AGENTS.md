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
  orientation and language validation stay local. It implements only
  `generate_ocr()`, the OcrElement API used by the default fpdf2 renderer;
  `generate_hocr`/`generate_pdf` raise, and `check_options` rejects
  `--pdf-renderer sandwich`.
- **Deskew** (`deskew.py`). Tesseract's `--psm 2` skew estimate tilted straight
  scans by about 1° (a Royal Mail card with reversed-out text, a QR code, and
  handwriting), so `get_deskew` sends the page to Document AI and takes the
  median slope of the top and bottom edges of lines at least `MIN_ASPECT` times
  longer than they are tall, weighted by squared length. On a passport scan,
  Document AI returned 14 of 52 lines as exactly level boxes, and the unweighted
  median was 0.14° where the longest lines had 0.35° to 0.62°. Weighting by
  length gave 0.20° and by squared length 0.42°. Lines steeper than
  `DOCUMENTAI_DESKEW_MAX_ANGLE` (5°) are left out before the median is taken,
  because some pages have long lines printed at an angle. The correction can
  therefore never exceed that limit. Below `DOCUMENTAI_DESKEW_MIN_ANGLE` (0.2°) or with fewer than
  `MIN_LINES` lines it returns 0, so straight pages are not resampled. The
  response is cached per (work folder, page), keyed from OCRmyPDF's `000001_`
  file prefix, and `generate_ocr` pops it and rotates its boxes as
  `Image.rotate` rotated the pixels, so each page is still billed once.
  OCRmyPDF calls `get_deskew` twice on the same image when `clean` differs from
  `clean_final` (paperless's default), hence the cache also answers repeat
  calls. A page's deskew and OCR run in the same worker, so a process-local
  cache suffices. The recognised image is the uncleaned raster, not the
  unpaper-cleaned one; Document AI does not need the cleaning.
- **Conversion** (`convert.py`). Document AI gives flat per-page lists of
  paragraphs, lines, and tokens anchored to spans of `Document.text`. Children
  are nested into the parent whose span contains their start offset (bisect).
  Lines without a paragraph become their own paragraph. Boxes come from
  normalised vertices scaled to the image size (absolute vertices as a fallback),
  clamped to the page, and degenerate boxes are dropped. The sidecar text is
  `Document.text`, which paperless stores as content.
- **Text layer quality** (verified with poppler, pdf.js, and pypdf on real scans).
  Tokens with no detected break (`ID` `:`) are merged into one word. Paragraphs
  stay in Document AI's reading order (text offset); sorting by position
  scrambled table rows whose cells differ in height by sub-pixel amounts, and
  pdf.js then joined them without spaces. Neighbouring word boxes are trimmed to
  leave a gap of `WORD_GAP` (0.15) of the line height, capped at `MAX_TRIM` of a
  word's width, because poppler and pdf.js find word breaks from gaps, not from
  the space characters OCRmyPDF writes. 0.15 was the smallest value that fixed
  every case in testing.
- **Transport.** The client uses REST, not gRPC, and is cached per PID, because
  OCRmyPDF forks worker processes and gRPC channels do not survive `fork()`.
  Requests set a field mask; otherwise the response includes the page image
  (48 MB for a 600 dpi A4 colour scan, against 410 KB with the mask).
  Transient errors are retried for up to three times `DOCUMENTAI_TIMEOUT`.
- **Request size** (`encode.py`). Document AI rejects raw documents over 40 MiB
  and, separately, images over 40 megapixels (a 5960x8428 page failed as a 10 MB
  JPEG); both give "Input Document too large". Pages over the pixel limit are
  scaled to just under it. On file size,
  a 600 dpi colour certificate with a security background rendered to a 60 MB
  PNG. Oversized pages are re-encoded as JPEG and shrunk by `SHRINK` until they
  fit. Normalised vertices are unaffected; absolute vertices are scaled by the
  `pages.dimension` Document AI reports for the image it received.
- **Logging.** Everything logs under `ocrmypdf.documentai` so paperless shows
  it. Every decision or measurement is logged at INFO with a `Page N:` prefix:
  the engine and settings (once per run, from `check_options`), each request
  (image size, type, and bytes, and why it was sent), each response (latency,
  characters, paragraphs, lines, tokens, mean token confidence and how many fall
  below `LOW_CONFIDENCE`, detected languages), the deskew angle with its reasons
  (`Skew.__str__`), reuse of the deskew response, and the text layer's size.
  Retries log a warning. `pages.detected_languages` is in the field mask only
  for this.
- **Deployment.** `Containerfile` extends the paperless image (`PAPERLESS_VERSION`, built by Compose from the Git URL; see `README.md`) and installs
  with the image's own `uv pip freeze` as constraints, so no paperless dependency
  changes version.

## Testing

Tests need Tesseract, Ghostscript, and Poppler; run them inside the paperless
image with `scripts/test.sh`. On NixOS, PyPI wheels such as pikepdf fail to
load in a plain venv (missing `libstdc++`), which is another reason to use the
container. `tests/fakes.py` builds Document AI responses shaped like the real
API. `tests/test_pipeline.py` runs the full OCRmyPDF pipeline with paperless's
arguments and a stubbed `plugin.process_image`.

No test exercises the live API; there are no credentials in CI.
