# ocrmypdf-documentai

An [OCRmyPDF](https://ocrmypdf.readthedocs.io/) OCR engine plugin that sends page
images to [Google Cloud Document AI](https://cloud.google.com/document-ai) instead
of Tesseract. It is built for [paperless-ngx](https://docs.paperless-ngx.com/), but
works with any OCRmyPDF 17 install.

## How it works

OCRmyPDF loads plugins from the `ocrmypdf` entry-point group, and a plugin's
`get_ocr_engine` hook is consulted before the built-in Tesseract one. When
`DOCUMENTAI_PROCESSOR` is set, this plugin claims the default (`auto`) engine:

1. OCRmyPDF rasterises each page that needs OCR, as usual.
2. Page orientation is measured by local Tesseract (inherited from OCRmyPDF's
   Tesseract engine).
3. The page image is sent to a Document AI OCR processor. With `--deskew`
   (paperless's default), this happens before deskewing: the skew is measured
   from the slope of the recognised lines, which is far more reliable than
   Tesseract's estimate on pages with logos, reversed-out text, or handwriting.
   The response is then reused for the straightened image, so each page is
   still one billed request.
4. The paragraphs, lines, and words in the response become an OCRmyPDF
   `OcrElement` tree. OCRmyPDF's fpdf2 renderer turns that tree into an
   invisible text layer, and Document AI's reading-order text becomes the
   sidecar text that paperless stores as the document's content.

Without `DOCUMENTAI_PROCESSOR` the plugin does nothing, so installing it is
harmless.

## Google Cloud setup

You need a Google Cloud project with billing enabled. At the time of writing,
the Enterprise Document OCR processor's first 1,000 pages are free, then it
costs US$1.50 per 1,000 pages (US$0.60 per 1,000 beyond 5 million). Each page
OCRmyPDF sends counts as one page. Check the
[pricing page](https://cloud.google.com/document-ai/pricing) for current rates.

```sh
PROJECT=my-project
LOCATION=eu   # or us; keeps processing and storage in that region

gcloud services enable documentai.googleapis.com --project "$PROJECT"

# A processor of type OCR_PROCESSOR ("Document OCR" in the console).
curl -X POST \
  -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H "Content-Type: application/json" \
  -d '{"type": "OCR_PROCESSOR", "displayName": "paperless"}' \
  "https://$LOCATION-documentai.googleapis.com/v1/projects/$PROJECT/locations/$LOCATION/processors"
# Note the "name" in the response: projects/<number>/locations/eu/processors/<id>

gcloud iam service-accounts create paperless-ocr --project "$PROJECT"
gcloud projects add-iam-policy-binding "$PROJECT" \
  --member "serviceAccount:paperless-ocr@$PROJECT.iam.gserviceaccount.com" \
  --role roles/documentai.apiUser
gcloud iam service-accounts keys create documentai-key.json \
  --iam-account "paperless-ocr@$PROJECT.iam.gserviceaccount.com"
```

`roles/documentai.apiUser` can only call processors, not manage them, so the
key cannot be used to create resources in your project.

## Configuration

| Variable | Required | Meaning |
| --- | --- | --- |
| `DOCUMENTAI_PROCESSOR` | yes | Processor resource name, `projects/<project>/locations/<location>/processors/<id>`, optionally followed by `/processorVersions/<version>`. The regional endpoint is derived from the location. |
| `GOOGLE_APPLICATION_CREDENTIALS` | usually | Path to the service account key. Any other [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials) source also works. |
| `DOCUMENTAI_TIMEOUT` | no | Seconds per request (default `120`). Transient errors (rate limits, 5xx, deadline) are retried for up to three times this long. |
| `DOCUMENTAI_DESKEW_MAX_ANGLE` | no | The largest skew to correct, in degrees (default `5`, at most `45`). Lines steeper than this are taken to be printed at an angle and are not used to measure the skew. A page skewed by more than this is left alone. |
| `DOCUMENTAI_DESKEW_MIN_ANGLE` | no | The smallest skew to correct, in degrees (default `0.2`). Rotating blurs the image slightly. |

Document AI detects languages itself. `PAPERLESS_OCR_LANGUAGE` is still checked
against the installed Tesseract languages, because Tesseract measures page
orientation.

## Deploying with paperless-ngx (Docker Compose)

Let Compose build the paperless image with the plugin added, straight from this
repository. The build is constrained to the versions already in the paperless
image, so none of paperless's dependencies change. In `docker-compose.yml`:

```yaml
  webserver:
    image: paperless-ngx-documentai:latest
    build:
      context: https://github.com/Sciencentistguy/ocrmypdf-documentai.git#master
      dockerfile: Containerfile
      pull: true                # rebuild on the newest paperless image
      args:
        PAPERLESS_VERSION: latest   # or pin, e.g. 3.5.1
    volumes:
      # ...existing volumes...
      - ./documentai-key.json:/usr/src/paperless/documentai-key.json:ro
    environment:
      # ...existing settings...
      DOCUMENTAI_PROCESSOR: projects/123456789/locations/eu/processors/abcdef0123456789
      GOOGLE_APPLICATION_CREDENTIALS: /usr/src/paperless/documentai-key.json
```

The key file must be readable by the paperless user (`USERMAP_UID`, 1000 by
default). The Docker host needs `git` to build from a Git URL.

To update paperless and the plugin:

```sh
docker compose pull --ignore-buildable && docker compose build && docker compose up -d
```

`docker compose pull` on its own fails, because the built image is not in any
registry. Avoid running `docker compose down` first: if the build fails (for
example, a paperless release with an OCRmyPDF version the plugin does not yet
support), the running container is left untouched.

With Podman, building by hand needs `--format docker`; the default OCI format
drops the paperless image's `HEALTHCHECK`.

To check it is active, consume a scanned document, download its archived
version, and check that the PDF's Creator metadata ends in
`Google Document AI (ocrmypdf-documentai …)`.

### Reprocessing existing documents

New documents use Document AI automatically. To redo OCR on documents already
in paperless, select them and use *Reprocess* in the web UI, or:

```sh
docker compose exec webserver document_archiver --overwrite
```

Every reprocessed page is a billed request.

## Limitations

- Only OCRmyPDF's default `fpdf2` renderer is supported; `--pdf-renderer sandwich`
  is rejected.
- Lines that Document AI reports as rotated on an otherwise upright page (such as
  sideways margin text) are placed using their axis-aligned box. The text is still
  searchable, but selection highlighting may not line up.
- Document AI rejects page images over 40 MiB or 40 megapixels. Larger pages
  (typically 600 dpi colour scans, or pages bigger than A4 at 600 dpi) are sent
  as a quality-90 JPEG instead, scaled down only as far as the limits require.
  Word positions are unaffected.

## Development

The tests need OCRmyPDF's system dependencies (Tesseract, Ghostscript, and
Poppler), so `scripts/test.sh` runs them inside the paperless image with Podman
(override the image with `PAPERLESS_IMAGE`; extra arguments go to pytest):

```sh
scripts/test.sh
```

`tests/test_pipeline.py` runs the real OCRmyPDF pipeline with a stubbed Document
AI response, and is skipped when those tools are missing.

## Licence

[MPL-2.0](LICENSE)
