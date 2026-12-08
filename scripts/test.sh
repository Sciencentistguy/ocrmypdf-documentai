#!/bin/sh
# Run the test suite inside the paperless-ngx image, which has OCRmyPDF's
# system dependencies (Tesseract, Ghostscript, Poppler).
set -eu

image="${PAPERLESS_IMAGE:-ghcr.io/paperless-ngx/paperless-ngx:3.5.1}"
repo="$(cd "$(dirname "$0")/.." && pwd)"

exec podman run --rm -v "$repo:/src:ro,Z" --entrypoint sh "$image" -c '
  set -e
  mkdir /tmp/w
  cp -r /src/src /src/tests /src/pyproject.toml /src/README.md /src/LICENSE /tmp/w/
  cd /tmp/w
  uv pip freeze --system > /tmp/constraints.txt
  uv pip install --system -q -c /tmp/constraints.txt ".[test]"
  python3 -m pytest -q -p no:cacheprovider "$@"
' sh "$@"
