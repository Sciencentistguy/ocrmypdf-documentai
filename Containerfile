ARG PAPERLESS_VERSION=3.5.1
FROM ghcr.io/paperless-ngx/paperless-ngx:${PAPERLESS_VERSION}

COPY . /tmp/ocrmypdf-documentai

# Constrain to the image's existing packages so paperless's pinned
# dependencies (including OCRmyPDF itself) are never changed.
RUN uv pip freeze --system > /tmp/constraints.txt \
 && uv pip install --system --no-cache --constraint /tmp/constraints.txt /tmp/ocrmypdf-documentai \
 && python3 -c "import ocrmypdf_documentai.plugin" \
 && rm -rf /tmp/constraints.txt /tmp/ocrmypdf-documentai
