"""Convert a Document AI response into OCRmyPDF's engine-neutral OcrElement tree.

Document AI reports paragraphs, lines and tokens as flat lists per page, each
anchored to a span of ``Document.text``. Nesting is recovered by placing each
child inside the parent whose text span contains the child's start offset.

Punctuation comes back as separate tokens (``ID`` ``:``, ``Walton`` ``-`` ``On``).
A token without a detected break is glued to the next, so such runs are merged
into one word; otherwise the PDF text layer would read ``Session ID :``.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from google.cloud import documentai
from ocrmypdf.models.ocr_element import BoundingBox, OcrClass, OcrElement

Layout = documentai.Document.Page.Layout
BreakType = documentai.Document.Page.Token.DetectedBreak.Type


@dataclass(frozen=True)
class PageGeometry:
    width: int
    height: int
    dpi: float


@dataclass(frozen=True)
class _Anchored:
    start: int
    end: int
    layout: Layout
    joins_next: bool = False


def document_to_ocr_tree(
    document: documentai.Document,
    geometry: PageGeometry,
    page_number: int,
) -> tuple[OcrElement, str]:
    """Build an ``ocr_page`` tree and the page's plain text from a one-page response."""
    page_element = OcrElement(
        ocr_class=OcrClass.PAGE,
        bbox=BoundingBox(0, 0, geometry.width, geometry.height),
        dpi=geometry.dpi,
        page_number=page_number,
    )
    if not document.pages:
        return page_element, ""

    page = document.pages[0]
    text = document.text
    paragraphs = _anchored((p.layout, False) for p in page.paragraphs)
    lines = _anchored((line.layout, False) for line in page.lines)
    tokens = _anchored(
        (t.layout, t.detected_break.type_ == BreakType.TYPE_UNSPECIFIED)
        for t in page.tokens
    )

    words_by_line = _group_by_parent(tokens, lines)
    lines_by_paragraph = _group_by_parent(lines, paragraphs)

    line_elements: dict[int, OcrElement] = {}
    for line_index, line in enumerate(lines):
        line_tokens = [tokens[i] for i in words_by_line.get(line_index, [])]
        words = _words(line_tokens, text, geometry)
        if words:
            line_elements[line_index] = OcrElement(
                ocr_class=OcrClass.LINE,
                bbox=_bbox(line.layout, geometry) or _union(words),
                confidence=line.layout.confidence or None,
                children=words,
            )

    claimed_lines: set[int] = set()
    for paragraph_index, paragraph in enumerate(paragraphs):
        children = [
            line_elements[i]
            for i in lines_by_paragraph.get(paragraph_index, [])
            if i in line_elements
        ]
        if not children:
            continue
        claimed_lines.update(lines_by_paragraph[paragraph_index])
        page_element.children.append(
            OcrElement(
                ocr_class=OcrClass.PARAGRAPH,
                bbox=_bbox(paragraph.layout, geometry) or _union(children),
                confidence=paragraph.layout.confidence or None,
                children=children,
            )
        )

    for line_index, orphan in line_elements.items():
        if line_index not in claimed_lines:
            page_element.children.append(
                OcrElement(
                    ocr_class=OcrClass.PARAGRAPH,
                    bbox=orphan.bbox,
                    children=[orphan],
                )
            )

    page_element.children.sort(key=lambda p: (p.bbox.top, p.bbox.left))
    return page_element, text


def _anchored(items) -> list[_Anchored]:
    spans = []
    for layout, joins_next in items:
        segments = layout.text_anchor.text_segments
        if segments:
            spans.append(
                _Anchored(
                    segments[0].start_index,
                    segments[-1].end_index,
                    layout,
                    joins_next,
                )
            )
    return sorted(spans, key=lambda s: s.start)


def _group_by_parent(
    children: Sequence[_Anchored], parents: Sequence[_Anchored]
) -> dict[int, list[int]]:
    """Map parent index to the indices of children whose start lies in its span."""
    starts = [p.start for p in parents]
    grouped: dict[int, list[int]] = {}
    for child_index, child in enumerate(children):
        parent_index = bisect_right(starts, child.start) - 1
        if parent_index >= 0 and child.start < parents[parent_index].end:
            grouped.setdefault(parent_index, []).append(child_index)
    return grouped


def _words(
    tokens: Sequence[_Anchored], text: str, geometry: PageGeometry
) -> list[OcrElement]:
    words: list[OcrElement] = []
    run: list[_Anchored] = []
    for index, token in enumerate(tokens):
        run.append(token)
        if not token.joins_next or index == len(tokens) - 1:
            if (word := _word(run, text, geometry)) is not None:
                words.append(word)
            run = []
    return words


def _word(
    run: Sequence[_Anchored], text: str, geometry: PageGeometry
) -> OcrElement | None:
    word_text = text[run[0].start : run[-1].end].strip()
    boxes = [box for token in run if (box := _bbox(token.layout, geometry))]
    if not word_text or not boxes:
        return None
    confidences = [t.layout.confidence for t in run if t.layout.confidence]
    return OcrElement(
        ocr_class=OcrClass.WORD,
        bbox=_enclosing(boxes),
        text=word_text,
        confidence=min(confidences, default=None),
    )


def _bbox(layout: Layout, geometry: PageGeometry) -> BoundingBox | None:
    poly = layout.bounding_poly
    if poly.normalized_vertices:
        points = [
            (v.x * geometry.width, v.y * geometry.height)
            for v in poly.normalized_vertices
        ]
    elif poly.vertices:
        points = [(float(v.x), float(v.y)) for v in poly.vertices]
    else:
        return None

    def clamp(value: float, upper: int) -> float:
        return min(max(value, 0.0), float(upper))

    xs = [clamp(x, geometry.width) for x, _ in points]
    ys = [clamp(y, geometry.height) for _, y in points]
    box = BoundingBox(min(xs), min(ys), max(xs), max(ys))
    return box if box.width > 0 and box.height > 0 else None


def _union(elements: Sequence[OcrElement]) -> BoundingBox:
    return _enclosing([e.bbox for e in elements if e.bbox is not None])


def _enclosing(boxes: Sequence[BoundingBox]) -> BoundingBox:
    return BoundingBox(
        min(b.left for b in boxes),
        min(b.top for b in boxes),
        max(b.right for b in boxes),
        max(b.bottom for b in boxes),
    )
