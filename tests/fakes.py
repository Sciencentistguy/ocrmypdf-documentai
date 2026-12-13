from __future__ import annotations

import cmath
import math
from collections.abc import Sequence

from google.cloud import documentai

Box = tuple[float, float, float, float]
# (text, box) or (text, box, glued): glued tokens run into the next one with no
# break, as Document AI reports punctuation such as "ID" ":".
Word = tuple[str, Box] | tuple[str, Box, bool]

Page = documentai.Document.Page
Layout = Page.Layout


def _skewed(point: tuple[float, float], size: tuple[int, int], skew: float):
    """Where a pixel lands after ``Image.rotate(skew)`` about the image centre."""
    centre = complex(size[0] / 2, size[1] / 2)
    # Image y points down, so an anticlockwise turn on screen is clockwise in
    # these coordinates.
    moved = (complex(*point) - centre) * cmath.exp(-1j * math.radians(skew)) + centre
    return moved.real, moved.imag


def _layout(
    start: int, end: int, box: Box, size: tuple[int, int], skew: float = 0.0
) -> Layout:
    width, height = size
    left, top, right, bottom = box
    corners = [
        _skewed(corner, size, skew)
        for corner in [(left, top), (right, top), (right, bottom), (left, bottom)]
    ]
    return Layout(
        text_anchor=documentai.Document.TextAnchor(
            text_segments=[
                documentai.Document.TextAnchor.TextSegment(
                    start_index=start, end_index=end
                )
            ]
        ),
        bounding_poly=documentai.BoundingPoly(
            normalized_vertices=[
                documentai.NormalizedVertex(x=x / width, y=y / height)
                for x, y in corners
            ]
        ),
        confidence=0.9,
    )


def _enclosing(boxes: Sequence[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def make_document(
    lines: Sequence[Sequence[Word]],
    size: tuple[int, int],
    paragraphs: Sequence[Sequence[int]] | None = None,
    skew: float = 0.0,
) -> documentai.Document:
    """Build a one-page Document the way Document AI lays out OCR output.

    ``paragraphs`` groups line indices; by default each line is its own paragraph.
    ``skew`` turns every box as ``Image.rotate(skew)`` would, as if the page had
    been scanned at that angle; boxes are given as on the straight page.
    Tokens span their word plus the trailing separator, as Document AI's do.
    """
    text = ""
    tokens: list[Page.Token] = []
    line_protos: list[Page.Line] = []
    line_spans: list[tuple[int, int, Box]] = []

    for words in lines:
        line_start = len(text)
        for index, (word, box, *glued) in enumerate(words):
            last = index == len(words) - 1
            start = len(text)
            if glued and glued[0]:
                text += word
                detected_break = None
            else:
                text += word + ("\n" if last else " ")
                detected_break = Page.Token.DetectedBreak(
                    type_=Page.Token.DetectedBreak.Type.WIDE_SPACE
                    if last
                    else Page.Token.DetectedBreak.Type.SPACE
                )
            tokens.append(
                Page.Token(
                    layout=_layout(start, len(text), box, size, skew),
                    detected_break=detected_break,
                )
            )
        line_box = _enclosing([word[1] for word in words])
        line_protos.append(
            Page.Line(layout=_layout(line_start, len(text), line_box, size, skew))
        )
        line_spans.append((line_start, len(text), line_box))

    groups = paragraphs if paragraphs is not None else [[i] for i in range(len(lines))]
    paragraph_protos = [
        Page.Paragraph(
            layout=_layout(
                line_spans[group[0]][0],
                line_spans[group[-1]][1],
                _enclosing([line_spans[i][2] for i in group]),
                size,
                skew,
            )
        )
        for group in groups
    ]

    return documentai.Document(
        text=text,
        pages=[
            Page(
                page_number=1,
                paragraphs=paragraph_protos,
                lines=line_protos,
                tokens=tokens,
            )
        ],
    )
