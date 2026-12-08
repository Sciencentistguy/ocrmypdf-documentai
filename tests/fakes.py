from __future__ import annotations

from collections.abc import Sequence

from google.cloud import documentai

Box = tuple[float, float, float, float]
Word = tuple[str, Box]

Page = documentai.Document.Page
Layout = Page.Layout


def _layout(start: int, end: int, box: Box, size: tuple[int, int]) -> Layout:
    width, height = size
    left, top, right, bottom = box
    corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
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
) -> documentai.Document:
    """Build a one-page Document the way Document AI lays out OCR output.

    ``paragraphs`` groups line indices; by default each line is its own paragraph.
    Tokens span their word plus the trailing separator, as Document AI's do.
    """
    text = ""
    tokens: list[Page.Token] = []
    line_protos: list[Page.Line] = []
    line_spans: list[tuple[int, int, Box]] = []

    for words in lines:
        line_start = len(text)
        for index, (word, box) in enumerate(words):
            start = len(text)
            text += word + ("\n" if index == len(words) - 1 else " ")
            tokens.append(Page.Token(layout=_layout(start, len(text), box, size)))
        line_box = _enclosing([box for _, box in words])
        line_protos.append(Page.Line(layout=_layout(line_start, len(text), line_box, size)))
        line_spans.append((line_start, len(text), line_box))

    groups = paragraphs if paragraphs is not None else [[i] for i in range(len(lines))]
    paragraph_protos = [
        Page.Paragraph(
            layout=_layout(
                line_spans[group[0]][0],
                line_spans[group[-1]][1],
                _enclosing([line_spans[i][2] for i in group]),
                size,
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
