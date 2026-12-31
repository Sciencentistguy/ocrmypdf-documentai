"""Measure page skew from Document AI's line boxes, and undo it on the boxes.

Document AI reports each line as a quadrilateral that follows the text, so the
slope of its top and bottom edges is the skew of that line. The page's skew is
the median over long lines, which ignores handwriting, stamps, and logos.

Each line is weighted by its squared length. An error of a few pixels in a box's
corners changes the slope in inverse proportion to the line's length, and
Document AI returns many short lines on a skewed page as exactly level boxes.

Lines steeper than the largest expected skew are left out. They are printed at an
angle to the page, or are not text.

Angles follow Pillow's ``Image.rotate``: positive is anticlockwise, and the
returned angle is the rotation that straightens the page.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate

from google.cloud import documentai

Layout = documentai.Document.Page.Layout
Point = tuple[float, float]

# Fewer lines than this give no reliable consensus.
MIN_LINES = 3
# Lines shorter than this multiple of their height have too little slope to measure.
MIN_ASPECT = 3.0


@dataclass(frozen=True)
class Skew:
    """A page's skew measurement and the rotation chosen from it."""

    angle: float
    """The rotation to apply, or 0 when the page is left alone."""
    median: float | None
    """The length-weighted median line angle, if enough lines were measured."""
    measured: int
    steep: int
    """Lines left out for being steeper than ``max_angle``."""
    lines: int
    spread: float | None
    """Interquartile range of the line angles, a gauge of agreement."""
    min_angle: float
    max_angle: float

    def __str__(self) -> str:
        counts = f"{self.measured} of {self.lines} lines"
        if self.steep:
            counts += f" ({self.steep} steeper than {self.max_angle:g}° ignored)"
        if self.median is None:
            return f"0.00° (too few long lines to measure: {counts}, need {MIN_LINES})"
        detail = f"length-weighted median of {counts}, interquartile range {self.spread:.2f}°"
        if not self.angle:
            return f"0.00° (measured {self.median:.2f}°, under {self.min_angle:g}°; {detail})"
        return f"{self.angle:.2f}° ({detail})"


def measure_skew(
    document: documentai.Document,
    size: tuple[int, int],
    min_angle: float,
    max_angle: float,
) -> Skew:
    """Measure the anticlockwise rotation, in degrees, that straightens the page.

    ``size`` is the pixel size of the image Document AI was sent. The angle is 0
    when it would be under ``min_angle`` or the page has too few lines to tell, and
    never exceeds ``max_angle``.
    """
    if not document.pages:
        return Skew(0.0, None, 0, 0, 0, None, min_angle, max_angle)
    page = document.pages[0]
    long_lines = [
        slope
        for line in page.lines
        if (slope := _line_slope(_points(line.layout, size, page.dimension))) is not None
    ]
    slopes = [(angle, length) for angle, length in long_lines if abs(angle) <= max_angle]
    steep = len(long_lines) - len(slopes)
    if len(slopes) < MIN_LINES:
        return Skew(
            0.0, None, len(slopes), steep, len(page.lines), None, min_angle, max_angle
        )
    angles = [angle for angle, _ in slopes]
    median = _weighted_median([(angle, length**2) for angle, length in slopes])
    quartiles = statistics.quantiles(angles, n=4)
    return Skew(
        angle=median if abs(median) >= min_angle else 0.0,
        median=median,
        measured=len(angles),
        steep=steep,
        lines=len(page.lines),
        spread=quartiles[2] - quartiles[0],
        min_angle=min_angle,
        max_angle=max_angle,
    )


def rotate_layouts(
    document: documentai.Document, angle: float, size: tuple[int, int]
) -> None:
    """Move every box as ``Image.rotate(angle)`` moves the pixels beneath it.

    Rotation is about the image centre without resizing the canvas, as OCRmyPDF
    deskews. Boxes are rewritten as normalised vertices, so the result is
    independent of the resolution of any later image of the page.
    """
    if not document.pages:
        return
    page = document.pages[0]
    width, height = size
    theta = math.radians(angle)
    cos, sin = math.cos(theta), math.sin(theta)
    cx, cy = width / 2, height / 2

    def rotate(point: Point) -> documentai.NormalizedVertex:
        dx, dy = point[0] - cx, point[1] - cy
        return documentai.NormalizedVertex(
            x=(cx + dx * cos + dy * sin) / width,
            y=(cy - dx * sin + dy * cos) / height,
        )

    for layout in _layouts(page):
        points = _points(layout, size, page.dimension)
        layout.bounding_poly = documentai.BoundingPoly(
            normalized_vertices=[rotate(point) for point in points]
        )


def _layouts(page: documentai.Document.Page) -> Iterable[Layout]:
    for element in (*page.paragraphs, *page.lines, *page.tokens):
        yield element.layout


def _points(
    layout: Layout, size: tuple[int, int], dimension: documentai.Document.Page.Dimension
) -> list[Point]:
    """Return a layout's vertices in pixels of an image of ``size``."""
    width, height = size
    poly = layout.bounding_poly
    if poly.normalized_vertices:
        return [(v.x * width, v.y * height) for v in poly.normalized_vertices]
    sx = width / (dimension.width or width)
    sy = height / (dimension.height or height)
    return [(v.x * sx, v.y * sy) for v in poly.vertices]


def _weighted_median(weighted: list[tuple[float, float]]) -> float:
    """Return the value at which half of the total weight is reached."""
    ordered = sorted(weighted)
    half = sum(weight for _, weight in ordered) / 2
    cumulative = accumulate(weight for _, weight in ordered)
    return next(
        value
        for (value, _), reached in zip(ordered, cumulative, strict=True)
        if reached >= half
    )


def _line_slope(points: list[Point]) -> tuple[float, float] | None:
    """Return the angle that levels a line and its length, from its top and bottom edges.

    Document AI orders vertices top-left, top-right, bottom-right, bottom-left
    relative to the text, so both edges run in reading direction.
    """
    if len(points) != 4:
        return None
    top_left, top_right, bottom_right, bottom_left = points
    dx = (top_right[0] - top_left[0]) + (bottom_right[0] - bottom_left[0])
    dy = (top_right[1] - top_left[1]) + (bottom_right[1] - bottom_left[1])
    length = math.hypot(dx, dy) / 2
    height = math.dist(top_left, bottom_left)
    if height <= 0 or length < MIN_ASPECT * height:
        return None
    # Image y grows downwards, so a line rising to the right has negative dy and
    # needs a clockwise (negative) rotation to level it.
    return math.degrees(math.atan2(dy, dx)), length
