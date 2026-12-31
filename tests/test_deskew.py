import pytest
from google.cloud import documentai

from fakes import make_document
from ocrmypdf_documentai.convert import PageGeometry, document_to_ocr_tree
from ocrmypdf_documentai.deskew import measure_skew, rotate_layouts

SIZE = (2000, 2800)
MIN_ANGLE = 0.2
MAX_ANGLE = 5.0
LETTER = [
    [("Dear", (200, 300, 400, 350)), ("customer,", (420, 300, 700, 350))],
    [("We", (200, 400, 300, 450)), ("tried", (320, 400, 480, 450)), ("to", (500, 400, 560, 450)), ("deliver", (580, 400, 800, 450))],
    [("your", (200, 500, 340, 550)), ("parcel", (360, 500, 560, 550)), ("today.", (580, 500, 760, 550))],
    [("Please", (200, 600, 400, 650)), ("collect", (420, 600, 640, 650)), ("it", (660, 600, 700, 650))],
]


def measure(document, size):
    return measure_skew(document, size, MIN_ANGLE, MAX_ANGLE)


def skew_angle(document, size):
    return measure(document, size).angle


# A signature: short, steep, and not representative of the page.
SCRAWL = [("Jamie", (300, 1000, 500, 1100))]


@pytest.mark.parametrize("skew", [-3.0, -0.9, 1.5, 4.0])
def test_measures_the_rotation_that_straightens_the_page(skew):
    document = make_document(LETTER, SIZE, skew=skew)
    assert skew_angle(document, SIZE) == pytest.approx(-skew, abs=0.01)


def test_straight_page_needs_no_rotation():
    assert skew_angle(make_document(LETTER, SIZE), SIZE) == 0.0


def test_tiny_skew_is_ignored():
    document = make_document(LETTER, SIZE, skew=MIN_ANGLE / 2)
    assert skew_angle(document, SIZE) == 0.0


def test_too_few_lines_give_no_angle():
    assert skew_angle(make_document(LETTER[:2], SIZE, skew=3.0), SIZE) == 0.0


def test_short_lines_are_not_measured():
    document = make_document([SCRAWL] * 5, SIZE, skew=3.0)
    assert skew_angle(document, SIZE) == 0.0


def test_outlying_line_does_not_sway_the_angle():
    straight = make_document(LETTER, SIZE)
    page = straight.pages[0]
    tilted = make_document([LETTER[0]], SIZE, skew=8.0).pages[0].lines[0]
    page.lines.append(documentai.Document.Page.Line(layout=tilted.layout))
    assert skew_angle(straight, SIZE) == 0.0


def test_long_lines_outweigh_short_lines_reported_as_level():
    level = [[("Surname", (200, y, 400, y + 40))] for y in range(1000, 1500, 50)]
    long = [[("P<IRL", (100, y, 1900, y + 50))] for y in (2500, 2600)]
    document = make_document(level, SIZE)
    document.pages[0].lines.extend(make_document(long, SIZE, skew=0.6).pages[0].lines)
    assert skew_angle(document, SIZE) == pytest.approx(-0.6, abs=0.01)


def with_slanted_lines(document, skew):
    slanted = [[("SPECIMEN", (100, y, 1900, y + 100))] for y in (1200, 1600, 2000)]
    document.pages[0].lines.extend(make_document(slanted, SIZE, skew=skew).pages[0].lines)
    return document


@pytest.mark.parametrize("slant", [-30.0, 8.0, 90.0])
def test_long_lines_printed_at_an_angle_are_ignored(slant):
    document = with_slanted_lines(make_document(LETTER, SIZE, skew=1.0), slant)
    skew = measure(document, SIZE)
    assert skew.angle == pytest.approx(-1.0, abs=0.01)
    assert "4 of 7 lines (3 steeper than 5° ignored)" in str(skew)


def test_page_with_only_steep_lines_is_left_alone():
    skew = measure(make_document(LETTER, SIZE, skew=8.0), SIZE)
    assert skew.angle == 0.0
    assert "0 of 4 lines (4 steeper than 5° ignored), need 3" in str(skew)


def test_limit_is_adjustable():
    document = make_document(LETTER, SIZE, skew=8.0)
    assert measure_skew(document, SIZE, 0.2, 10.0).angle == pytest.approx(-8.0, abs=0.01)
    document = make_document(LETTER, SIZE, skew=3.0)
    assert measure_skew(document, SIZE, 0.2, 2.0).angle == 0.0


def test_absolute_vertices_are_scaled_by_the_sent_dimension():
    document = make_document(LETTER, SIZE, skew=2.0)
    page = document.pages[0]
    page.dimension = documentai.Document.Page.Dimension(width=1000, height=1400)
    for line in page.lines:
        poly = line.layout.bounding_poly
        line.layout.bounding_poly = documentai.BoundingPoly(
            vertices=[
                documentai.Vertex(x=round(v.x * 1000), y=round(v.y * 1400))
                for v in poly.normalized_vertices
            ]
        )
    assert skew_angle(document, SIZE) == pytest.approx(-2.0, abs=0.1)


def test_rotating_boxes_matches_the_straightened_image():
    skewed = make_document(LETTER, SIZE, skew=3.0)
    rotate_layouts(skewed, skew_angle(skewed, SIZE), SIZE)

    geometry = PageGeometry(width=SIZE[0], height=SIZE[1], dpi=300.0)
    expected, _ = document_to_ocr_tree(make_document(LETTER, SIZE), geometry, 0)
    actual, _ = document_to_ocr_tree(skewed, geometry, 0)
    for want, got in zip(expected.words, actual.words, strict=True):
        assert got.text == want.text
        for a, b in zip(
            (got.bbox.left, got.bbox.top, got.bbox.right, got.bbox.bottom),
            (want.bbox.left, want.bbox.top, want.bbox.right, want.bbox.bottom),
        ):
            assert a == pytest.approx(b, abs=1.0)


def test_measurement_explains_itself():
    skew = measure(make_document(LETTER, SIZE, skew=2.0), SIZE)
    assert str(skew) == "-2.00° (length-weighted median of 4 of 4 lines, interquartile range 0.00°)"


def test_straight_page_says_why_it_is_left_alone():
    skew = measure(make_document(LETTER, SIZE, skew=0.1), SIZE)
    assert str(skew).startswith("0.00° (measured -0.10°, under 0.2°;")


def test_sparse_page_says_why_it_is_not_measured():
    skew = measure(make_document([SCRAWL, *LETTER[:2]], SIZE), SIZE)
    assert str(skew) == "0.00° (too few long lines to measure: 2 of 3 lines, need 3)"
