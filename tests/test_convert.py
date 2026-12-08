import pytest
from google.cloud import documentai
from ocrmypdf.models.ocr_element import OcrClass

from fakes import make_document
from ocrmypdf_documentai.convert import PageGeometry, document_to_ocr_tree

SIZE = (1000, 2000)
GEOMETRY = PageGeometry(width=SIZE[0], height=SIZE[1], dpi=300.0)

INVOICE = [
    [("Invoice", (100, 100, 300, 140)), ("#42", (320, 100, 400, 140))],
    [("Total:", (100, 200, 220, 240)), ("£12.50", (240, 200, 380, 240))],
    [("Thanks!", (100, 1800, 260, 1840))],
]


def test_nests_tokens_into_lines_and_paragraphs():
    document = make_document(INVOICE, SIZE, paragraphs=[[0, 1], [2]])
    page, text = document_to_ocr_tree(document, GEOMETRY, page_number=3)

    assert page.ocr_class == OcrClass.PAGE
    assert page.page_number == 3
    assert page.dpi == 300.0
    assert text == "Invoice #42\nTotal: £12.50\nThanks!\n"

    assert [len(p.children) for p in page.paragraphs] == [2, 1]
    assert [line.get_text_recursive() for line in page.lines] == [
        "Invoice #42",
        "Total: £12.50",
        "Thanks!",
    ]


def test_word_boxes_are_in_image_pixels():
    page, _ = document_to_ocr_tree(make_document(INVOICE, SIZE), GEOMETRY, 0)
    total = next(w for w in page.words if w.text == "£12.50")
    box = (total.bbox.left, total.bbox.top, total.bbox.right, total.bbox.bottom)
    assert box == pytest.approx((240, 200, 380, 240))
    assert total.confidence is not None


def test_lines_outside_any_paragraph_keep_their_reading_position():
    document = make_document(INVOICE, SIZE, paragraphs=[[1]])
    page, _ = document_to_ocr_tree(document, GEOMETRY, 0)
    assert [w.text for w in page.words] == ["Invoice", "#42", "Total:", "£12.50", "Thanks!"]


def test_reading_order_is_kept_when_row_heights_differ_slightly():
    cells = [
        [("Amount:", (50, 1000.6, 200, 1040))],
        [("£9.95", (700, 1000.2, 800, 1040))],
        [("9.95", (300, 1000.4, 380, 1040))],
    ]
    page, _ = document_to_ocr_tree(make_document(cells, SIZE), GEOMETRY, 0)
    assert [w.text for w in page.words] == ["Amount:", "£9.95", "9.95"]


def test_touching_words_are_nudged_apart():
    lines = [[("and", (100, 100, 160, 120)), ("Wales", (158, 100, 240, 120))]]
    page, text = document_to_ocr_tree(make_document(lines, SIZE), GEOMETRY, 0)
    left, right = page.words
    assert right.bbox.left - left.bbox.right == pytest.approx(0.15 * 20)
    assert text == "and Wales\n"


def test_nudging_never_trims_much_of_a_word():
    lines = [[("a", (100, 100, 104, 140)), ("b", (104, 100, 108, 140))]]
    page, _ = document_to_ocr_tree(make_document(lines, SIZE), GEOMETRY, 0)
    left, right = page.words
    assert left.bbox.width == pytest.approx(3)
    assert right.bbox.width == pytest.approx(3)


def test_boxes_are_clamped_to_the_page():
    lines = [[("Edge", (-20, 1990, 50, 2030))]]
    page, _ = document_to_ocr_tree(make_document(lines, SIZE), GEOMETRY, 0)
    (word,) = page.words
    assert (word.bbox.left, word.bbox.bottom) == (0, 2000)


def test_degenerate_tokens_are_dropped():
    lines = [[("ok", (10, 10, 50, 30)), ("flat", (60, 10, 90, 10))]]
    page, _ = document_to_ocr_tree(make_document(lines, SIZE), GEOMETRY, 0)
    assert [w.text for w in page.words] == ["ok"]


def test_absolute_vertices_are_supported():
    document = make_document([[("abs", (10, 20, 110, 60))]], SIZE)
    for token in document.pages[0].tokens:
        poly = token.layout.bounding_poly
        poly.vertices = [
            documentai.Vertex(x=round(v.x * SIZE[0]), y=round(v.y * SIZE[1]))
            for v in poly.normalized_vertices
        ]
        del poly.normalized_vertices[:]
    page, _ = document_to_ocr_tree(document, GEOMETRY, 0)
    (word,) = page.words
    assert (word.bbox.left, word.bbox.top, word.bbox.right, word.bbox.bottom) == (
        10,
        20,
        110,
        60,
    )


def test_glued_tokens_become_one_word():
    lines = [
        [
            ("Session", (100, 100, 250, 140)),
            ("ID", (260, 100, 300, 140), True),
            (":", (300, 100, 310, 140)),
            ("Walton", (400, 100, 520, 140), True),
            ("-", (520, 100, 530, 140), True),
            ("On", (530, 100, 570, 140)),
        ]
    ]
    page, text = document_to_ocr_tree(make_document(lines, SIZE), GEOMETRY, 0)
    assert text == "Session ID: Walton-On\n"
    assert [w.text for w in page.words] == ["Session", "ID:", "Walton-On"]
    id_colon = page.words[1]
    assert (id_colon.bbox.left, id_colon.bbox.right) == pytest.approx((260, 310))


def test_glued_token_at_end_of_line_is_not_carried_over():
    lines = [
        [("Total", (100, 100, 200, 140), True)],
        [("Due", (100, 200, 180, 240))],
    ]
    page, _ = document_to_ocr_tree(make_document(lines, SIZE), GEOMETRY, 0)
    assert [w.text for w in page.words] == ["Total", "Due"]


def test_absolute_vertices_are_scaled_when_a_smaller_image_was_sent():
    sent = (500, 1000)  # half the size of GEOMETRY
    document = make_document([[("half", (10, 20, 110, 60))]], sent)
    document.pages[0].dimension = documentai.Document.Page.Dimension(
        width=sent[0], height=sent[1], unit="pixels"
    )
    for token in document.pages[0].tokens:
        poly = token.layout.bounding_poly
        poly.vertices = [
            documentai.Vertex(x=round(v.x * sent[0]), y=round(v.y * sent[1]))
            for v in poly.normalized_vertices
        ]
        del poly.normalized_vertices[:]
    page, _ = document_to_ocr_tree(document, GEOMETRY, 0)
    (word,) = page.words
    box = (word.bbox.left, word.bbox.top, word.bbox.right, word.bbox.bottom)
    assert box == pytest.approx((20, 40, 220, 120))


def test_blank_page():
    page, text = document_to_ocr_tree(documentai.Document(), GEOMETRY, 0)
    assert page.children == []
    assert text == ""
