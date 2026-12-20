from app.ingestion.cleaner import clean_pages, clean_text
from app.ingestion.loaders import PageText


def test_collapses_whitespace_and_blank_lines() -> None:
    assert clean_text("a   b\t\tc\n\n\n\n\nd") == "a b c\n\nd"


def test_removes_null_bytes_and_soft_hyphens() -> None:
    assert clean_text("net\u00adwork\x00 ok") == "network ok"


def test_folds_ligatures() -> None:
    assert clean_text("con\ufb01guration") == "configuration"


def test_joins_hyphenated_line_breaks() -> None:
    assert clean_text("the config-\nuration page") == "the configuration page"


def test_hyphen_before_capital_or_digit_is_kept() -> None:
    assert clean_text("Wi-\nFi 6") == "Wi-\nFi 6"


def test_unwrap_joins_wrapped_lines_but_keeps_paragraphs() -> None:
    text = "Restart the router and wait\nfor two minutes.\n\nThen check the lights."
    assert clean_text(text, unwrap_lines=True) == (
        "Restart the router and wait for two minutes.\n\nThen check the lights."
    )


def test_unwrap_preserves_list_items() -> None:
    text = "Steps:\n1. Unplug it\n2. Wait\n- Plug it in"
    assert clean_text(text, unwrap_lines=True) == "Steps:\n1. Unplug it\n2. Wait\n- Plug it in"


def test_without_unwrap_newlines_are_kept() -> None:
    assert clean_text("line one\nline two") == "line one\nline two"


def test_repeated_header_and_footer_are_removed_from_pdf_pages() -> None:
    bodies = ["Alpha beta gamma.", "Delta epsilon zeta.", "Eta theta iota.", "Kappa lambda mu."]
    pages = [
        PageText(i, f"ACME Support Manual\n{body}\nPage {i} of 4")
        for i, body in enumerate(bodies, start=1)
    ]
    assert [p.text for p in clean_pages(pages, "pdf")] == bodies


def test_header_removal_needs_at_least_three_pages() -> None:
    pages = [PageText(1, "Header\nBody one"), PageText(2, "Header\nBody two")]
    assert clean_pages(pages, "pdf")[0].text == "Header Body one"  # header kept (PDF unwrap joins)


def test_body_lines_matching_a_header_are_not_removed() -> None:
    pages = [
        PageText(1, "Header\nalpha\nbeta\nHeader\ngamma\ndelta\nepsilon\nfoot-a"),
        PageText(2, "Header\nzeta\neta\nHeader\ntheta\niota\nkappa\nfoot-b"),
        PageText(3, "Header\nlambda\nmu\nHeader\nnu\nxi\nomicron\nfoot-c"),
    ]
    cleaned = clean_pages(pages, "pdf")
    for p in cleaned:
        assert not p.text.startswith("Header")  # the edge "Header" was removed
        assert "Header" in p.text  # the mid-page "Header" is body text and was kept
    assert cleaned[0].text == "alpha beta Header gamma delta epsilon foot-a"


def test_empty_pages_are_dropped() -> None:
    assert clean_pages([PageText(None, "  \n\n ")], "txt") == []
