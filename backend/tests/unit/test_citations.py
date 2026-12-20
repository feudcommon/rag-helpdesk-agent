from app.generation.citations import extract_citations, strip_citations


def test_valid_citations_are_kept_and_reported() -> None:
    text, cited = extract_citations("Reset it [1]. Then wait [2].", source_count=2)
    assert text == "Reset it [1]. Then wait [2]." and cited == [1, 2]


def test_citations_to_passages_that_do_not_exist_are_removed() -> None:
    text, cited = extract_citations("It costs $5 [7] per month [1].", source_count=3)
    assert text == "It costs $5 per month [1]." and cited == [1]


def test_zero_and_out_of_range_numbers_are_invalid() -> None:
    text, cited = extract_citations("a [0] b [4] c", source_count=3)
    assert text == "a b c" and cited == []


def test_mixed_marker_keeps_only_valid_numbers() -> None:
    text, cited = extract_citations("Both apply [1, 9].", source_count=3)
    assert text == "Both apply [1]." and cited == [1]


def test_cited_numbers_are_unique_and_sorted() -> None:
    _, cited = extract_citations("x [3] y [1] z [3] [1, 2]", source_count=3)
    assert cited == [1, 2, 3]


def test_text_without_markers_is_untouched() -> None:
    assert extract_citations("No citations here.", 3) == ("No citations here.", [])


def test_non_numeric_brackets_are_left_alone() -> None:
    assert extract_citations("see [note] and [abc]", 3) == ("see [note] and [abc]", [])


def test_no_sources_means_every_marker_is_invalid() -> None:
    assert extract_citations("claim [1]", 0) == ("claim", [])


def test_strip_citations_removes_all_markers_and_their_leading_space() -> None:
    assert strip_citations("Reset it [1]. Then wait [2, 3].") == "Reset it. Then wait."
