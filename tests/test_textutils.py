from researchiq.textutils import content_terms, count_tokens, numbers_in, split_sentences, stem, tokenize


def test_tokenize_keeps_identifiers_and_percentages_whole():
    tokens = tokenize("See POL-HR-014 for the $600 stipend (13.6% rise).")
    assert "pol-hr-014" in tokens and "600" in tokens and "13.6%" in tokens


def test_stem_is_conservative():
    assert stem("policies") == "policy"
    assert stem("approved") == "approv"
    assert stem("pol-hr-014") == "pol-hr-014"  # identifiers untouched
    assert stem("class") == "class"  # no stripping of -ss
    assert stem("days") == "day"


def test_content_terms_drop_stopwords():
    assert "the" not in content_terms("What is the leave policy?")


def test_split_sentences_handles_decimals_and_abbreviations():
    text = "Revenue was $46.8 million, up 13.6% from Q2. Costs fell, e.g. travel. Margin rose."
    parts = split_sentences(text)
    assert parts[0].endswith("Q2.") and len(parts) == 3


def test_split_sentences_empty():
    assert split_sentences("   ") == []


def test_numbers_are_normalised():
    assert numbers_in("$1,500 and 13.6% in 2026.") == {"1500", "13.6", "2026"}


def test_count_tokens_is_roughly_four_chars_per_token():
    assert count_tokens("a" * 40) == 10 and count_tokens("") == 0
