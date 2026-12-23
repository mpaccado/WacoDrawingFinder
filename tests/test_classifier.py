"""Tests for aircraft model classification."""
from __future__ import annotations

import pytest

from classifier import (
    CONFIRMED_YMF, OTHER_MODELS, POSSIBLE_YMF, PROCESSING_ERROR,
    SHARED_PARTS, UNIDENTIFIED_DRAWINGS, Classifier, extract_models_field,
)
from config import AppConfig


@pytest.fixture()
def classifier() -> Classifier:
    return Classifier(AppConfig())


def test_extract_models_field_inline_and_next_line():
    assert extract_models_field("MODELS: YMF-5, UMF\nDRAWING NO. 19479")[0] == "YMF-5, UMF"
    value, present = extract_models_field("MODELS\nYMF-5\nDATE 5-1-40")
    assert present and value == "YMF-5"
    assert extract_models_field("MATERIAL 4130") == ("", False)


def test_exact_models_field_is_confirmed(classifier):
    result = classifier.classify(
        "WACO AIRCRAFT CO\nMODELS: YMF-5\nDRAWING NO. 19479",
        region_name="title_block:lower_right",
    )
    assert result.category == CONFIRMED_YMF
    assert result.score >= 90
    assert result.evidence
    assert "YMF" in result.matched_models


def test_exact_keywords_case_insensitive(classifier):
    for text in ("models: ymf", "MODELS\nYMF5", "MODELS\nWACO YMF-5"):
        result = classifier.classify(text, region_name="title_block:lower_right")
        assert result.category == CONFIRMED_YMF, text


def test_title_block_without_models_label_is_possible(classifier):
    result = classifier.classify("FOR YMF-5 AIRCRAFT ONLY", region_name="title_block:lower_right")
    assert result.category == POSSIBLE_YMF
    assert 60 <= result.score < 90
    assert result.needs_manual_review


def test_full_page_single_reference_is_not_confirmed(classifier):
    result = classifier.classify("SEE NOTE 4 YMF", region_name="full_page")
    assert result.category == UNIDENTIFIED_DRAWINGS
    assert result.score < 60
    assert result.target_evidence_present


def test_ocr_variant_is_possible_not_confirmed(classifier):
    result = classifier.classify("MODELS\nYNF", region_name="title_block:lower_right")
    assert result.category == POSSIBLE_YMF
    assert result.score < 90


def test_umf_is_not_treated_as_ymf(classifier):
    result = classifier.classify("MODELS\nUMF\nDRAWING NO. 20001", region_name="title_block:lower_right")
    assert result.category == OTHER_MODELS
    assert "UMF" in result.matched_models
    assert not result.target_evidence_present
    assert result.score == 0


def test_word_boundary_prevents_false_positive(classifier):
    result = classifier.classify("MYMFALOW FITTING DIMENSION", region_name="title_block:lower_right")
    assert result.category != CONFIRMED_YMF
    assert not result.target_evidence_present


def test_multiple_other_models_shared_parts(classifier):
    result = classifier.classify("MODELS: UMF, YKC", region_name="title_block:lower_right")
    assert result.category == SHARED_PARTS
    assert "Applicable to multiple aircraft" in result.reason


def test_explicit_standard_part(classifier):
    result = classifier.classify("STANDARD PART\nAN960-10", region_name="title_block:lower_right")
    assert result.category == SHARED_PARTS
    # A standard part is not automatically a YMF match.
    assert not result.target_evidence_present


def test_fuzzy_token_in_models_field(classifier):
    result = classifier.classify("MODELS\nYMFS", region_name="title_block:lower_right")
    assert result.category == POSSIBLE_YMF
    assert any(e["match_type"] == "fuzzy" for e in result.evidence)


def test_fuzzy_not_applied_to_full_page(classifier):
    result = classifier.classify("YMFS DIMENSION NOTE", region_name="full_page")
    assert not any(e["match_type"] == "fuzzy" for e in result.evidence)
    assert result.category == UNIDENTIFIED_DRAWINGS


def test_low_ocr_confidence_reduces_score(classifier):
    high = classifier.classify("MODELS\nYMF", region_name="title_block:lower_right", ocr_confidence=100)
    low = classifier.classify("MODELS\nYMF", region_name="title_block:lower_right", ocr_confidence=40)
    assert high.category == CONFIRMED_YMF
    assert low.score < high.score
    assert low.score < 90


def test_repeated_recognition_across_regions_adds_score(classifier):
    once = classifier.classify("FOR YMF", region_name="title_block:lower_right")
    twice = classifier.classify_collection([
        {"text": "FOR YMF", "region_name": "title_block:lower_right", "ocr_confidence": 100},
        {"text": "FOR YMF", "region_name": "title_block:upper_left", "ocr_confidence": 100},
    ])
    assert twice.score > once.score


def test_conflicting_models_field_penalty(classifier):
    result = classifier.classify(
        "MODELS\nYMF\nNOTES: UMF", region_name="title_block:lower_right",
    )
    # YMF in the MODELS field remains authoritative, but UMF is recorded too.
    assert "UMF" in result.matched_models
    assert result.category == CONFIRMED_YMF


def test_native_pdf_text_region(classifier):
    result = classifier.classify("MODELS YMF-5", region_name="native_pdf", native_text=True)
    assert result.category == CONFIRMED_YMF


def test_empty_text_is_unidentified(classifier):
    result = classifier.classify("", region_name="full_page")
    assert result.category == UNIDENTIFIED_DRAWINGS
    assert result.score == 0
    assert result.needs_manual_review


def test_custom_keywords_are_respected():
    config = AppConfig(target_model="UMF", target_keywords=["UMF", "UMF-5"])
    clf = Classifier(config)
    result = clf.classify("MODELS: UMF-5", region_name="title_block:lower_right")
    assert result.category == CONFIRMED_YMF
    other = clf.classify("MODELS: YKC", region_name="title_block:lower_right")
    assert other.category == OTHER_MODELS


def test_all_categories_are_exposed():
    assert len({CONFIRMED_YMF, POSSIBLE_YMF, SHARED_PARTS, OTHER_MODELS,
                UNIDENTIFIED_DRAWINGS, PROCESSING_ERROR}) == 6
