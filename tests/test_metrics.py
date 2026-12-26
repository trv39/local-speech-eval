import pytest

from speech_eval.metrics import (
    aggregate_corpus_metrics,
    compute_error_breakdown,
    compute_rtf,
    normalize_transcript,
)


def test_normalize_transcript_punctuation_and_casing():
    assert normalize_transcript("Hello, World!  It\u2019s 2026.") == "hello world it's 2026"
    assert normalize_transcript("well-known 'quote' -- test...") == "well known quote test"
    assert normalize_transcript("   ") == ""


def test_exact_match_after_normalization():
    res = compute_error_breakdown("Revenue grew 12% in Q4!", "revenue grew 12 in q4")
    assert res.wer == 0.0
    assert res.cer == 0.0
    assert res.substitutions == 0
    assert res.deletions == 0
    assert res.insertions == 0


def test_substitution_and_deletion():
    res = compute_error_breakdown("the quick brown fox", "the slow brown")
    assert res.substitutions == 1
    assert res.deletions == 1
    assert res.insertions == 0
    assert res.ref_words == 4
    assert pytest.approx(res.wer, rel=1e-6) == 0.5


def test_empty_reference_and_hypothesis_edge_cases():
    both_empty = compute_error_breakdown("", "   ")
    assert both_empty.wer == 0.0
    assert both_empty.cer == 0.0

    hallucination = compute_error_breakdown("", "thank you")
    assert hallucination.insertions == 2
    assert hallucination.wer == 2.0
    assert hallucination.char_insertions == 9

    missed = compute_error_breakdown("hello world", "")
    assert missed.deletions == 2
    assert missed.wer == 1.0
    assert missed.cer == 1.0


def test_corpus_micro_average_vs_macro_average():
    b1 = compute_error_breakdown("one", "two")
    b2 = compute_error_breakdown("a b c d e f g h i", "a b c d e f g h i")
    agg = aggregate_corpus_metrics([b1, b2])
    assert agg["ref_words"] == 10
    assert pytest.approx(agg["corpus_wer"], rel=1e-6) == 0.1
    assert agg["utterances"] == 2


def test_compute_rtf_and_validation():
    assert pytest.approx(compute_rtf(0.5, 2.0), rel=1e-6) == 0.25
    with pytest.raises(ValueError):
        compute_rtf(-0.1, 1.0)
    with pytest.raises(ValueError):
        compute_rtf(0.5, 0.0)
    with pytest.raises(ValueError):
        aggregate_corpus_metrics([])
