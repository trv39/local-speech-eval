import pytest

from speech_eval.nlp import (
    aggregate_entity_metrics,
    correct_financial_terms,
    evaluate_entity_extraction,
    extract_financial_entities,
)


def test_correct_financial_terms_conservative():
    raw = "In Q 4, non gap e bit da and cap ex improved while r and d rose."
    corrected = correct_financial_terms(raw)
    assert "q4" in corrected.lower()
    assert "non-gaap" in corrected.lower()
    assert "ebitda" in corrected.lower()
    assert "capex" in corrected.lower()
    assert "r&d" in corrected.lower()
    assert correct_financial_terms("the gap between teams widened") == "the gap between teams widened"


def test_extract_financial_entities_normalizes_formats():
    text = "In fourth quarter 2022, EPS reached $1.25, up 3.5% and 50 basis points on 4.5 million dollars revenue."
    entities = extract_financial_entities(text)
    assert ("PERIOD", "q4") in entities
    assert ("PERIOD", "2022") in entities
    assert ("METRIC", "eps") in entities
    assert ("CURRENCY", "$1.25") in entities
    assert ("PERCENT", "3.5%") in entities
    assert ("PERCENT", "50 bps") in entities
    assert ("CURRENCY", "$4.5 million") in entities
    assert ("METRIC", "revenue") in entities


def test_post_processing_improves_entity_f1():
    ref = "In fourth quarter 2022, non-GAAP EBITDA grew 12% to $4.5 million with 50 bps of gross margin."
    raw_hyp = "In Q 4 2022, non gap e bit da grew 12 percent to 4.5 million dollars with 50 basis points of gross margin."

    raw_eval = evaluate_entity_extraction(ref, raw_hyp, apply_correction=False)
    cor_eval = evaluate_entity_extraction(ref, raw_hyp, apply_correction=True)

    assert cor_eval.f1 > raw_eval.f1
    assert pytest.approx(cor_eval.f1, rel=1e-6) == 1.0


def test_empty_and_aggregate_entity_metrics():
    empty = evaluate_entity_extraction("hello world", "hello world")
    assert empty.ref_count == 0
    assert empty.f1 == 1.0

    r1 = evaluate_entity_extraction("EBITDA grew 10%", "EBITDA grew 10%")
    r2 = evaluate_entity_extraction("Revenue fell 5%", "Revenue fell 8%")
    agg = aggregate_entity_metrics([r1, r2])
    assert agg["utterances"] == 2
    assert agg["tp"] == 3
    assert agg["fp"] == 1
    assert agg["fn"] == 1
    assert pytest.approx(agg["f1"], rel=1e-6) == 0.75

    with pytest.raises(ValueError):
        aggregate_entity_metrics([])
