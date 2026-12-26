from speech_eval.nlp import correct_financial_terms, extract_financial_entities
from speech_eval.pipeline import build_spoken_summary


def test_multicurrency_and_phonetic_ebitda():
    raw = "We came out at €257 million adjusted EVDA, £5 million opex, 12 million euros, and 4.5 million dollars."
    fixed = correct_financial_terms(raw)
    assert "ebitda" in fixed.lower()

    ents = extract_financial_entities(fixed)
    assert ("CURRENCY", "€257 million") in ents
    assert ("CURRENCY", "£5 million") in ents
    assert ("CURRENCY", "€12 million") in ents
    assert ("CURRENCY", "$4.5 million") in ents
    assert ("METRIC", "ebitda") in ents


def test_spoken_summary_handles_euros_and_pounds():
    summary = build_spoken_summary(
        "Adjusted ebitda was €257 million and £12 million.",
        [("CURRENCY", "€257 million"), ("CURRENCY", "£12 million"), ("METRIC", "ebitda")],
        8.8,
    )
    assert "257 million euros" in summary
    assert "12 million pounds" in summary
