from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

FINANCIAL_CORRECTION_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:evda|ebida|ebita)\b", re.IGNORECASE), "ebitda"),
    (re.compile(r"\b(?:e[\s\-]?bit[\s\-]?da|ebit[\s\-]+da|e[\s\-]?b[\s\-]?i[\s\-]?t[\s\-]?d[\s\-]?a)\b", re.IGNORECASE), "ebitda"),
    (re.compile(r"\bnon[\s\-]+(?:gap|g\s*a\s*a\s*p)\b", re.IGNORECASE), "non-gaap"),
    (re.compile(r"\bg\s+a\s+a\s+p\b", re.IGNORECASE), "gaap"),
    (re.compile(r"\be\s+p\s+s\b", re.IGNORECASE), "eps"),
    (re.compile(r"\b(?:cap[\s\-]+ex|cap[\s\-]+x)\b", re.IGNORECASE), "capex"),
    (re.compile(r"\b(?:op[\s\-]+ex|op[\s\-]+x)\b", re.IGNORECASE), "opex"),
    (re.compile(r"\bf\s+c\s+f\b", re.IGNORECASE), "fcf"),
    (re.compile(r"\ba\s+r\s+r\b", re.IGNORECASE), "arr"),
    (re.compile(r"\bb\s+p\s+s\b", re.IGNORECASE), "bps"),
    (re.compile(r"\by\s+o\s+y\b", re.IGNORECASE), "yoy"),
    (re.compile(r"\bs\s+g\s+(?:and|&)\s+a\b", re.IGNORECASE), "sg&a"),
    (re.compile(r"\br\s+(?:and|&)\s+d\b", re.IGNORECASE), "r&d"),
    (re.compile(r"\b(?:q|queue)\s*(?:1|one)\b", re.IGNORECASE), "q1"),
    (re.compile(r"\b(?:q|queue)\s*(?:2|two)\b", re.IGNORECASE), "q2"),
    (re.compile(r"\b(?:q|queue)\s*(?:3|three)\b", re.IGNORECASE), "q3"),
    (re.compile(r"\b(?:q|queue)\s*(?:4|four)\b", re.IGNORECASE), "q4"),
    (re.compile(r"\bf\s*y\s*(\d{2,4})\b", re.IGNORECASE), r"fy\1"),
]

_ORDINAL_QUARTER_MAP = {
    "first": "q1",
    "1st": "q1",
    "second": "q2",
    "2nd": "q2",
    "third": "q3",
    "3rd": "q3",
    "fourth": "q4",
    "4th": "q4",
}

_MAGNITUDE_MAP = {
    "k": "thousand",
    "thousand": "thousand",
    "m": "million",
    "mm": "million",
    "million": "million",
    "b": "billion",
    "bn": "billion",
    "billion": "billion",
    "t": "trillion",
    "trillion": "trillion",
}

_CURRENCY_SYMBOL_RE = re.compile(
    r"([\$€£])\s*(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(thousand|million|billion|trillion|bn|mm|k|m|b|t)\b)?",
    re.IGNORECASE,
)
_CURRENCY_WORD_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:(thousand|million|billion|trillion)\s+)?(u\.?s\.?\s*dollars?|dollars?|euros?|pounds?)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:%|(?:percent|per\s+cent)\b)",
    re.IGNORECASE,
)
_BPS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:bps|basis\s+points?)\b",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(
    r"\b(q[1-4])\b|\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+quarter\b",
    re.IGNORECASE,
)
_FISCAL_YEAR_RE = re.compile(
    r"\b(fy\s*\d{2,4}|20[0-3]\d)\b",
    re.IGNORECASE,
)

_METRIC_TERMS = [
    "free cash flow",
    "operating margin",
    "gross margin",
    "net income",
    "cash flow",
    "non-gaap",
    "non gaap",
    "revenue",
    "revenues",
    "ebitda",
    "guidance",
    "margin",
    "margins",
    "capex",
    "opex",
    "gaap",
    "sg&a",
    "r&d",
    "eps",
    "fcf",
    "arr",
]

_METRIC_CANONICAL = {
    "non gaap": "non-gaap",
    "revenues": "revenue",
    "margins": "margin",
}

_METRIC_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(t) for t in _METRIC_TERMS) + r")(?!\w)",
    re.IGNORECASE,
)


def _normalize_number(num_str: str) -> str:
    cleaned = num_str.replace(",", "")
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return cleaned


def correct_financial_terms(text: str) -> str:
    if not text:
        return ""
    corrected = text
    for pattern, replacement in FINANCIAL_CORRECTION_RULES:
        corrected = pattern.sub(replacement, corrected)
    return re.sub(r"\s+", " ", corrected).strip()


def extract_financial_entities(text: str) -> list[tuple[str, str]]:
    if not text:
        return []

    entities: list[tuple[str, str]] = []
    lowered = text.lower()

    for m in _CURRENCY_SYMBOL_RE.finditer(lowered):
        sym = m.group(1)
        num = _normalize_number(m.group(2))
        mag = _MAGNITUDE_MAP.get(m.group(3).lower(), "") if m.group(3) else ""
        entities.append(("CURRENCY", f"{sym}{num} {mag}".strip()))

    for m in _CURRENCY_WORD_RE.finditer(lowered):
        num = _normalize_number(m.group(1))
        mag = _MAGNITUDE_MAP.get(m.group(2).lower(), "") if m.group(2) else ""
        unit = m.group(3).lower()
        sym = "€" if "euro" in unit else ("£" if "pound" in unit else "$")
        entities.append(("CURRENCY", f"{sym}{num} {mag}".strip()))

    for m in _PERCENT_RE.finditer(lowered):
        num = _normalize_number(m.group(1))
        entities.append(("PERCENT", f"{num}%"))

    for m in _BPS_RE.finditer(lowered):
        num = _normalize_number(m.group(1))
        entities.append(("PERCENT", f"{num} bps"))

    for m in _QUARTER_RE.finditer(lowered):
        if m.group(1):
            entities.append(("PERIOD", m.group(1).lower()))
        elif m.group(2):
            entities.append(("PERIOD", _ORDINAL_QUARTER_MAP[m.group(2).lower()]))

    for m in _FISCAL_YEAR_RE.finditer(lowered):
        val = re.sub(r"\s+", "", m.group(1).lower())
        entities.append(("PERIOD", val))

    for m in _METRIC_PATTERN.finditer(lowered):
        raw = m.group(1).lower()
        canonical = _METRIC_CANONICAL.get(raw, raw)
        entities.append(("METRIC", canonical))

    return entities


@dataclass(frozen=True)
class EntityEvalResult:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ref_count: int
    hyp_count: int


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


def evaluate_entity_extraction(
    reference_text: str,
    hypothesis_text: str,
    apply_correction: bool = False,
) -> EntityEvalResult:
    ref_in = correct_financial_terms(reference_text) if apply_correction else reference_text
    hyp_in = correct_financial_terms(hypothesis_text) if apply_correction else hypothesis_text

    ref_counts = Counter(extract_financial_entities(ref_in))
    hyp_counts = Counter(extract_financial_entities(hyp_in))

    tp = sum((ref_counts & hyp_counts).values())
    ref_total = sum(ref_counts.values())
    hyp_total = sum(hyp_counts.values())
    fp = hyp_total - tp
    fn = ref_total - tp
    precision, recall, f1 = _prf(tp, fp, fn)

    return EntityEvalResult(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        ref_count=ref_total,
        hyp_count=hyp_total,
    )


def aggregate_entity_metrics(results: list[EntityEvalResult]) -> dict[str, float | int]:
    if not results:
        raise ValueError("results list must not be empty.")
    tp = sum(r.tp for r in results)
    fp = sum(r.fp for r in results)
    fn = sum(r.fn for r in results)
    precision, recall, f1 = _prf(tp, fp, fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ref_entities": sum(r.ref_count for r in results),
        "hyp_entities": sum(r.hyp_count for r in results),
        "utterances": len(results),
    }
