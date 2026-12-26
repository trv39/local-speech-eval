from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import jiwer

_PUNCT_RE = re.compile(r"[^\w\s']")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_transcript(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("-", " ")
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def compute_rtf(processing_seconds: float, audio_seconds: float) -> float:
    if processing_seconds < 0:
        raise ValueError("processing_seconds must be non-negative.")
    if audio_seconds <= 0:
        raise ValueError("audio_seconds must be positive.")
    return float(processing_seconds / audio_seconds)


@dataclass(frozen=True)
class ErrorBreakdown:
    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    char_substitutions: int
    char_deletions: int
    char_insertions: int
    char_hits: int
    ref_chars: int


def compute_error_breakdown(
    reference: str,
    hypothesis: str,
    normalize: bool = True,
) -> ErrorBreakdown:
    ref = normalize_transcript(reference) if normalize else reference.strip()
    hyp = normalize_transcript(hypothesis) if normalize else hypothesis.strip()

    if not ref and not hyp:
        return ErrorBreakdown(0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    if not ref:
        ins_w = len(hyp.split())
        ins_c = len(hyp)
        return ErrorBreakdown(float(ins_w), float(ins_c), 0, 0, ins_w, 0, 0, 0, 0, ins_c, 0, 0)

    if not hyp:
        del_w = len(ref.split())
        del_c = len(ref)
        return ErrorBreakdown(1.0, 1.0, 0, del_w, 0, 0, del_w, 0, del_c, 0, 0, del_c)

    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    ref_words = int(w.hits + w.substitutions + w.deletions)
    ref_chars = int(c.hits + c.substitutions + c.deletions)

    return ErrorBreakdown(
        wer=float(w.wer),
        cer=float(c.cer),
        substitutions=int(w.substitutions),
        deletions=int(w.deletions),
        insertions=int(w.insertions),
        hits=int(w.hits),
        ref_words=ref_words,
        char_substitutions=int(c.substitutions),
        char_deletions=int(c.deletions),
        char_insertions=int(c.insertions),
        char_hits=int(c.hits),
        ref_chars=ref_chars,
    )


def aggregate_corpus_metrics(breakdowns: list[ErrorBreakdown]) -> dict[str, float | int]:
    if not breakdowns:
        raise ValueError("breakdowns list must not be empty.")

    total_sub = sum(b.substitutions for b in breakdowns)
    total_del = sum(b.deletions for b in breakdowns)
    total_ins = sum(b.insertions for b in breakdowns)
    total_ref_words = sum(b.ref_words for b in breakdowns)

    total_csub = sum(b.char_substitutions for b in breakdowns)
    total_cdel = sum(b.char_deletions for b in breakdowns)
    total_cins = sum(b.char_insertions for b in breakdowns)
    total_ref_chars = sum(b.ref_chars for b in breakdowns)

    corpus_wer = float(total_ins) if total_ref_words == 0 else float((total_sub + total_del + total_ins) / total_ref_words)
    corpus_cer = float(total_cins) if total_ref_chars == 0 else float((total_csub + total_cdel + total_cins) / total_ref_chars)

    return {
        "corpus_wer": corpus_wer,
        "corpus_cer": corpus_cer,
        "substitutions": total_sub,
        "deletions": total_del,
        "insertions": total_ins,
        "ref_words": total_ref_words,
        "ref_chars": total_ref_chars,
        "utterances": len(breakdowns),
    }
