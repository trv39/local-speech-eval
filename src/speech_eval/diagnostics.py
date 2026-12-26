from __future__ import annotations

import re

_WORD_RE = re.compile(r"\S+")


def _norm_token(token: str) -> str:
    return re.sub(r"[^\w']", "", token.lower())


def detect_repetition_loop(
    text: str,
    min_ngram: int = 1,
    max_ngram: int = 8,
    min_repeats: int = 4,
) -> bool:
    """Detect consecutive repeated word n-grams typical of Whisper hallucination loops."""
    tokens = [_norm_token(t) for t in _WORD_RE.findall(text or "")]
    tokens = [t for t in tokens if t]
    n_tok = len(tokens)
    if n_tok < min_repeats:
        return False

    for ng in range(min_ngram, min(max_ngram, n_tok // min_repeats) + 1):
        i = 0
        while i <= n_tok - ng * min_repeats:
            phrase = tokens[i : i + ng]
            repeats = 1
            j = i + ng
            while j + ng <= n_tok and tokens[j : j + ng] == phrase:
                repeats += 1
                j += ng
            if repeats >= min_repeats:
                return True
            i += 1
    return False


def trim_repetition_loops(
    text: str,
    max_ngram: int = 8,
    max_consecutive_repeats: int = 2,
) -> str:
    """Collapse consecutive repeated n-grams (> max_consecutive_repeats) to a single occurrence."""
    if not text or not text.strip():
        return ""
    tokens = text.strip().split()
    if len(tokens) <= max_consecutive_repeats:
        return " ".join(tokens)

    changed = True
    while changed:
        changed = False
        n_tok = len(tokens)
        normed = [_norm_token(t) for t in tokens]
        for ng in range(1, min(max_ngram, n_tok // (max_consecutive_repeats + 1)) + 1):
            out: list[str] = []
            i = 0
            loop_found = False
            while i < n_tok:
                if i + ng * (max_consecutive_repeats + 1) <= n_tok:
                    phrase = normed[i : i + ng]
                    if any(phrase):
                        j = i + ng
                        repeats = 1
                        while j + ng <= n_tok and normed[j : j + ng] == phrase:
                            repeats += 1
                            j += ng
                        if repeats > max_consecutive_repeats:
                            out.extend(tokens[i : i + ng])
                            i = j
                            loop_found = True
                            continue
                out.append(tokens[i])
                i += 1
            if loop_found:
                tokens = out
                changed = True
                break
    return " ".join(tokens)
