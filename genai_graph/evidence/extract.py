"""Shared text matching helpers for evidence evaluation."""

import re

from genai_graph.evidence.settings import ExtractionSettings as ExtractionSettings

_NORM_RE = re.compile(r"\w+", re.UNICODE)
_FRAGMENT_SPLIT_RE = re.compile(r"\s*(?:\||\.\.\.|…)\s*")


def normalize_for_match(text: str) -> str:
    """Lowercase word tokens joined by single spaces, ignoring punctuation."""
    return " ".join(_NORM_RE.findall(text.lower().replace("’", "'")))


def quote_in_record(quote: str, record_text: str) -> bool:
    """Check that the quote or ordered fragments appear after normalization."""
    normalized_quote = normalize_for_match(quote)
    if not normalized_quote:
        return False
    text = normalize_for_match(record_text)
    if normalized_quote in text:
        return True
    fragments = [f for f in (normalize_for_match(p) for p in _FRAGMENT_SPLIT_RE.split(quote)) if f]
    if len(fragments) < 2:
        return False
    pos = 0
    for fragment in fragments:
        found = text.find(fragment, pos)
        if found < 0:
            return False
        pos = found + len(fragment)
    return True
