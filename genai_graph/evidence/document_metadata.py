"""Reusable contextual document role and filename-date helpers."""

import re
from datetime import date

from pydantic import BaseModel

from genai_graph.evidence.models import DocumentRole

_MONTHS = {
    m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)
}
_DATE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\d)(\d{1,2})[-.](\d{1,2})[-.](20\d{2})(?!\d)"), "dmy"),
    (re.compile(r"(?<!\d)(\d{1,2})-([A-Za-z]{3})[a-z]*-(20\d{2})(?!\d)"), "dMy"),
    (re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)"), "ymd"),
    (re.compile(r"(?<!\d)(\d{2})(\d{2})(20\d{2})(?!\d)"), "dmy"),
]


class RoleRule(BaseModel):
    """Assign a contextual role to documents whose filename matches a pattern."""

    pattern: str
    role: DocumentRole


def parse_filename_date(name: str) -> date | None:
    """Return the first plausible date found in a filename, or None."""
    for pattern, order in _DATE_PATTERNS:
        for match in pattern.finditer(name):
            a, b, c = match.groups()
            try:
                if order == "ymd":
                    return date(int(a), int(b), int(c))
                if order == "dMy":
                    month = _MONTHS.get(b[:3].lower())
                    if month:
                        return date(int(c), month, int(a))
                    continue
                return date(int(c), int(b), int(a))
            except ValueError:
                continue
    return None
