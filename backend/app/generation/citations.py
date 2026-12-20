"""Citation handling.

The LLM is told to cite passages as [1], [2]... But an LLM is not trustworthy about following
formats, so we never take its citations on faith: every marker is checked against the passages
that were actually supplied, and invalid ones are removed.
"""

import re

# " [1]" or " [1, 2]" - the optional leading space is captured so removing a marker leaves no gap.
_MARKER = re.compile(r"(?P<space> ?)\[(?P<nums>\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


def extract_citations(text: str, source_count: int) -> tuple[str, list[int]]:
    """Return (text with invalid markers removed, sorted list of valid cited source numbers).

    Valid means 1..source_count. A marker mixing valid and invalid numbers keeps only the valid
    ones, e.g. "[1, 9]" with 3 sources becomes "[1]".
    """
    cited: set[int] = set()

    def repair(match: re.Match[str]) -> str:
        numbers = [int(n) for n in match.group("nums").split(",")]
        valid = [n for n in numbers if 1 <= n <= source_count]
        if not valid:
            return ""
        cited.update(valid)
        return f"{match.group('space')}[{', '.join(str(n) for n in valid)}]"

    return _MARKER.sub(repair, text), sorted(cited)


def strip_citations(text: str) -> str:
    """Remove all citation markers (used for chat history, whose numbers refer to old passages)."""
    return _MARKER.sub("", text)
