"""
Company check: spot questions about names that appear nowhere in the index.

This is a capital-letter heuristic, not entity recognition.  It misses names
typed in lowercase, and it does not stop the model from mixing up two companies
that are both in the index.
"""

from __future__ import annotations

import re

# Capitalised words that are not a company's distinguishing name
_NOT_NAMES = frozenset("""
a about after an and annual are as asu at audit balance board by can capital card cash
chief commission company consolidated consumer corp corporation could december did do does
earnings energy exchange executive fasb financial fiscal for form from gaap general group
had has have health holdings how i in inc incorporated income international is it item its
january february march april may june july august september october november limited llc
l.p llp ltd management member net new note notes of officer on operating or part plc report
revenue sec securities services should statements the their these this those to total u.s us
was were what when where which who why will with would
""".split())  # noqa: SIM905

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&.\-]*")


def question_names(question: str) -> list[str]:
    """Capitalised words in the question that look like part of a name."""
    names = []
    for word in _WORD.findall(question.replace("’", "'")):
        word = word.rstrip(".-")
        if word[:1].isupper() and len(word) > 1 and word.lower() not in _NOT_NAMES:
            names.append(word)
    return names


def unknown_name(question: str, documents: list[str]) -> str | None:
    """Return a name if the question has names and none of them are indexed."""
    names = question_names(question)
    if not names or not documents:
        return None
    corpus = "\n".join(documents)
    for name in names:
        # Case-sensitive, so the company "Valve" does not match a "valve" part
        if re.search(rf"\b(?:{re.escape(name)}|{re.escape(name.upper())})\b", corpus):
            return None
    return names[0]
