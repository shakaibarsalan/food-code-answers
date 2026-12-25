"""How does the same rule read in the other editions? Plain comparison, no model.

Which edition applies depends on the state, so a cited rule comes with a note when it was reworded.
Spelling, hyphens and "four" against "4" do not count as a change.
"""

import difflib
import re
from functools import cache

from .checks import RULE, _digits
from .passages import EDITIONS, load
from .rules import Section

UNSPELLED = {
    "can not": "cannot",
    "in excess of": "over",
    "by the use of": "using",
    "through the use of": "by",
}


@cache
def sections(edition: str) -> dict[str, Section]:
    return {s.id: s for s in load(edition)}


def paragraph(edition: str, rule: str) -> str | None:
    """The text of one rule with everything under it, or None if this edition does not have it."""
    match = RULE.search(rule)
    if match is None or match[1] not in sections(edition):
        return None
    section, label = sections(edition)[match[1]], match[2]
    parts = [p for p in section.paragraphs if not label or p.label.startswith(label)]
    if not parts:
        return None
    return "\n".join(f"{p.label[len(label) :]} {p.text}".strip() for p in parts)


def _words(text: str) -> list[str]:
    text = _digits(re.sub(r"\[(P|Pf|C)\]", "", text).lower().replace("-", " ") + " ")
    for old, new in UNSPELLED.items():
        text = text.replace(old, new)
    return re.findall(r"[a-z0-9°%.<>≤≥]*[a-z0-9°%<>≤≥]", text)


def compare(rule: str, edition: str) -> list[dict]:
    """One entry per other edition: "same", "changed", or "missing"."""
    own = paragraph(edition, rule)
    result = []
    for other in EDITIONS:
        if other == edition or own is None:
            continue
        theirs = paragraph(other, rule)
        if theirs is None:
            result.append({"edition": other, "change": "missing", "text": ""})
            continue
        same = _words(own) == _words(theirs)
        result.append(
            {"edition": other, "change": "same" if same else "changed", "text": "" if same else theirs}
        )
    return result


def changed_sections(old: str, new: str) -> dict[str, list[str]]:
    """Section numbers that were added, removed or reworded between two editions."""
    before, after = sections(old), sections(new)
    both = [n for n in before if n in after]
    return {
        "added": [n for n in after if n not in before],
        "removed": [n for n in before if n not in after],
        "changed": [n for n in both if _words(paragraph(old, n)) != _words(paragraph(new, n))],
    }


def number_changes(old: str, new: str) -> list[tuple[str, str, str]]:
    """Paragraphs where a number or a unit differs. This is how the lost table heading was found."""
    found = []
    for number, section in sections(old).items():
        if number not in sections(new):
            continue
        after = {p.label: p.text for p in sections(new)[number].paragraphs}
        for p in section.paragraphs:
            if p.label not in after:
                continue
            a, b = _measures(p.text), _measures(after[p.label])
            if a != b:
                gone = " ".join(x for x in a if a.count(x) > b.count(x))
                come = " ".join(x for x in b if b.count(x) > a.count(x))
                found.append((f"{number}{p.label}", gone, come))
    return found


def _measures(text: str) -> list[str]:
    units = r"minutes?|seconds?|hours?|days?|years?|months?|inch(?:es)?|percent|lux|°[cf]"
    text = RULE.sub(" ", _digits(text.lower() + " "))
    return re.findall(rf"\d+(?:\.\d+)?|{units}", text)


def similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _words(a), _words(b), autojunk=False).ratio()
