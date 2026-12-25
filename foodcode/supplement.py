"""Apply the Supplement to the 2022 Food Code.

The Supplement prints each amended section and writes "NO CHANGE" where it leaves the 2022 text alone.
So there are two cases. A section without that mark is a full replacement. In a section with it, the
printed paragraphs replace or join the 2022 ones and everything else stays.
"""

import copy
import re

from .rules import NO_CHANGE, Paragraph, Section

MARK = re.compile(r"\s*(\(\w\) – \(\w\) ?)?…?\s*NO CHANGE\s*…?\s*")
ROMAN = ["i", "ii", "iii", "iv", "v", "vi"]


def section_key(section_id: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", section_id))


def _label_key(label: str, level: int) -> tuple:
    if level == 0:
        return (len(label) if len(label) < 3 else 3, label.lower())
    if label.isdigit():
        return (int(label),)
    return (ROMAN.index(label) if level == 3 else ord(label[0]),)


def _path_key(path: list[str]) -> list[tuple]:
    return [_label_key(label, level) for level, label in enumerate(path)]


def _same(a: list[str], b: list[str]) -> bool:
    return [x.lower() for x in a] == [x.lower() for x in b]


def _under(path: list[str], top: list[str]) -> bool:
    return len(path) >= len(top) and _same(path[: len(top)], top)


def _amend(base: Section, change: Section) -> Section:
    result = copy.deepcopy(base)
    partial = any(NO_CHANGE in p.text for p in change.paragraphs)
    if not partial:
        result.paragraphs = copy.deepcopy(change.paragraphs)
        result.title = change.title or base.title
        return result

    if change.title:
        result.title = change.title
    for new in change.paragraphs:
        keeps_children = any(NO_CHANGE in p.text for p in change.paragraphs if _under(p.path, new.path))
        text = MARK.sub(" ", new.text).strip()
        if not text and not any(_under(p.path, new.path) and p is not new for p in change.paragraphs):
            continue  # "(e) NO CHANGE"
        old = next((p for p in result.paragraphs if _same(p.path, new.path)), None)
        if new.path and not keeps_children:
            result.paragraphs = [p for p in result.paragraphs if p is old or not _under(p.path, new.path)]
        if old is not None:
            if text:
                old.text, old.page, old.caption = text, new.page, new.caption or old.caption
                old.source = "2022-supplement"
        else:
            added = Paragraph(list(new.path), text, new.page, new.caption, new.capital, "2022-supplement")
            key = _path_key(new.path)
            at = next(
                (i for i, p in enumerate(result.paragraphs) if p.path and _path_key(p.path) > key),
                len(result.paragraphs),
            )
            result.paragraphs.insert(at, added)
    return result


def apply(base: list[Section], supplement: list[Section]) -> list[Section]:
    changes = {s.id: s for s in supplement}
    for section in supplement:
        for paragraph in section.paragraphs:
            paragraph.source = "2022-supplement"
    merged = [_amend(s, changes.pop(s.id)) if s.id in changes else copy.deepcopy(s) for s in base]
    for new in changes.values():  # sections that did not exist in 2022
        new = copy.deepcopy(new)
        merged.append(new)
    merged.sort(key=lambda s: section_key(s.id))
    for section in merged:
        section.edition = "2022-amended"
    return merged
