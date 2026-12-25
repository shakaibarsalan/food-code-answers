"""Cut sections into the pieces that get searched.

A short section stays whole. A long one is cut at its own paragraphs, (A), (B) and so on, and each piece
repeats the opening words it depends on: "(2) At 5°C (41°F) or less" means nothing without the sentence
above it. Every definition is its own piece.
"""

import json
import re
from dataclasses import asdict, dataclass

from .rules import Paragraph, Section
from .source import ROOT

SECTIONS_DIR = ROOT / "data" / "sections"
EDITIONS = {
    "2022": "Food Code 2022",
    "2022-amended": "Food Code 2022 with its supplement",
    "2026": "Food Code 2026",
}
TARGET = 230  # words
LIMIT = 330


@dataclass
class Passage:
    edition: str
    section: str
    title: str
    group: str
    labels: list[str]  # the paragraphs in this piece, as they would be cited
    page: int
    source: str  # which PDF the page number belongs to
    text: str
    note: str = ""

    @property
    def id(self) -> str:
        first = self.labels[0] if self.labels else ""
        return f"{self.edition}/{self.section}{first}"

    @property
    def search_text(self) -> str:
        """What gets embedded and indexed: no priority marks, with the headings it sits under."""
        text = re.sub(r"\s*\[(P|Pf|C)\]", "", self.text)
        return f"{self.title} {self.group}\n{text}"


def _write(paragraph: Paragraph) -> str:
    caption = f"{paragraph.caption}: " if paragraph.caption else ""
    if not paragraph.path:
        return caption + paragraph.text
    if not paragraph.text:  # a defined term with its meaning split into (1), (2)
        return f"{paragraph.path[-1]}:"
    label = f"({paragraph.path[-1]}) " if paragraph.label.endswith(")") else ""
    return f"{'  ' * (len(paragraph.path) - 1)}{caption}{label}{paragraph.text}".rstrip()


def _words(paragraphs: list[Paragraph]) -> int:
    return sum(len(p.text.split()) for p in paragraphs)


def _split(paragraphs: list[Paragraph], depth: int) -> list[list[Paragraph]]:
    """Group consecutive paragraphs by their label at this depth."""
    groups: list[list[Paragraph]] = []
    for p in paragraphs:
        same = groups and len(p.path) > depth and groups[-1][0].path[: depth + 1] == p.path[: depth + 1]
        if same:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def _pieces(paragraphs: list[Paragraph], opening: list[Paragraph], depth: int):
    """Yield (opening, paragraphs) pairs small enough to search."""
    if _words(opening + paragraphs) <= LIMIT:
        yield opening, paragraphs
        return
    lead = [p for p in paragraphs if len(p.path) <= depth]
    rest = paragraphs[len(lead) :]
    if not rest:
        yield opening, paragraphs
        return
    opening = opening + lead
    batch: list[Paragraph] = []
    for group in _split(rest, depth):
        if _words(opening + group) > LIMIT:
            if batch:
                yield opening, batch
                batch = []
            yield from _pieces(group, opening, depth + 1)
        elif depth and _words(opening + batch + group) <= TARGET:
            batch += group
        else:
            if batch:
                yield opening, batch
            batch = group
    if batch:
        yield opening, batch


def cut(section: Section, slips: list[dict]) -> list[Passage]:
    passages = []
    if section.id == "1-201.10":
        parts = [([], group) for group in _split([p for p in section.paragraphs if p.path], 0)]
    else:
        parts = list(_pieces(section.paragraphs, [], 0))
    for opening, body in parts:
        labels = [p.label for p in body if p.label]
        notes = [
            s["note"]
            for s in slips
            if (s["edition"], s["section"]) == (section.edition, section.id)
            and any(p.path == s["path"] for p in body)
        ]
        first = body[0]
        passages.append(
            Passage(
                edition=section.edition,
                section=section.id,
                title=section.title,
                group=section.group,
                labels=labels,
                page=first.page,
                source=first.source or section.edition.removesuffix("-amended"),
                text="\n".join(_write(p) for p in opening + body),
                note=" ".join(notes),
            )
        )
    return passages


def save(sections: list[Section]) -> None:
    SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SECTIONS_DIR / f"{sections[0].edition}.jsonl", "w", encoding="utf-8") as out:
        for section in sections:
            out.write(json.dumps(asdict(section), ensure_ascii=False) + "\n")


def load(edition: str) -> list[Section]:
    sections = []
    with open(SECTIONS_DIR / f"{edition}.jsonl", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            row["paragraphs"] = [Paragraph(**p) for p in row["paragraphs"]]
            sections.append(Section(**row))
    return sections


def all_passages(editions=tuple(EDITIONS)) -> list[Passage]:
    slips = json.loads((ROOT / "data" / "known_slips.json").read_text(encoding="utf-8"))
    cuts = [p for edition in editions for section in load(edition) for p in cut(section, slips)]
    return [p for p in cuts if p.text.strip(".") != "Reserved"]  # numbered, but nothing to say yet
