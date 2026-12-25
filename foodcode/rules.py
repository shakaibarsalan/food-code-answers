"""Sections and paragraphs, the way the Food Code numbers them."""

import re
from dataclasses import dataclass, field

LABEL_TEXT = r"[A-Z]{1,2}|\d{1,2}|[a-z]|i{1,3}|iv|vi{0,3}"
NO_CHANGE = "NO CHANGE"  # how the supplement marks text it leaves alone


@dataclass
class Paragraph:
    path: list[str]  # ["A", "2", "b"]; empty for the opening text of a section
    text: str
    page: int
    caption: str = ""
    capital: bool = True
    source: str = ""  # the document it was printed in, when that is not the edition itself

    @property
    def label(self) -> str:
        """As the Food Code writes it: (A)(2)(b), or the term itself for a definition."""
        return "".join(f"({p})" if re.fullmatch(LABEL_TEXT, p) else f'"{p}"' for p in self.path)


@dataclass
class Section:
    edition: str
    id: str
    title: str
    group: str
    page: int
    paragraphs: list[Paragraph] = field(default_factory=list)
