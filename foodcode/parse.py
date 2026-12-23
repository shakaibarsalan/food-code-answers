"""Turn a Food Code PDF into sections and paragraphs.

The PDFs carry the structure in their type: headings are bold, defined terms are 9.5 pt small caps, the
P / Pf priority marks are 8 pt superscripts. Reading the type is far more reliable than guessing from
the plain text, where "3-501.16" at the start of a line may be a heading or half a cross-reference.
"""

import re
from dataclasses import dataclass, field, replace

import pdfplumber

from .source import DOCUMENTS, download

SECTION = re.compile(r"^(\d-\d{3,4}\.\d{2,3})\s+(\S.*)$")
GROUP = re.compile(r"^(\d{1,2}-\d{1,4})\s+(\S.*)$")
LABEL_TEXT = r"[A-Z]{1,2}|\d{1,2}|[a-z]|i{1,3}|iv|vi{0,3}"
LABEL = re.compile(r"^\( ?([A-Z]{1,2}|\d{1,2}|[a-z]{1,4})\)\s*(?=[A-Z0-9*\"“‘<≥])")
DEFINITION = re.compile(r"^[\"“](.+?)[\"”]\s+(?:\([A-Z]+\) )?(?:means|has the meaning|is the|includes)\b")
PLAIN_TITLES = {"Food Safety Management System", "Reduced Oxygen Packaging"}  # printed without bold
PAGE_FURNITURE = re.compile(
    r"^(This page is intentionally left blank\.|FDA Food Code 20\d\d\b.*"
    r"|Supplement to the 2022 Food Code|\d{1,3}|Chapter \d - \d+)$"
)
NO_CHANGE = "NO CHANGE"

# Defined terms are printed in small caps. These are the ones that are not ordinary lower-case words.
ACRONYMS = {"HACCP", "CFR", "USDA", "FFDCA", "FIFRA", "WARNING", "CHANGE", "EPA", "FDA", "CIP"}
ACRONYMS |= {"PIC", "NSF", "ANSI", "ASTM", "FSIS", "TCS", "STEC", "UV", "NSSP"}
SPECIAL = {"E": "E", "PH": "pH", "AW": "aw", "MG/L": "mg/L", "ESCHERICHIA": "Escherichia", "SHIGA": "Shiga"}


@dataclass
class Line:
    page: int
    x: float
    text: str
    bold: bool
    italic: bool
    row: bool  # part of a table: columns are separated by " | "
    raw: str  # before small caps were lowered, to tell a label from a wrapped cross-reference
    first_bold: bool = False
    some_bold: bool = False
    capital: bool = False  # the printed line starts with a capital letter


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


def _lower(word: str) -> str:
    """Small caps to ordinary case, keeping acronyms and the punctuation around them."""
    return re.sub(
        r"[A-Z][A-Z/]*",
        lambda m: SPECIAL.get(m[0]) or (m[0] if m[0] in ACRONYMS else m[0].lower()),
        word,
    )


def _tidy(text: str) -> str:
    text = text.replace("*", "").replace("\u00a0", " ").replace("\ufffe", "-")
    text = re.sub(r"(\d)\s*[oº˚]\s?([CF])\b", r"\1°\2", text)
    text = re.sub(r"\(\s+(\w+)\)", r"(\1)", text)
    text = text.replace("[P]H", "pH").replace("mg/l", "mg/L")
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _write(row: list[dict]) -> tuple[str, str]:
    """One printed line, as readable text and as printed."""
    text, raw, end = "", "", None
    for word in row:
        piece = raw_piece = word["text"]
        if word["size"] <= 8.6:
            mark = piece.strip(",.;")
            if mark in {"P", "Pf", "PF", "C"}:
                piece = piece.replace(mark, f"[{mark[:1]}f]" if len(mark) == 2 else f"[{mark}]")
                end = None if end is None else end - 2  # always set off by a space
            elif mark.isdigit():
                continue  # footnote number
        elif word["size"] < 9.7 and piece.upper() == piece:
            piece = _lower(piece)
            if text and re.search(r"(?<!spp)[.:] (\[\w+\] ?)?$", text + " "):
                piece = piece[:1].upper() + piece[1:]
        gap = 0 if end is None else word["x0"] - end
        if text and gap > 1:
            text, raw = text + " ", raw + " "
        text, raw, end = text + piece, raw + raw_piece, word["x1"]
    return _tidy(text), _tidy(raw)


def _rows(words: list[dict]) -> list[list[dict]]:
    """Group words into printed lines. Superscripts sit up to 5 pt high; lines are 13 pt apart or more."""
    rows: list[list[dict]] = []
    for word in sorted(words, key=lambda w: (round(w["bottom"]), w["x0"])):
        word["middle"] = (word["top"] + word["bottom"]) / 2
        for row in reversed(rows[-3:]):
            if abs(row[0]["middle"] - word["middle"]) < 5.5:
                row.append(word)
                break
        else:
            rows.append([word])
    for row in rows:
        row.sort(key=lambda w: w["x0"])
    return sorted(rows, key=lambda r: r[0]["middle"])


def _inside(word: dict, box: tuple) -> bool:
    x, y = (word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _table_lines(table, words: list[dict], number: int) -> list[Line]:
    """Read a ruled table cell by cell, so a cell that wraps stays one cell."""
    lines = []
    for row in table.rows:
        cells = []
        for box in row.cells:
            if box is not None:
                inside = [w for w in words if _inside(w, box)]
                cells.append(_tidy(" ".join(_write(r)[0] for r in _rows(inside))))
        if any(cells):
            text = " | ".join(c for c in cells if c)
            text = re.sub(r"[A-Z/]{4,}", lambda m: _lower(m[0]), text)
            lines.append(Line(number, table.bbox[0], text, False, False, True, text))
    return lines


def _lines(page, number: int, ruled_tables: bool) -> list[Line]:
    words = page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False, x_tolerance=1.5)
    found = page.find_tables() if ruled_tables else []  # the supplement only has decorative boxes
    tables = [t for t in found if len(t.rows) > 1 and len(t.rows[-1].cells) > 1]
    placed: list[tuple[float, Line]] = []
    for table in tables:
        for line in _table_lines(table, words, number):
            placed.append((table.bbox[1], line))
        words = [w for w in words if not _inside(w, table.bbox)]

    for row in _rows(words):
        body = [w for w in row if w["size"] > 8.6]
        if not body:
            continue
        text, raw = _write(row)
        fonts = [w["fontname"] for w in body]
        line = Line(
            page=number,
            x=body[0]["x0"],
            text=text,
            raw=raw,
            bold=all("Bold" in f for f in fonts),
            italic=all("Italic" in f for f in fonts),
            row=False,
            first_bold="Bold" in fonts[0],
            some_bold=any("Bold" in f for f in fonts),
            capital=bool(re.match(r"(\(\w+\)\s*)?\*?[A-Z]", raw)),
        )
        placed.append((row[0]["middle"], line))
    lines = [line for _, line in sorted(placed, key=lambda item: item[0])]
    while lines and PAGE_FURNITURE.match(lines[0].raw):
        lines.pop(0)
    while lines and PAGE_FURNITURE.match(lines[-1].raw):
        lines.pop()
    return lines


def _term(printed: str) -> str:
    words = _tidy(printed).strip(" .").split()
    return " ".join(_lower(w) if w.isupper() and len(w) > 3 else w for w in words)


def _level(label: str, path: list[str]) -> int:
    if label.isupper():
        return 0
    if label.isdigit():
        return 1
    if len(path) >= 3 and label in {"i", "ii", "iii", "iv", "v", "vi"} and path[2] != "h":
        return 3
    return 2


def _follows(label: str, level: int, path: list[str]) -> bool:
    """True if this label is the next one in the list. Anything else is a cross-reference that wrapped."""
    if len(path) < level and level != 1:
        return False
    before = path[level] if len(path) > level else None
    if before is None:
        return label in {"A", "1", "a", "i"}
    if label.isdigit():
        return int(label) == int(before) + 1
    if level == 3:
        order = ["i", "ii", "iii", "iv", "v", "vi"]
        return order.index(label) == order.index(before) + 1
    return len(label) == 1 and len(before) == 1 and ord(label) == ord(before) + 1


def _join(text: str, line: Line, previous_row: bool) -> str:
    if not text:
        return line.text
    if line.row or previous_row:
        return f"{text}\n{line.text}"
    if text.endswith("-") and not text.endswith(" -"):
        return text + line.text
    return f"{text} {line.text}"


# Slips in the printed documents that would otherwise lose a heading or a cross-reference.
MISPRINTS = {
    "402.11 Allowed at Reasonable Times": "8-402.11 Allowed at Reasonable Times",
    "2201.12(": "2-201.12(",
    "TIME/TEMPERATURE CONTROL FOR SAFETY FOOD": "time/temperature control for safety food",
    "TCS FOOD": "TCS food",
    "1) When both the dealer and harvester": "(1) When both the dealer and harvester",
}


def _correct(line: Line) -> Line:
    for wrong, right in MISPRINTS.items():
        if re.search(rf"(^|\s){re.escape(wrong)}", line.raw):
            line.raw, line.text = line.raw.replace(wrong, right), line.text.replace(wrong, right)
    return line


def read_lines(name: str) -> list[Line]:
    doc = DOCUMENTS[name]
    with pdfplumber.open(download(name)) as pdf:
        return [
            _correct(line)
            for n in range(doc.first_page, doc.last_page)
            for line in _lines(pdf.pages[n], n + 1, ruled_tables=not name.endswith("supplement"))
        ]


NEXT = {"i": "ii", "ii": "iii", "iii": "iv", "iv": "v"}


def _split_inline(paragraph: Paragraph) -> list[Paragraph]:
    """Some lists are printed inside the line: "shall: (1) be cleaned; and (2) be dried"."""
    done, rest = [], paragraph
    while True:
        path = rest.path
        if not path or not re.fullmatch(LABEL_TEXT, path[-1]):
            break
        last = path[-1]
        after = (
            NEXT.get(last)
            if len(path) > 3
            else (str(int(last) + 1) if last.isdigit() else chr(ord(last[0]) + 1))
        )
        child = {1: "1", 2: "a", 3: "i"}.get(len(path))
        found = None
        for label, new in ((child, [*path, child]), (after, [*path[:-1], after])):
            if label is None:
                continue
            start = r"(?<=:) " if label == child else r"(?<=[;,.\]]) (?:(?:and|or) )?"
            match = re.search(rf"({start})(?:\({label}\) )+(?=[^\s–-])", rest.text)
            if match and (found is None or match.start() < found[0].start()):
                found = match, new
        if found is None:
            break
        match, new = found
        joining = match[1].strip()
        head = f"{rest.text[: match.start()]} {joining}".strip()
        tail = rest.text[match.end() :].strip()
        done.append(replace(rest, text=head))
        rest = replace(rest, path=new, text=tail[:1].upper() + tail[1:], caption="")
    return [*done, rest]


def parse(name: str, lines: list[Line] | None = None) -> list[Section]:
    lines = lines if lines is not None else read_lines(name)
    supplement = name.endswith("supplement")
    sections: list[Section] = []
    group = caption = ""
    current: Section | None = None
    title_open = previous_row = group_open = False

    for line in lines:
        heading = SECTION.match(line.raw) if line.first_bold else None
        if heading and re.match(r"[A-Z\"“]", heading[2]):
            current = Section(name, heading[1], _tidy(heading[2]), group, line.page)
            sections.append(current)
            title_open, previous_row = True, False
            continue
        wrapped = line.some_bold or line.x > 140
        if title_open and wrapped and not current.title.endswith(".") and not GROUP.match(line.raw):
            current.title = _join(current.title, line, False)
            continue
        title_open = False

        if line.bold and re.match(r"Chapter \d", line.raw):
            current = None
            continue
        if line.bold and GROUP.match(line.raw):
            group, current, group_open = line.text, None, True
            continue
        if group_open and line.bold and not line.italic:
            group = f"{group} {line.text}"
            continue
        group_open = False
        defining = current is not None and current.id == "1-201.10"  # no margin notes there, only tables
        margin_note = line.x < 100 and not supplement and not line.row and not defining
        if supplement and line.bold and re.match(r"^(Amend|Add)", line.raw):
            current = None  # an instruction to the reader, not a rule
            if "1-201.10" in line.raw:  # the definitions come without a section heading of their own
                current = Section(name, "1-201.10", "", "", line.page)
                sections.append(current)
            continue
        if margin_note and previous_row and not line.bold and not line.italic:
            current.paragraphs[-1].text += f"\n{line.text}"  # a note under a table
            continue
        if (line.bold and line.italic and not line.row) or margin_note:
            if supplement and defining:
                continue  # the rest of the instruction
            if supplement and current is None:
                continue
            caption = f"{caption} {line.text}".strip()
            if re.search(r"parts:$", caption, re.I):  # the list of parts that opens a chapter
                caption = ""
            continue
        if current is None:
            continue

        paragraphs = current.paragraphs
        if defining and not line.row and not line.raw.startswith("Table"):
            meaning = DEFINITION.match(line.raw)
            title = line.bold and line.x < 150 and line.raw.endswith(".")
            title = title or (line.first_bold and "(formerly" in line.raw)
            title = title or line.raw in PLAIN_TITLES
            if meaning or title:
                if title and line.bold and paragraphs and paragraphs[-1].path and not paragraphs[-1].text:
                    paragraphs[-1].path = [_term(f"{paragraphs[-1].path[0]} {line.raw}")]
                    continue
                term = _term(meaning[1] if meaning else line.raw.split("(formerly")[0])
                paragraphs.append(
                    Paragraph([term], line.text if meaning or "(formerly" in line.raw else "", line.page)
                )
                previous_row = False
                continue

        label = LABEL.match(line.raw)
        if label:
            path = paragraphs[-1].path if paragraphs else []
            level = _level(label[1], path)
            if _follows(label[1], level, path) or (supplement and level <= len(path)):
                text = re.sub(r"^\( ?\w+\)\s*", "", line.text)
                parent = path[:level] if len(path) >= level else []
                paragraphs.append(Paragraph([*parent, label[1]], text, line.page, caption, line.capital))
                caption, previous_row = "", line.row
                continue
        if not paragraphs or (caption and not previous_row):
            paragraphs.append(Paragraph([], line.text, line.page, caption, line.capital))
            caption = ""
        else:
            paragraphs[-1].text = _join(paragraphs[-1].text, line, previous_row)
        previous_row = line.row
    for section in sections:
        section.title = re.sub(r"\b[A-Z]{5,}\b(?! Plan)", lambda m: m[0].capitalize(), section.title)
        for paragraph in section.paragraphs:
            paragraph.text = re.sub(r"\b[A-Z]{5,}\b", lambda m: _lower(m[0]), paragraph.text)
            paragraph.text = re.sub(r"(?<=[;,.])(Pf|P)$", r" [\1]", paragraph.text)
            if paragraph.text and paragraph.capital:
                paragraph.text = paragraph.text[:1].upper() + paragraph.text[1:]
        printed = {p.label for p in section.paragraphs}
        split = []
        for paragraph in section.paragraphs:
            parts = _split_inline(paragraph)
            clash = any(p.label in printed for p in parts[1:])
            split += [paragraph] if clash else parts
        section.paragraphs = split
    return sections
