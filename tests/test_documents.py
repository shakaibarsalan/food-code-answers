"""The committed text has to say what the PDFs say. These read data/sections, not the PDFs."""

import re

import pytest

from foodcode import passages, supplement
from foodcode.parse import Paragraph, Section

EDITIONS = {name: {s.id: s for s in passages.load(name)} for name in passages.EDITIONS}


def text(edition, section, *path):
    for p in EDITIONS[edition][section].paragraphs:
        if p.path == list(path):
            return p.text
    raise AssertionError(f"{edition} {section} has no paragraph {path}")


def test_every_section_is_there():
    # The PDFs' own bookmarks list 396 and 404 sections; the definitions add one to the first count.
    assert {name: len(sections) for name, sections in EDITIONS.items()} == {
        "2022": 397,
        "2022-amended": 401,
        "2026": 404,
    }


def test_definitions_sit_under_their_own_terms():
    terms = {
        name: {
            p.path[0].lower()
            for p in sections["1-201.10"].paragraphs
            if len(p.path[0:1]) and len(p.path[0]) > 2
        }
        for name, sections in EDITIONS.items()
    }
    assert {name: len(t) for name, t in terms.items()} == {"2022": 119, "2022-amended": 124, "2026": 125}
    assert terms["2022"] < terms["2022-amended"] < terms["2026"]
    assert terms["2026"] - terms["2022-amended"] == {"mobile food establishment"}
    main = "Time/temperature control for safety food"
    assert "to limit pathogenic microorganism growth" in text("2026", "1-201.10", main, "1")


def test_no_section_is_empty_or_unnamed():
    for sections in EDITIONS.values():
        for section in sections.values():
            assert section.title, section.id
            assert section.paragraphs, section.id
            said = " ".join(p.text for p in section.paragraphs)
            assert len(said) > 20 or said.strip(".") == "Reserved", section.id


def test_paragraph_labels_are_unique_inside_a_section():
    for sections in EDITIONS.values():
        for section in sections.values():
            labels = [p.label for p in section.paragraphs if p.label]
            assert len(labels) == len(set(labels)), section.id


def test_small_caps_and_page_furniture_do_not_leak():
    for name, sections in EDITIONS.items():
        for section in sections.values():
            for p in section.paragraphs:
                assert "intentionally left blank" not in p.text, (name, section.id)
                assert "NO CHANGE" not in p.text, (name, section.id)
                assert not re.search(r"\b(FOOD|EQUIPMENT|UTENSILS?|EMPLOYEES?)\b", p.text), (name, section.id)


def test_cold_holding_reads_as_printed():
    assert text("2026", "3-501.16", "A", "2").startswith("At 5°C (41°F) or less")


def test_tables_keep_their_rows():
    roast = text("2022", "3-401.11", "B", "1")
    assert "54.4 (130) | 112" in roast
    assert "63.9 (147) | 134" in roast


def test_the_seconds_heading_is_missing_from_the_2026_roast_table():
    assert "Time in Seconds" in text("2022", "3-401.11", "B", "1")
    assert "Time in Seconds" not in text("2026", "3-401.11", "B", "1")
    roast = [p for p in passages.all_passages(["2026"]) if p.section == "3-401.11" and "(B)(1)" in p.labels]
    assert len(roast) == 1 and "134 seconds" in roast[0].note


def test_supplement_replaces_what_it_prints_and_keeps_the_rest():
    before, after = EDITIONS["2022"]["2-201.13"], EDITIONS["2022-amended"]["2-201.13"]
    old = {p.label: p.text for p in before.paragraphs}
    new = {p.label: p.text for p in after.paragraphs}
    assert new["(A)"] == old["(A)"]  # printed as NO CHANGE
    assert new["(E)(1)"] != old["(E)(1)"]


def test_supplement_adds_sections_and_definitions():
    assert "4-1001.11" not in EDITIONS["2022"]
    assert "4-1001.11" in EDITIONS["2022-amended"]
    terms = {p.path[0] for p in EDITIONS["2022-amended"]["1-201.10"].paragraphs if p.path}
    assert "Disinfection" in terms


def make(section_id, *paragraphs):
    return Section("2022", section_id, "Title.", "", 1, [Paragraph(list(p), t, 1) for p, t in paragraphs])


def test_supplement_merge_rules():
    base = make("1-1.1", ("", "Lead"), ("A", "old a"), ("B", "old b"), ("C", "old c"))
    change = make("1-1.1", ("", "Lead …NO CHANGE…"), ("B", "new b"), ("D", "new d"))
    [merged] = supplement.apply([base], [change])
    assert [(p.label, p.text) for p in merged.paragraphs] == [
        ("", "Lead"),
        ("(A)", "old a"),
        ("(B)", "new b"),
        ("(C)", "old c"),
        ("(D)", "new d"),
    ]
    [replaced] = supplement.apply([base], [make("1-1.1", ("A", "only this"))])
    assert [p.text for p in replaced.paragraphs] == ["only this"]


@pytest.mark.parametrize("edition", passages.EDITIONS)
def test_passages_cover_every_paragraph_once(edition):
    cut = passages.all_passages([edition])
    assert len({p.id for p in cut}) == len(cut)
    for section in EDITIONS[edition].values():
        printed = [p.label for p in section.paragraphs if p.label]
        covered = [label for p in cut if p.section == section.id for label in p.labels]
        assert set(covered) <= set(printed)
        body = "\n".join(p.text for p in cut if p.section == section.id)
        for p in section.paragraphs:
            assert p.text in body or p.text.strip(".") == "Reserved", (section.id, p.label)


def test_a_piece_repeats_the_sentence_it_depends_on():
    piece = next(p for p in passages.all_passages(["2026"]) if p.id == "2026/2-103.11(D)")
    assert piece.text.startswith("The person in charge") or "ensure" in piece.text.split("\n")[0]
    assert "handwashing" in piece.text
