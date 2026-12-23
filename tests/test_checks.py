"""The last gate before an answer goes out."""

import pytest

from foodcode import checks, passages
from foodcode.search import Hit

BY_ID = {p.id: p for p in passages.all_passages(["2026", "2022"])}


def hit(passage_id):
    p = BY_ID[passage_id]
    return Hit(p.id, p.edition, p.section, p.title, p.group, p.labels, p.page, p.source, p.text, p.note, "")


POULTRY = hit("2026/3-401.11(A)")
HOLDING = hit("2026/3-501.16(A)")
CHLORINE = hit("2022/4-501.114(A)")


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("165°F", {(165, "f")}),
        ("74°C (165°F)", {(74, "c"), (165, "f")}),
        ("165 degrees Fahrenheit", {(165, "f")}),
        ("four hours", {(4, "hour")}),
        ("7 calendar days", {(7, "day")}),
        ("50 to 99 ppm", {(50, "ppm"), (99, "ppm")}),
        ("6-inch legs", {(6, "inch")}),
        ("1,500 ppm", {(1500, "ppm")}),
        ("see 3-501.16", set()),
        ("a food service", set()),
    ],
)
def test_measurements(text, wanted):
    assert checks.measurements(text) == wanted


def test_a_right_answer_passes():
    assert checks.problems("Cook chicken to 165°F.", ["3-401.11(A)(3)"], [POULTRY, HOLDING]) == []


def test_a_wrong_number_is_caught():
    [problem] = checks.problems("Cook chicken to 160°F.", ["3-401.11(A)(3)"], [POULTRY])
    assert "160 f" in problem


def test_a_right_number_with_the_wrong_unit_is_caught():
    assert checks.problems("Hold it at 41°C.", ["3-501.16(A)(2)"], [HOLDING])


def test_a_rule_that_was_not_read_is_caught():
    [problem] = checks.problems("Keep it cold.", ["3-501.99(A)"], [HOLDING])
    assert "not in the passages" in problem
    assert checks.problems("Keep it cold.", ["3-501.16(Z)"], [HOLDING])


def test_a_number_from_an_uncited_passage_is_caught():
    assert checks.problems("Keep it at 41°F.", ["3-401.11(A)(3)"], [POULTRY, HOLDING])


def test_no_citation_is_a_problem():
    assert checks.problems("Yes.", [], [HOLDING]) == ["The answer cites no rule."]


def test_numbers_in_tables_count():
    assert checks.problems("At 50 ppm the water must be 100°F.", ["4-501.114(A)"], [CHLORINE]) == []


def test_the_question_may_be_echoed():
    assert checks.problems("No, 50°F is too warm.", ["3-501.16(A)(2)"], [HOLDING], "is 50F ok?") == []


def test_definitions_are_cited_by_term():
    allergens = hit('2026/1-201.10"Major Food Allergen"')
    assert checks.find_rule("Major food allergen", [HOLDING, allergens]) is allergens
    assert checks.find_rule('1-201.10"Major Food Allergen"', [allergens]) is allergens
