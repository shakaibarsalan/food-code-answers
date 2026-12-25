"""The grader decides what the README claims, so it gets tests of its own."""

import pytest

from evals.answers import grade, says
from evals.questions import Question, load, matches
from foodcode import passages
from foodcode.checks import _digits
from foodcode.editions import paragraph
from foodcode.flow import Answer


@pytest.mark.parametrize(
    ("fact", "text", "wanted"),
    [
        ("165", "cook it to 74°c (165°f).", True),
        ("165", "cook it to 1650 degrees", False),
        ("3", "a sink with 3 compartments", True),
        ("3", "see 3-501.16", False),
        ("3", "as in (a)(3)", False),
        ("7", "no more than 7 days", True),
        ("7", "7.5 cm", False),
        ("written", "you need a written policy", True),
    ],
)
def test_says(fact, text, wanted):
    assert says(fact, text) is wanted


def question(**changes):
    values = {"id": "q", "split": "dev", "edition": "2026", "question": "?", "rules": ["3-501.16(A)(2)"]}
    return Question(**(values | {"facts": [["41"]], "yes": None} | changes))


def answer(text, *rules, status="answered"):
    return Answer("?", "2026", status, text, [{"rule": r} for r in rules])


def result(q, a):
    return grade(q, a)["result"]


def test_grades():
    q = question()
    assert result(q, answer("Keep it at 41°F or less.", "3-501.16(A)(2)")) == "right"
    assert result(q, answer("Keep it at 41°F or less.", "3-501.16(A)")) == "right"
    assert result(q, answer("Keep it at 41°F or less.", "3-501.14(A)")) == "wrong rule"
    assert result(q, answer("Keep it at 45°F or less.", "3-501.16(A)(2)")) == "wrong"
    assert result(q, answer("", status="not_confirmed")) == "gave up"


def test_yes_and_no_are_checked():
    q = question(facts=[], yes=False)
    assert result(q, answer("No, you cannot.", "3-501.16(A)(2)")) == "right"
    assert result(q, answer("Yes, you can.", "3-501.16(A)(2)")) == "wrong"
    assert result(q, answer("You cannot.", "3-501.16(A)(2)")) == "wrong"


def test_questions_the_code_does_not_cover():
    q = question(rules=[], facts=[])
    assert result(q, answer("Not covered.", status="not_in_code")) == "right"
    assert result(q, answer("It costs $300.", "8-301.11")) == "made up"


def test_definitions_can_be_cited_by_term():
    q = question(rules=['1-201.10"Major Food Allergen"'], facts=[["sesame"]])
    assert result(q, answer("Yes, sesame is one.", "Major food allergen")) == "right"


def test_every_expected_rule_and_number_is_in_that_edition():
    pieces = {e: passages.all_passages([e]) for e in passages.EDITIONS}
    for q in load():
        text = ""
        for rule in q.rules:
            holding = [p for p in pieces[q.edition] if matches(rule, p.section, p.labels)]
            assert holding, (q.id, rule)
            text += " ".join(f"{p.text} {p.note}" for p in holding).lower()
        for options in q.facts:
            assert any(o.lower() in text for o in options), (q.id, options)


def test_expected_facts_are_in_the_expected_rules():
    for q in load():
        rules = [paragraph(q.edition, rule) for rule in q.rules]
        assert all(rules), f"{q.id}: a rule that {q.edition} does not have"
        for options in q.facts:
            wanted = [_digits(fact + " ").strip() for fact in options]
            assert any(says(fact, _digits(rule).lower()) for fact in wanted for rule in rules), q.id
