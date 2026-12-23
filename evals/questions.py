"""The questions, and what counts as finding the right rule."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

FILE = Path(__file__).with_name("questions.jsonl")


@dataclass
class Question:
    id: str
    split: str  # "dev" was looked at while tuning, "test" was not
    edition: str
    question: str
    rules: list[str]  # any of these answers it, empty when the Food Code does not
    facts: list[list[str]]  # what a right answer mentions: one from each inner list
    yes: bool | None  # for a yes or no question, which one is right

    @property
    def answerable(self) -> bool:
        return bool(self.rules)


def load(split: str = "all") -> list[Question]:
    rows = [Question(**json.loads(line)) for line in FILE.read_text(encoding="utf-8").splitlines()]
    return [q for q in rows if split in ("all", q.split)]


def matches(rule: str, section: str, labels: list[str]) -> bool:
    """Is this rule inside a passage with this section number and these paragraph labels?"""
    number, label = re.match(r"(\d-\d+\.\d+)(.*)", rule).groups()
    return section == number and (not label or any(own.lower().startswith(label.lower()) for own in labels))


def first_hit(question: Question, hits) -> int | None:
    """Position of the first passage that holds an expected rule, counting from 1."""
    for place, hit in enumerate(hits, start=1):
        if any(matches(rule, hit.section, hit.labels) for rule in question.rules):
            return place
    return None
