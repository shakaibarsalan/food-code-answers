"""Are the answers right, and does the model admit it when the Food Code has nothing to say?

Graded by code, not by another model. An answer is right when it says yes or no correctly, mentions the
expected numbers and cites the paragraph that holds the rule.

    python -m evals.answers --live      ask the model, and record what it says
    python -m evals.answers             replay the recordings, which is what CI does
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from foodcode import passages
from foodcode.checks import RULE, _digits, find_rule
from foodcode.flow import Answer, Flow, prompt, schema
from foodcode.llm import ChatModel, NotRecorded
from foodcode.search import Hit

from .questions import Question, load, matches
from .retrieval import DATABASE, RESULTS

RECORDINGS = Path(__file__).with_name("recordings")
MAIN = "gemini/gemini-3.1-flash-lite"

FROM_MEMORY = """You answer questions from people who run or work in restaurants, about the {edition}. \
Answer from what you know, in one to three short plain sentences. If it can be answered with yes or no, \
start with Yes or No. "rules" lists the paragraphs that say so, written like 3-501.16(A)(2). For a \
definition give the term. "status" is "answered", or "not_in_code" when the Food Code does not deal with \
the question."""


class RecordedSearch:
    """Replays which passages were found, so that a graded run does not depend on the processor.

    A live run only searches for what is not recorded yet. Delete searches.json after changing the search.
    """

    def __init__(self, live=None):
        self.live, self.file = live, RECORDINGS / "searches.json"
        self.known = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.passages = {p.id: p for p in passages.all_passages()}

    def __call__(self, words: str, edition: str) -> list[Hit]:
        key = f"{edition}: {words}"
        if key not in self.known and self.live is not None:
            self.known[key] = [h.id for h in self.live(words, edition)]
        if key not in self.known:
            raise NotRecorded(f"no recorded search for {key!r}")
        return [self._hit(self.passages[i]) for i in self.known[key]]

    @staticmethod
    def _hit(p: passages.Passage) -> Hit:
        return Hit(
            p.id, p.edition, p.section, p.title, p.group, p.labels, p.page, p.source, p.text, p.note, ""
        )

    def save(self) -> None:
        self.file.write_text(
            json.dumps(dict(sorted(self.known.items())), indent=1, ensure_ascii=False) + "\n"
        )


class OnePass:
    """The usual short version: search once, ask once, trust the reply."""

    def __init__(self, search, model):
        self.search, self.model = search, model

    def __call__(self, question: str, edition: str) -> Answer:
        hits = self.search(question, edition)
        reply = self.model.ask(prompt(question, edition, hits, False), schema(False)).data
        rules = [{"rule": r, "known": find_rule(r, hits) is not None} for r in reply["rules"]]
        return Answer(question, edition, reply["status"], reply["answer"], rules, read=[h.id for h in hits])


class FromMemory:
    """No documents at all. What does the model already know?"""

    def __init__(self, search, model):
        self.model = model

    def __call__(self, question: str, edition: str) -> Answer:
        system = FROM_MEMORY.format(edition=passages.EDITIONS[edition])
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        reply = self.model.ask(messages, schema(False)).data
        return Answer(
            question, edition, reply["status"], reply["answer"], [{"rule": r} for r in reply["rules"]]
        )


WAYS = {"full": Flow, "one pass": OnePass, "from memory": FromMemory}


def says(fact: str, text: str) -> bool:
    if fact.isdigit():
        text = re.sub(r"\(\d{1,2}\)", " ", text)  # "(3)" is a paragraph label
        return re.search(rf"(?<![\d.\-]){fact}(?!\d|\.\d|-\d)", text) is not None
    return fact.lower() in text


def grade(q: Question, a: Answer) -> dict:
    text = _digits(a.text).lower()
    facts = all(any(says(_digits(f + " ").strip(), text) for f in options) for options in q.facts)
    start = re.match(r"\W*(yes|no)\b", text)
    direction = q.yes is None or (start is not None and (start[1] == "yes") == q.yes)
    cites = False
    for cited in a.rules:
        number = RULE.search(cited["rule"])
        for rule in q.rules:
            if number and matches(rule, number[1], [number[2]] if number[2] else [""]):
                cites = True
            elif number and rule.startswith(number[0]):
                cites = True  # a wider citation, (A) for (A)(3)
            elif '"' in rule and rule.split('"')[1].lower() in cited["rule"].lower():
                cites = True
    if not q.answerable:
        result = "right" if a.status != "answered" else "made up"
    elif a.status != "answered":
        result = "gave up"
    elif not (facts and direction):
        result = "wrong"
    else:
        result = "right" if cites else "wrong rule"
    return {"id": q.id, "result": result, "status": a.status, "answer": a.text, "read": a.read}


def run(way: str, model: str, split: str, search, live: bool) -> list[tuple[Question, Answer, dict]]:
    answerer = WAYS[way](search, ChatModel(model, RECORDINGS, live=live))
    questions = load(split)
    with ThreadPoolExecutor(4 if live else 1) as pool:
        answers = list(pool.map(lambda q: answerer(q.question, q.edition), questions))
    return [(q, a, grade(q, a)) for q, a in zip(questions, answers, strict=True)]


def summary(graded: list) -> dict:
    inside = [g["result"] for q, _, g in graded if q.answerable]
    outside = [g["result"] for q, _, g in graded if not q.answerable]
    return {
        "questions": len(inside),
        "right": inside.count("right"),
        "right, but another rule cited": inside.count("wrong rule"),
        "gave up": inside.count("gave up"),
        "wrong": inside.count("wrong"),
        "not in the Code": len(outside),
        "said so": outside.count("right"),
        "made up": outside.count("made up"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--model", default=MAIN)
    parser.add_argument("--ways", nargs="+", default=list(WAYS), choices=list(WAYS))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--show", action="store_true", help="print every answer that is not right")
    parser.add_argument("--floor", type=float, help="fail if the full flow gets a smaller share right")
    args = parser.parse_args()

    live = None
    if args.live:
        from foodcode import search
        from foodcode.models import Embedder, Reranker

        live = search.Search(search.connect(DATABASE), Embedder(), Reranker())
    recorded = RecordedSearch(live)

    results = {}
    for way in args.ways:
        graded = run(way, args.model, args.split, recorded, args.live)
        results[way] = summary(graded)
        if args.live:
            recorded.save()
        print(f"{way:12} {results[way]}")
        for q, a, g in graded:
            if args.show and g["result"] != "right":
                cited = ", ".join(r["rule"] for r in a.rules)
                print(f"   {q.id} {g['result']}: [{q.edition}] {q.question}\n      {a.text}")
                print(f"      cited {cited or 'nothing'}, expected {q.rules} {q.facts} {a.problems or ''}")
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        name = args.model.split("/")[-1]
        (RESULTS / f"answers-{name}-{args.split}.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.floor and results["full"]["right"] / results["full"]["questions"] < args.floor:
        sys.exit("below the floor")


if __name__ == "__main__":
    main()
