"""From a question to an answer that can be checked.

    find -> draft -> check -> done
     ^        |        |
     |        |        +-- something is wrong: draft once more, told what is wrong, then give up
     +--------+-- the passages do not settle it: search once more in the Food Code's own words

Giving up is a normal result. "I could not confirm this" is a better reply than a wrong temperature.
"""

import time
from dataclasses import asdict, dataclass, field
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import checks
from .passages import EDITIONS
from .search import Hit

SYSTEM = """You answer questions from people who run or work in restaurants. Your only source is the \
passages below, from the {edition}.

- If the passages do not settle the question, do not fill the gap from memory.
- Answer in one to three short plain sentences. If it can be answered with yes or no, start with Yes or No.
- No legal wording and no advice beyond the rules.
- Copy numbers exactly as printed, with their unit. Write temperatures like 165°F (74°C). "<1 second \
(instantaneous)" means as soon as that temperature is reached.
- Mention an exception only if it matters for this question.
- "rules" lists the paragraphs you used, written like 3-501.16(A)(2). For a definition give the term.
- If a passage has an editor's note, follow the note.

"status" is one of:
- "answered": the passages settle it, including when the answer is no.
{again}- "not_in_code": the Food Code does not deal with this, for example prices, wages, brands or fire \
safety. Say in one sentence what it does not cover and leave "rules" empty."""

AGAIN = """- "search_again": the rule you need is probably in the Food Code but not in these passages. Put \
search words in "search_for", in the Food Code's own language: "poultry" for chicken, "warewashing" for \
washing dishes, "poisonous or toxic materials" for cleaning chemicals.
"""


class State(TypedDict, total=False):
    question: str
    edition: str
    search_for: str
    searches: int
    hits: list[Hit]
    draft: dict
    drafts: int
    problems: list[str]
    steps: list[dict]


@dataclass
class Answer:
    question: str
    edition: str
    status: str  # answered, not_in_code or not_confirmed
    text: str
    rules: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def schema(may_search: bool) -> dict:
    statuses = ["answered", "not_in_code"] + (["search_again"] if may_search else [])
    fields = {
        "status": {"type": "string", "enum": statuses},
        "answer": {"type": "string"},
        "rules": {"type": "array", "items": {"type": "string"}},
        "search_for": {"type": "string"},
    }
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _show(hit: Hit) -> str:
    note = f"\nEditor's note: {hit.note}" if hit.note else ""
    return f"[{hit.section} {hit.title}]\n{hit.body}{note}"


def prompt(question: str, edition: str, hits: list[Hit], may_search: bool) -> list[dict]:
    system = SYSTEM.format(edition=EDITIONS[edition], again=AGAIN if may_search else "")
    passages = "\n\n".join(_show(h) for h in hits)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"},
    ]


class Flow:
    def __init__(self, search, model):
        self.search, self.model = search, model
        graph = StateGraph(State)
        graph.add_node("find", self.find)
        graph.add_node("draft", self.write)
        graph.add_node("check", self.check)
        graph.add_edge(START, "find")
        graph.add_edge("find", "draft")
        graph.add_conditional_edges("draft", self.after_draft, ["find", "check"])
        graph.add_conditional_edges("check", self.after_check, {"again": "draft", "done": END})
        self.graph = graph.compile()

    def find(self, state: State) -> State:
        start = time.perf_counter()
        words = state.get("search_for") or state["question"]
        found = self.search(words, state["edition"])
        if state.get("hits"):  # second search: the new passages go first, the best old ones stay
            fresh = {h.id for h in found}
            found = found + [h for h in state["hits"] if h.id not in fresh][:3]
        step = {"step": "find", "for": words, "ms": _ms(start)}
        return {"hits": found, "searches": state.get("searches", 0) + 1, "steps": state["steps"] + [step]}

    def write(self, state: State) -> State:
        may_search = state["searches"] < 2 and not state.get("problems")
        messages = prompt(state["question"], state["edition"], state["hits"], may_search)
        if state.get("problems"):
            wrong = " ".join(state["problems"])
            messages[1]["content"] += (
                f"\n\nYour first answer was: {state['draft']['answer']}\nIt failed a check: {wrong}\n"
                "Write it again using only what the passages print."
            )
        reply = self.model.ask(messages, schema(may_search))
        step = {"step": "draft", "status": reply.data["status"], "ms": round(reply.seconds * 1000)}
        step |= {"tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out}
        return {
            "draft": reply.data,
            "search_for": reply.data["search_for"],
            "drafts": state.get("drafts", 0) + 1,
            "steps": state["steps"] + [step],
        }

    def after_draft(self, state: State) -> str:
        wants_more = state["draft"]["status"] == "search_again" and state["draft"]["search_for"].strip()
        return "find" if wants_more and state["searches"] < 2 else "check"

    def check(self, state: State) -> State:
        draft = state["draft"]
        found = []
        if draft["status"] == "answered":
            found = checks.problems(draft["answer"], draft["rules"], state["hits"], state["question"])
        return {"problems": found, "steps": state["steps"] + [{"step": "check", "problems": found}]}

    def after_check(self, state: State) -> str:
        return "again" if state["problems"] and state["drafts"] < 3 and not _retried(state) else "done"

    def __call__(self, question: str, edition: str) -> Answer:
        state = self.graph.invoke({"question": question, "edition": edition, "steps": []})
        draft, hits = state["draft"], state["hits"]
        answer = Answer(question, edition, draft["status"], draft["answer"].strip(), steps=state["steps"])
        answer.read = [h.id for h in hits]
        if draft["status"] == "search_again" or state["problems"]:
            answer.status, answer.problems = "not_confirmed", state["problems"]
            answer.text = (
                "I could not confirm an answer to this in the Food Code. These rules are the closest."
            )
            answer.rules = [_cite(h, h.section) for h in hits[:3]]
            return answer
        if draft["status"] == "answered":
            used = {}
            for rule in draft["rules"]:
                hit = checks.find_rule(rule, hits)
                used.setdefault(rule.strip(), _cite(hit, rule.strip()))
                if hit.note and hit.note not in answer.notes:
                    answer.notes.append(hit.note)
            answer.rules = list(used.values())
        return answer


def _retried(state: State) -> bool:
    return sum(step["step"] == "check" for step in state["steps"]) > 1


def _cite(hit: Hit, rule: str) -> dict:
    return {
        "rule": rule,
        "title": hit.title,
        "page": hit.page,
        "source": hit.source,
        "passage": hit.id,
        "text": hit.body,
    }


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
