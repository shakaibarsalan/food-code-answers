"""The path from question to answer, with a scripted model instead of a real one."""

import time

import httpx
import pytest
from conftest import hit

from foodcode.flow import Flow
from foodcode.llm import ChatModel, NotRecorded, Reply

HOLDING = "2026/3-501.16(A)"
POULTRY = "2026/3-401.11(A)"
ROAST = "2026/3-401.11(B)"


def draft(status="answered", answer="", rules=(), search_for=""):
    return {"status": status, "answer": answer, "rules": list(rules), "search_for": search_for}


class Script:
    def __init__(self, *replies):
        self.replies, self.prompts, self.schemas = list(replies), [], []

    def ask(self, messages, schema):
        self.prompts.append(messages[-1]["content"])
        self.schemas.append(schema)
        return Reply(self.replies.pop(0), 100, 10, 0.1)


class Shelf:
    """Search that returns fixed passages for fixed words."""

    def __init__(self, **found):
        self.found, self.asked = found, []

    def __call__(self, words, edition):
        self.asked.append(words)
        return [hit(i) for i in self.found.get(words, [HOLDING])]


def test_a_good_answer_goes_straight_out():
    model = Script(draft(answer="Keep it at 41°F (5°C) or less.", rules=["3-501.16(A)(2)"]))
    a = Flow(Shelf(), model)("how cold?", "2026")
    assert a.status == "answered"
    assert [r["rule"] for r in a.rules] == ["3-501.16(A)(2)"]
    assert a.rules[0]["page"] == hit(HOLDING).page
    assert [s["step"] for s in a.steps] == ["find", "draft", "check"]


def test_it_searches_again_in_other_words_once():
    shelf = Shelf(chicken=[HOLDING], poultry=[POULTRY])
    model = Script(
        draft("search_again", search_for="poultry"),
        draft(answer="Cook it to 165°F (74°C).", rules=["3-401.11(A)(3)"]),
    )
    a = Flow(shelf, model)("chicken", "2026")
    assert shelf.asked == ["chicken", "poultry"]
    assert a.status == "answered"
    assert a.read[0] == POULTRY and HOLDING in a.read
    assert "search_again" in model.schemas[0]["properties"]["status"]["enum"]
    assert "search_again" not in model.schemas[1]["properties"]["status"]["enum"]


def test_a_wrong_number_gets_one_more_try():
    model = Script(
        draft(answer="Cook it to 160°F.", rules=["3-401.11(A)(3)"]),
        draft(answer="Cook it to 165°F.", rules=["3-401.11(A)(3)"]),
    )
    a = Flow(Shelf(x=[POULTRY]), model)("x", "2026")
    assert a.status == "answered" and "165" in a.text
    assert "160 f is not printed" in model.prompts[1]


def test_two_wrong_numbers_mean_no_answer():
    wrong = draft(answer="Cook it to 160°F.", rules=["3-401.11(A)(3)"])
    a = Flow(Shelf(x=[POULTRY]), Script(wrong, wrong))("x", "2026")
    assert a.status == "not_confirmed"
    assert "160" not in a.text
    assert a.problems
    assert a.rules[0]["rule"] == "3-401.11"  # still says where to look


def test_a_question_outside_the_code():
    model = Script(draft("not_in_code", "The Food Code does not deal with wages."))
    a = Flow(Shelf(), model)("minimum wage?", "2026")
    assert a.status == "not_in_code" and a.rules == []


def test_a_known_slip_travels_with_the_answer():
    model = Script(draft(answer="Hold it for 134 seconds at 147°F.", rules=["3-401.11(B)(1)"]))
    a = Flow(Shelf(x=[ROAST]), model)("x", "2026")
    assert "Editor's note" in model.prompts[0]
    assert a.status == "answered"
    assert "134 seconds, not 134 minutes" in a.notes[0]


def test_a_person_does_not_wait_for_a_rate_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    calls = []

    def busy(client, url, **options):
        calls.append(options["timeout"])
        return httpx.Response(429, text='{"retryDelay": "41s"}')

    monkeypatch.setattr(httpx.Client, "post", busy)
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="did not answer: 429"):
        ChatModel("gemini/some-model", patience=20).ask([], {})
    assert time.perf_counter() - started < 1
    assert len(calls) == 1 and calls[0] <= 20


def test_replies_are_recorded_and_replayed(tmp_path, monkeypatch):
    messages, schema = [{"role": "user", "content": "hi"}], {"type": "object"}
    live = ChatModel("groq/some-model", tmp_path)
    monkeypatch.setattr(live, "_call", lambda *a: Reply({"ok": True}, 5, 1, 0.2))
    live.ask(messages, schema)
    replay = ChatModel("groq/some-model", tmp_path, live=False)
    assert replay.ask(messages, schema).data == {"ok": True}
    try:
        replay.ask([{"role": "user", "content": "something else"}], schema)
    except NotRecorded:
        pass
    else:
        raise AssertionError("a changed prompt must not pass silently")
