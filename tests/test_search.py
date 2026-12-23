"""Search and the API against a real Postgres."""

import pytest
from conftest import hit

from foodcode import editions
from foodcode.models import Embedder
from foodcode.search import Search


@pytest.fixture(scope="module")
def find(database):
    return Search(database, Embedder(), None)


def test_editions_do_not_mix(find):
    for edition in ("2022", "2022-amended", "2026"):
        assert {h.edition for h in find("vomit clean-up procedure", edition)} == {edition}


def test_meaning_finds_what_words_cannot(find):
    question = "what temperature do I cook chicken to"  # the Food Code says poultry
    assert any(h.section == "3-401.11" for h in find.by_vector(question, "2026", 8))


def test_words_find_a_rare_term(find):
    assert find.by_words("ratites", "2026", 3)[0].section in ("3-401.11", "1-201.10")


def test_bm25_prefers_rare_words(find):
    top = find.by_words("food shellstock tags", "2026", 5)
    assert all("hellstock" in h.body or "tag" in h.body for h in top)


def test_a_section_number_goes_first(find):
    assert find("what does 5-501.17 say", "2026")[0].section == "5-501.17"
    assert find.by_number("no number here", "2026") == []


def test_merge_rewards_being_in_both_lists():
    a, b, c = hit("2026/3-501.16(A)"), hit("2026/3-501.14(A)"), hit("2026/3-501.13(A)")
    merged = Search.merge({"one": [a, b], "two": [b, c]})
    assert merged[0].id == b.id and merged[0].found_by == ["one", "two"]


def test_nothing_breaks_on_odd_input(find):
    for text in ("???", "'; DROP TABLE passages; --", "the of and", "🍕🍕🍕"):
        find(text, "2026")
    assert find("how cold", "2026")


def test_api(database, monkeypatch):
    from fastapi.testclient import TestClient

    from foodcode import api
    from foodcode.llm import Reply

    reply = {"status": "answered", "answer": "At 41°F (5°C) or less.", "rules": ["3-501.16(A)(2)"]}
    monkeypatch.setattr(api.ChatModel, "ask", lambda *a: Reply(reply | {"search_for": ""}, 900, 40, 0.5))
    with TestClient(api.app) as client:
        body = client.post("/ask", json={"question": "cold holding temperature 3-501.16"}).json()
        assert body["status"] == "answered"
        assert {o["change"] for o in body["rules"][0]["other_editions"]} == {"same"}
        [row] = database.execute("SELECT * FROM requests ORDER BY id DESC LIMIT 1").fetchall()
        assert (row["status"], row["citations"], row["tokens_in"]) == ("answered", ["3-501.16(A)(2)"], 900)

        assert client.get("/health").json()["passages"]["2026"] > 600
        assert client.get("/search", params={"q": "mice"}).json()[0]["text"]
        assert "41°F" in client.get("/rules/3-501.16(A)(2)").json()["text"]
        assert client.get("/rules/9-999.99").status_code == 404
        assert client.post("/ask", json={"question": "x"}).status_code == 422
        assert client.post("/ask", json={"question": "how cold?", "edition": "1999"}).status_code == 422


def test_api_without_a_model_still_shows_the_rules(database, monkeypatch):
    from fastapi.testclient import TestClient

    from foodcode import api

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with TestClient(api.app) as client:
        reply = client.post("/ask", json={"question": "what does 3-501.16 say"})
    assert reply.status_code == 503
    assert reply.json()["detail"]["closest"][0]["rule"] == "3-501.16"


def test_edition_comparison():
    assert {c["change"] for c in editions.compare("3-501.16(A)(2)", "2026")} == {"same"}
    changes = {c["edition"]: c["change"] for c in editions.compare("5-501.17", "2026")}
    assert changes == {"2022": "changed", "2022-amended": "changed"}
    changes = {c["edition"]: c["change"] for c in editions.compare("4-1001.11", "2026")}
    assert changes["2022"] == "missing"


def test_the_lost_heading_shows_up_as_a_number_change():
    found = {rule: gone for rule, gone, _ in editions.number_changes("2022", "2026")}
    assert "seconds" in found["3-401.11(B)(1)"]
