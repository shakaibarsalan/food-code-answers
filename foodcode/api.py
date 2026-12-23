"""HTTP API.

POST /ask        {"question": "...", "edition": "2026"}
GET  /search     the passages alone, no model involved
GET  /rules/3-501.16?edition=2026     one section, and whether other editions changed it
GET  /changes?old=2022&new=2026       every section that was added or reworded
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from . import editions, search
from .flow import Answer, Flow
from .index import DATABASE
from .llm import ChatModel
from .models import Embedder, Reranker
from .passages import EDITIONS
from .source import ROOT

MODEL = os.environ.get("MODEL", "gemini/gemini-3.1-flash-lite")
Edition = Literal["2022", "2022-amended", "2026"]


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    edition: Edition = "2026"


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = ConnectionPool(
        DATABASE,
        min_size=1,
        max_size=8,
        kwargs={"autocommit": True, "row_factory": dict_row},
        configure=search.prepare,
        open=False,
    )
    pool.open(wait=True, timeout=30)
    app.state.pool = pool
    app.state.embedder, app.state.reranker = Embedder(), Reranker()
    app.state.model = ChatModel(MODEL, patience=20)
    yield
    pool.close()


app = FastAPI(title="Food code answers", lifespan=lifespan)


def searcher(request: Request):
    state = request.app.state
    with state.pool.connection() as connection:
        yield search.Search(connection, state.embedder, state.reranker)


@app.post("/ask")
def ask(asked: Question, request: Request, find: search.Search = Depends(searcher)) -> dict:  # noqa: B008
    start = time.perf_counter()
    model = request.app.state.model
    try:
        answer = Flow(find, model)(asked.question.strip(), asked.edition)
    except (RuntimeError, KeyError) as error:
        # The model is down, out of quota or has no key. The passages are still worth showing.
        hits = find(asked.question, asked.edition)[:3]
        closest = [{"rule": h.section, "title": h.title, "text": h.body, "page": h.page} for h in hits]
        raise HTTPException(
            503, {"error": "the language model is not available", "closest": closest}
        ) from error
    took = round((time.perf_counter() - start) * 1000)
    _record(find.connection, answer, model.name, took)
    reply = answer.as_dict() | {"took_ms": took}
    for rule in reply["rules"]:
        rule["other_editions"] = editions.compare(rule["rule"], asked.edition)
    return reply


def _record(connection, answer: Answer, model: str, took: int) -> None:
    drafts = [s for s in answer.steps if s["step"] == "draft"]
    connection.execute(
        """INSERT INTO requests (question, edition, status, citations, passages, problems, steps, model,
                                 tokens_in, tokens_out, took_ms)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            answer.question,
            answer.edition,
            answer.status,
            [r["rule"] for r in answer.rules],
            answer.read,
            answer.problems,
            Jsonb(answer.steps),
            model,
            sum(s["tokens_in"] for s in drafts),
            sum(s["tokens_out"] for s in drafts),
            took,
        ),
    )


@app.get("/search")
def find_passages(q: str, edition: Edition = "2026", find: search.Search = Depends(searcher)) -> list[dict]:  # noqa: B008
    if not 3 <= len(q) <= 400:
        raise HTTPException(422, "ask something between 3 and 400 characters long")
    return [
        {"id": h.id, "section": h.section, "title": h.title, "page": h.page, "text": h.body, "note": h.note}
        | {"found_by": h.found_by}
        for h in find(q, edition)
    ]


@app.get("/rules/{rule}")
def rule(rule: str, edition: Edition = "2026") -> dict:
    text = editions.paragraph(edition, rule)
    if text is None:
        raise HTTPException(404, f"{EDITIONS[edition]} has no {rule}")
    return {"rule": rule, "edition": edition, "text": text, "other_editions": editions.compare(rule, edition)}


@app.get("/changes")
def changes(old: Edition = "2022-amended", new: Edition = "2026") -> dict:
    return editions.changed_sections(old, new)


@app.get("/health")
def health(request: Request) -> dict:
    with request.app.state.pool.connection() as connection:
        rows = connection.execute("SELECT edition, count(*) AS n FROM passages GROUP BY edition").fetchall()
    if not rows:
        raise HTTPException(503, "the index is empty, run: foodcode index")
    return {"passages": {r["edition"]: r["n"] for r in rows}, "model": MODEL}


PAGE = Path(os.environ.get("PAGE_DIR", ROOT / "web" / "dist"))
if PAGE.exists():
    app.mount("/", StaticFiles(directory=PAGE, html=True))
