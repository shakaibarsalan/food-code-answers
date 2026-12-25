"""Write the static page to web/dist: the text, the vectors and the recorded answers.

python -m web.build
"""

import json
import shutil
from pathlib import Path

import numpy as np

from evals.answers import MAIN, RECORDINGS, RecordedSearch, grade
from evals.questions import load
from foodcode import editions, passages
from foodcode.flow import Flow
from foodcode.llm import ChatModel
from foodcode.models import Embedder
from foodcode.source import DOCUMENTS

HERE = Path(__file__).parent
DIST = HERE / "dist"
EXAMPLES = [
    "What temperature does chicken have to reach?",
    "Can pizza sit on the counter with no heat lamp? For how long?",
    "If my roast hits 147 F, how long must it hold there?",
    "Can staff wear two pairs of gloves and just change the outer one?",
    "Does the men's restroom need a covered trash can?",
    "Can customers bring pet dogs onto our patio?",
    "How high off the floor does food need to be stored?",
    "How much does a restaurant permit cost?",
]


def dump(name: str, data) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (DIST / name).write_text(text, encoding="utf-8")


def rows(edition: str) -> list[dict]:
    """The rules as the page shows them: paragraphs with their labels, and what other editions say."""
    result = []
    for section in passages.load(edition):
        other = [c for c in editions.compare(section.id, edition) if c["change"] != "same"]
        result.append(
            {
                "id": section.id,
                "title": section.title,
                "group": section.group,
                "page": section.page,
                "parts": [
                    [p.label, p.caption, p.text]
                    + ([p.page, p.source] if p.source or p.page != section.page else [])
                    for p in section.paragraphs
                ],
                "changed": [c["edition"] for c in other],
            }
        )
    return result


def main() -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    for name in ("index.html", "style.css", "app.js", "find.js"):
        shutil.copy(HERE / name, DIST / name)

    pieces = passages.all_passages()
    texts = list(dict.fromkeys(p.search_text for p in pieces))
    vectors = Embedder().passages(texts)
    (DIST / "vectors.bin").write_bytes(np.round(vectors * 127).astype(np.int8).tobytes())
    place = {text: n for n, text in enumerate(texts)}
    for edition in passages.EDITIONS:
        dump(f"rules-{edition}.json", rows(edition))
        dump(
            f"pieces-{edition}.json",
            [
                {"section": p.section, "labels": p.labels, "vector": place[p.search_text], "note": p.note}
                for p in pieces
                if p.edition == edition
            ],
        )

    order = {question: n for n, question in enumerate(EXAMPLES)}
    flow = Flow(RecordedSearch(), ChatModel(MAIN, RECORDINGS, live=False))
    answers = []
    for q in load():
        a = flow(q.question, q.edition)
        graded = grade(q, a)
        answers.append(
            {
                "question": q.question,
                "edition": q.edition,
                "status": a.status,
                "text": a.text,
                "rules": [r["rule"] for r in a.rules],
                "notes": a.notes,
                "result": graded["result"],
                "tuned": q.split == "dev",
                "example": order.get(q.question),
            }
        )
    dump("answers.json", {"model": MAIN.split("/")[1], "answers": answers})
    dump(
        "editions.json",
        {
            "editions": list(passages.EDITIONS.items()),
            "sources": {n: {"url": d.url, "title": d.title} for n, d in DOCUMENTS.items()},
        },
    )
    size = sum(f.stat().st_size for f in DIST.iterdir())
    print(f"web/dist: {len(answers)} answers, {len(texts)} vectors, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
