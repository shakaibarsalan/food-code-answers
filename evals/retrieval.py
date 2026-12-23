"""How often does search put the right paragraph in front of the model?

Compares keyword search, vector search, both, and both with reranking, and the same search over plain
fixed-size chunks. The numbers go to evals/results/retrieval.json, which the README table is copied from.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from foodcode import passages, search
from foodcode.index import DATABASE
from foodcode.models import Embedder, Reranker

from .questions import first_hit, load

RESULTS = Path(__file__).with_name("results")

CHUNK, OVERLAP = 200, 40  # words, for the plain chunks


def plain_chunks(edition: str) -> list[passages.Passage]:
    """The usual baseline: ignore the structure and cut the running text every 200 words."""
    words = []  # (word, section, label if a paragraph starts here)
    for section in passages.load(edition):
        words += [(w, section, "") for w in f"{section.id} {section.title}".split()]
        for p in section.paragraphs:
            first = True
            for w in f"{p.caption} {p.text}".split():
                words.append((w, section, p.label if first else ""))
                first = False
    chunks = []
    for n, start in enumerate(range(0, len(words), CHUNK - OVERLAP)):
        part = words[start : start + CHUNK]
        section = part[0][1]
        labels = [f"{s.id}{label}" for _, s, label in part if label or s.id != section.id]
        chunks.append(
            passages.Passage(
                edition=f"{edition}/plain",
                section=section.id,
                title="",
                group="",
                labels=[f"#{n}", section.id, *labels],
                page=section.page,
                source=edition,
                text=" ".join(w for w, _, _ in part),
            )
        )
    return chunks


class PlainHit:
    """A chunk can hold pieces of several sections, so it is asked about each of them."""

    def __init__(self, hit):
        self.labels = hit.labels

    def holds(self, rule: str) -> bool:
        return any(label.lower().startswith(rule.lower()) for label in self.labels)


def score(questions, find) -> dict:
    places, took = [], []
    for q in questions:
        start = time.perf_counter()
        hits = find(q)
        took.append(time.perf_counter() - start)
        if hits and isinstance(hits[0], PlainHit):
            places.append(next((n for n, h in enumerate(hits, 1) if any(h.holds(r) for r in q.rules)), None))
        else:
            places.append(first_hit(q, hits))
    n = len(places)
    return {
        "questions": n,
        "first": round(sum(p == 1 for p in places) / n, 3),
        "top 3": round(sum(p is not None and p <= 3 for p in places) / n, 3),
        "top 8": round(sum(p is not None and p <= search.READ for p in places) / n, 3),
        "mrr": round(sum(1 / p for p in places if p) / n, 3),
        "median ms": round(sorted(took)[n // 2] * 1000),
        "missed": [q.id for q, p in zip(questions, places, strict=True) if p is None or p > search.READ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument(
        "--floor", type=float, help="fail if the full search finds less than this in the top 8"
    )
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    questions = [q for q in load(args.split) if q.answerable]
    database = search.connect(DATABASE)
    embedder, reranker = Embedder(), Reranker()
    editions = sorted({q.edition for q in questions})
    search.load(
        database, passages.all_passages(), embedder, extra=[c for e in editions for c in plain_chunks(e)]
    )
    both = search.Search(database, embedder, None)
    full = search.Search(database, embedder, reranker)

    ways = {
        "postgres ts_rank": lambda q: both.by_ts_rank(q.question, q.edition, 10),
        "bm25": lambda q: both.by_words(q.question, q.edition, 10),
        "vectors": lambda q: both.by_vector(q.question, q.edition, 10),
        "vectors + bm25": lambda q: both(q.question, q.edition, 10),
        "full search": lambda q: full(q.question, q.edition, 10),
        "full search, plain chunks": lambda q: [
            PlainHit(h) for h in full(q.question, f"{q.edition}/plain", 10)
        ],
    }
    results = {}
    print(f"{args.split}: {len(questions)} questions\n{'':30}first  top 3  top 8    mrr     ms")
    for name, find in ways.items():
        r = results[name] = score(questions, find)
        print(
            f"{name:30}{r['first']:5.0%}{r['top 3']:7.0%}{r['top 8']:7.0%}{r['mrr']:7.2f}{r['median ms']:7}"
        )
        print(f"{'':30}missed: {' '.join(r['missed'])}")
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"retrieval-{args.split}.json").write_text(json.dumps(results, indent=2) + "\n")
    found = results["full search"]["top 8"]
    if args.floor and found < args.floor:
        sys.exit(f"top 8 is {found:.0%}, the floor is {args.floor:.0%}")


if __name__ == "__main__":
    main()
