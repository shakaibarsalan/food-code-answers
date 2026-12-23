"""Find the passages that may hold the answer.

Two searches collect candidates. Vectors catch the meaning ("fridge" and "refrigerated equipment"), BM25
catches the exact word ("shellstock"). A small model then reads the question next to each candidate and
scores it. Its order is merged with the vector order, because on its own it drops a rule whose words are
too far from the question: "rat poison pellets" is "rodent bait" in the Food Code.
"""

import re
from dataclasses import dataclass, field

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from .models import Embedder, Reranker
from .passages import Passage

SECTION_NUMBER = re.compile(r"\b(\d-\d{3,4}\.\d{2,3})\b")
COLUMNS = "id, edition, section, title, heading, labels, page, source, body, note, search_text"
POOL = 30  # taken from each search, and again after merging: reranking is the slow part
RRF = 60  # the usual constant for merging long rankings
RRF_TOP = 5  # smaller, so first place counts for more in the final order
READ = 8  # passages handed to the model

VECTOR = f"""
SELECT {COLUMNS}, embedding <=> %(vector)s AS score
FROM passages WHERE edition = %(edition)s
ORDER BY score LIMIT %(limit)s
"""

BM25 = f"""
WITH asked AS (
    SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('english', %(question)s))) AS lexeme
), size AS (
    SELECT count(*)::float AS total,
           (SELECT avg(length) FROM (SELECT DISTINCT passage_id, length FROM terms
                                     WHERE edition = %(edition)s) lengths)::float AS average
    FROM passages WHERE edition = %(edition)s
), rarity AS (
    SELECT lexeme, count(*)::float AS n
    FROM terms JOIN asked USING (lexeme) WHERE edition = %(edition)s GROUP BY lexeme
), scored AS (
    SELECT passage_id,
           sum(ln(1 + (total - n + 0.5) / (n + 0.5))
               * times * 2.2 / (times + 1.2 * (0.25 + 0.75 * length / average))) AS score
    FROM terms JOIN rarity USING (lexeme), size
    WHERE edition = %(edition)s
    GROUP BY passage_id
)
SELECT {COLUMNS}, score FROM scored JOIN passages ON id = passage_id
ORDER BY score DESC, id LIMIT %(limit)s
"""

TS_RANK = f"""
WITH asked AS (
    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS query
    FROM unnest(tsvector_to_array(to_tsvector('english', %(question)s))) AS lexeme
)
SELECT {COLUMNS}, ts_rank_cd(words, query, 1) AS score
FROM passages, asked WHERE edition = %(edition)s AND words @@ query
ORDER BY score DESC, id LIMIT %(limit)s
"""


@dataclass
class Hit:
    id: str
    edition: str
    section: str
    title: str
    heading: str
    labels: list[str]
    page: int
    source: str
    body: str
    note: str
    search_text: str
    score: float = 0.0
    found_by: list[str] = field(default_factory=list)


def connect(url: str) -> psycopg.Connection:
    connection = psycopg.connect(url, autocommit=True, row_factory=dict_row)
    prepare(connection)
    return connection


def prepare(connection: psycopg.Connection) -> None:
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)


def load(connection: psycopg.Connection, passages: list[Passage], embedder: Embedder, extra=()) -> int:
    """Replace the index in one transaction, so a reader sees the old one or the new one, never half."""
    passages = [*passages, *extra]
    from .source import ROOT

    connection.execute((ROOT / "foodcode" / "schema.sql").read_text())
    texts = [p.search_text for p in passages]
    unique = list(dict.fromkeys(texts))  # most rules did not change between editions
    vectors = dict(zip(unique, embedder.passages(unique), strict=True))
    with connection.transaction():
        connection.execute("DELETE FROM passages")
        with connection.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO passages ({COLUMNS}, embedding) VALUES ({', '.join(['%s'] * 12)})",
                [
                    (
                        p.id,
                        p.edition,
                        p.section,
                        p.title,
                        p.group,
                        p.labels,
                        p.page,
                        p.source,
                        p.text,
                        p.note,
                        p.search_text,
                        vectors[p.search_text],
                    )
                    for p in passages
                ],
            )
        connection.execute(
            """INSERT INTO terms (edition, lexeme, passage_id, times, length)
               SELECT edition, lexeme, id, cardinality(positions),
                      sum(cardinality(positions)) OVER (PARTITION BY id)
               FROM passages, unnest(words)"""
        )
    connection.execute("ANALYZE passages, terms")
    return len(unique)


class Search:
    def __init__(self, connection, embedder: Embedder, reranker: Reranker | None):
        self.connection, self.embedder, self.reranker = connection, embedder, reranker

    def _query(self, sql: str, limit: int, **values) -> list[Hit]:
        return [Hit(**row) for row in self.connection.execute(sql, {"limit": limit, **values}).fetchall()]

    def by_vector(self, question: str, edition: str, limit: int = POOL) -> list[Hit]:
        return self._query(VECTOR, limit, vector=self.embedder.question(question), edition=edition)

    def by_words(self, question: str, edition: str, limit: int = POOL) -> list[Hit]:
        return self._query(BM25, limit, question=question, edition=edition)

    def by_ts_rank(self, question: str, edition: str, limit: int = POOL) -> list[Hit]:
        return self._query(TS_RANK, limit, question=question, edition=edition)

    def by_number(self, question: str, edition: str) -> list[Hit]:
        """A question that names a section gets that section."""
        numbers = SECTION_NUMBER.findall(question)
        if not numbers:
            return []
        sql = f"SELECT {COLUMNS} FROM passages WHERE edition = %(edition)s AND section = ANY(%(numbers)s)"
        return self._query(sql + " ORDER BY id LIMIT %(limit)s", 6, numbers=numbers, edition=edition)

    @staticmethod
    def merge(rankings: dict[str, list[Hit]], constant: int = RRF) -> list[Hit]:
        """Reciprocal rank fusion: a passage scores by its place in each list, not by raw scores."""
        merged: dict[str, Hit] = {}
        scores: dict[str, float] = {}
        for name, hits in rankings.items():
            for place, hit in enumerate(hits, start=1):
                kept = merged.setdefault(hit.id, hit)
                scores[hit.id] = scores.get(hit.id, 0.0) + 1 / (constant + place)
                if name not in kept.found_by:
                    kept.found_by.append(name)
        for key, hit in merged.items():
            hit.score = scores[key]
        return sorted(merged.values(), key=lambda h: (-h.score, h.id))

    def __call__(self, question: str, edition: str, limit: int = READ) -> list[Hit]:
        named = self.by_number(question, edition)
        meaning, words = self.by_vector(question, edition), self.by_words(question, edition)
        hits = self.merge({"meaning": meaning, "words": words})
        if self.reranker is not None and hits:
            hits = self.merge({"reranker": self.rerank(question, hits[:POOL]), "meaning": meaning}, RRF_TOP)
        seen = {h.id for h in named}
        return (named + [h for h in hits if h.id not in seen])[: max(limit, len(named))]

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        scores = self.reranker.scores(question, [h.search_text for h in hits])
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], hits[i].id))
        return [hits[i] for i in order]
