import os

import pytest

from foodcode import passages, search
from foodcode.index import DATABASE
from foodcode.search import Hit

BY_ID = {p.id: p for p in passages.all_passages()}


def hit(passage_id: str) -> Hit:
    p = BY_ID[passage_id]
    return Hit(p.id, p.edition, p.section, p.title, p.group, p.labels, p.page, p.source, p.text, p.note, "")


@pytest.fixture(scope="session")
def database():
    """The real index. Without Postgres these tests are skipped on a laptop, but never in CI."""
    import psycopg

    from foodcode.models import Embedder

    try:
        connection = search.connect(DATABASE)
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres is not running, start it with: docker compose up -d db")
    search.load(connection, passages.all_passages(), Embedder())
    yield connection
    connection.close()
