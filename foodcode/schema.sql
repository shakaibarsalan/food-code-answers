CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS passages (
    id          text PRIMARY KEY,
    edition     text NOT NULL,
    section     text NOT NULL,
    title       text NOT NULL,
    heading     text NOT NULL,
    labels      text[] NOT NULL,
    page        int NOT NULL,
    source      text NOT NULL,
    body        text NOT NULL,
    note        text NOT NULL DEFAULT '',
    search_text text NOT NULL,
    words       tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
    embedding   vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_section ON passages (edition, section);

-- One row per word per passage, for BM25. ts_rank does not know that "mice" is rarer than "food".
CREATE TABLE IF NOT EXISTS terms (
    edition    text NOT NULL,
    lexeme     text NOT NULL,
    passage_id text NOT NULL REFERENCES passages (id) ON DELETE CASCADE,
    times      int NOT NULL,
    length     int NOT NULL,
    PRIMARY KEY (edition, lexeme, passage_id)
);

-- What was asked, what was used and how long it took. No names, no addresses.
CREATE TABLE IF NOT EXISTS requests (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    asked_at      timestamptz NOT NULL DEFAULT now(),
    question      text NOT NULL,
    edition       text NOT NULL,
    status        text NOT NULL,
    citations     text[] NOT NULL,
    passages      text[] NOT NULL,
    problems      text[] NOT NULL,
    steps         jsonb NOT NULL,
    model         text NOT NULL,
    tokens_in     int NOT NULL,
    tokens_out    int NOT NULL,
    took_ms       int NOT NULL
);
