# Food code answers

[![checks](https://github.com/shakaibarsalan/food-code-answers/actions/workflows/checks.yml/badge.svg)](https://github.com/shakaibarsalan/food-code-answers/actions/workflows/checks.yml)

Ask a question the way a kitchen manager would ("can customers bring pet dogs onto our patio?") and get a short answer from the FDA Food Code, with the exact rule and the PDF page it is printed on. When the Food Code doesn't cover something, it says so.

**[Try the live page](https://shakaibarsalan.github.io/food-code-answers/)**

![An answer with the rule behind it](docs/answer.png)

States adopt the Food Code [at their own pace](https://www.fda.gov/food/fda-food-code/adoption-fda-food-code-state-and-territorial-agencies-responsible-oversight-restaurants-andor-retail), so the right answer depends on the edition. This covers 2022, 2022 with its 2024 supplement, and 2026, and shows where a rule reads differently in the other two.

Python, FastAPI, Postgres with pgvector, and LangGraph.

## How often is it right?

I wrote 144 questions for this project. The Food Code answers 128 of them, and 16 are about things it doesn't cover. I tuned on 43 and left the other 101 alone until the end. These are the results on those 101, of which 89 have an answer in the Food Code:

| | Right | Right, but cites another rule | Wrong | Gave up |
|---|---|---|---|---|
| The model alone, from memory | 54 | 20 | 14 | 1 |
| Search once, ask once | 77 | 4 | 2 | 6 |
| The full flow | 80 | 4 | 2 | 3 |
| The full flow with a second model (Gemini 3.5 Flash-Lite) | 81 | 4 | 2 | 2 |

The first three rows use Gemini 3.1 Flash-Lite. Every row recognised all 12 questions the Food Code doesn't cover.

Code does the marking, no second model involved: the number or the yes or no has to be right, and so does the rule. The live page lists every question with its answer, including the misses. After reading the misses I corrected the expected rule for two questions, because my list pointed at the wrong paragraph (`3-203.12` and `3-501.15`, both (C)). Before that, the full flow had 78 right.

Most of the gain comes from the search, so I measured that separately. How often is the right rule among the first results?

| | First | Top 3 | Top 8 |
|---|---|---|---|
| Postgres full-text search | 24% | 42% | 56% |
| BM25 | 33% | 46% | 64% |
| Vectors | 53% | 74% | 83% |
| Vectors and BM25 merged | 45% | 66% | 82% |
| The full search: merged, then reranked | 58% | 75% | 89% |
| The full search on plain 200-word chunks | 52% | 73% | 86% |

People say "chicken" and "fridge" where the Food Code says "poultry" and "refrigeration unit". That is why keyword search does badly here, and why adding it to the vectors on its own made them worse. Reading the merged list again with a reranker fixes that.

These are from my machine. The checks measure the search again on GitHub's, where the compressed models round a little differently and the full search gets 58%, 73% and 88%.

## What happens to a question

1. **Find.** Vector search and BM25 each suggest rules from the chosen edition, and a small cross-encoder sorts the best 30. The passages follow the document: a paragraph stays with its section title, its parent sentence and its table.
2. **Draft.** The language model gets eight passages and has to answer from those. If the rule it needs isn't there, it can ask for one more search in the Food Code's own words.
3. **Check.** Plain code looks up every cited rule and every temperature, time and size in the draft. A number that isn't printed in a cited rule sends the draft back once. If the second try fails too, the reply is "I could not confirm an answer", with the closest rules.

## A slip in the 2026 edition

Comparing the editions turned up a table that looks like it lost a heading. For whole roasts, 2022 lists 147°F for 134 **seconds**. The 2026 PDF prints the same rows under "Time in Minutes", which makes it 134 minutes. The numbers did not change, so I read it as a printing slip, and the answer comes with a note. It and two smaller ones are in [`data/known_slips.json`](data/known_slips.json).

## Run it

```
docker compose up --build
```

Then open http://localhost:8000. Search, rules and the recorded answers work without a key. For answers to your own questions, copy `.env.example` to `.env` and add a free Gemini or Groq key.

```
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "how long can I keep an opened pack of deli ham?", "edition": "2022"}'
```

`GET /search?q=`, `GET /rules/3-501.16(A)(2)` and `GET /changes?old=2022&new=2026` need no key either. The API docs are at `/docs`.

To repeat the measurements (no key needed, the replies are recorded):

```
uv sync --all-extras
docker compose up -d db
uv run pytest
uv run python -m evals.answers --split test --show
uv run python -m evals.retrieval --split test
```

## What is recorded, and what I have not tested

- The live page is static. The search runs in your browser with the same embedding model, but without BM25 and the reranker. No language model runs there: the test questions show recorded answers, and your own questions get the three closest rules. The right one is among those three for 77% of the 128 questions.
- The API has run on my machine and in the container that the checks start on GitHub. It is not deployed anywhere, and nobody has used it in a real kitchen.
- The replies were recorded from Gemini's free tier in December 2026. The checks on GitHub replay them and mark them again. A new run can come out slightly different.
- It covers chapters 1 to 8, which are the rules themselves. The annexes are not included.
- The text in `data/sections` is built from the FDA PDFs with `uv run foodcode build`, on my machine only. FDA's site doesn't serve the PDFs to GitHub's machines, so the checks there start from the built text.
- No health department has reviewed this, and it is not legal advice.

## Where things are

| | |
|---|---|
| [`foodcode/parse.py`](foodcode/parse.py) | Reads the PDFs into sections, paragraphs and tables, using font size and position |
| [`foodcode/search.py`](foodcode/search.py) | pgvector, BM25 in SQL, merging and reranking |
| [`foodcode/flow.py`](foodcode/flow.py), [`checks.py`](foodcode/checks.py) | The three steps above |
| [`evals/`](evals) | The questions, the marking, the recordings and the results |
| [`web/`](web) | The page. `web/check.mjs` scores its search on the same questions |

The text comes from the [FDA Food Code](https://www.fda.gov/food/retail-food-protection/fda-food-code), which is in the public domain. The search models are [bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2). The code is under the MIT license.

Made by [Muhammad Shakaib Arsalan](https://shakaib.dev).
