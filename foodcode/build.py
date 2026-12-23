"""PDFs to data/sections/*.jsonl. The result is committed, so this only runs when a document changes."""

from concurrent.futures import ProcessPoolExecutor

from . import passages, supplement
from .parse import parse
from .source import DOCUMENTS


def main() -> None:
    with ProcessPoolExecutor(len(DOCUMENTS)) as pool:
        parsed = dict(zip(DOCUMENTS, pool.map(parse, DOCUMENTS), strict=True))
    parsed["2022-amended"] = supplement.apply(parsed["2022"], parsed.pop("2022-supplement"))
    for edition in passages.EDITIONS:
        passages.save(parsed[edition])
        print(f"{edition}: {len(parsed[edition])} sections")
