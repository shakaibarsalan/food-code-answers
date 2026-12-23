"""foodcode index | ask | search | changes | build"""

import argparse
import os
import sys

from . import editions, passages


def main() -> None:
    parser = argparse.ArgumentParser(prog="foodcode")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="load the sections into Postgres")
    commands.add_parser("build", help="read the PDFs again and rewrite data/sections")
    for name in ("ask", "search"):
        command = commands.add_parser(name)
        command.add_argument("question")
        command.add_argument("--edition", default="2026", choices=list(passages.EDITIONS))
    changes = commands.add_parser("changes", help="what differs between two editions")
    changes.add_argument("old", choices=list(passages.EDITIONS))
    changes.add_argument("new", choices=list(passages.EDITIONS))
    args = parser.parse_args()

    if args.command == "index":
        from .index import main as run

        run()
    elif args.command == "build":
        from .build import main as run

        run()
    elif args.command == "changes":
        _changes(args.old, args.new)
    else:
        _ask(args)


def _ask(args: argparse.Namespace) -> None:
    from .flow import Flow
    from .index import DATABASE
    from .llm import ChatModel
    from .models import Embedder, Reranker
    from .search import Search, connect

    find = Search(connect(DATABASE), Embedder(), Reranker())
    if args.command == "search":
        for hit in find(args.question, args.edition):
            print(f"{hit.section}{hit.labels[0] if hit.labels else ''}  {hit.title}  (page {hit.page})")
        return
    try:
        model = ChatModel(os.environ.get("MODEL", "gemini/gemini-3.1-flash-lite"))
        answer = Flow(find, model)(args.question, args.edition)
    except KeyError as missing:
        sys.exit(f"{missing.args[0]} is not set. A free key is enough, see the README.")
    print(answer.text)
    for rule in answer.rules:
        print(f"\n  {rule['rule']}  {rule['title']}  (page {rule['page']} of the {rule['source']} PDF)")
        for other in editions.compare(rule["rule"], args.edition):
            if other["change"] != "same":
                print(f"    {other['change']} in {passages.EDITIONS[other['edition']]}")
    for note in answer.notes:
        print(f"\n  Note: {note}")


def _changes(old: str, new: str) -> None:
    names = {**editions.sections(old), **editions.sections(new)}
    for kind, numbers in editions.changed_sections(old, new).items():
        print(f"\n{kind}: {len(numbers)}")
        for number in numbers:
            print(f"  {number}  {names[number].title}")
    print("\nnumbers and units that differ")
    for rule, gone, come in editions.number_changes(old, new):
        print(f"  {rule}: {gone or '-'}  became  {come or '-'}")


if __name__ == "__main__":
    main()
