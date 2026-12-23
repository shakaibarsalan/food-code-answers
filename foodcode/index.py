"""Load data/sections into Postgres."""

import os
import time

from . import passages, search
from .models import Embedder

DATABASE = os.environ.get("DATABASE_URL", "postgresql://foodcode:foodcode@127.0.0.1:5546/foodcode")


def main() -> None:
    start = time.perf_counter()
    pieces = passages.all_passages()
    vectors = search.load(search.connect(DATABASE), pieces, Embedder())
    print(f"{len(pieces)} passages, {vectors} of them different, in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
