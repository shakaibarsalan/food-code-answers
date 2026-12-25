"""The three FDA documents, where they live, and a checked download."""

import hashlib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdf"


@dataclass(frozen=True)
class Document:
    name: str
    title: str
    url: str
    sha256: str
    first_page: int  # zero-based, first page of the rules
    last_page: int  # zero-based, one past the last page of the rules


DOCUMENTS = {
    "2022": Document(
        "2022",
        "FDA Food Code 2022",
        "https://www.fda.gov/media/164194/download",
        "aa523bbee8e4fd90a2b6eb9394943c724b74949c0046fa6e0f147a5348f6d93f",
        21,
        182,
    ),
    "2022-supplement": Document(
        "2022-supplement",
        "Supplement to the 2022 Food Code",
        "https://www.fda.gov/media/183271/download",
        "e4d24835717691dfd8c8465f038230cf8686a396751ca267a7882e51ad438a1d",
        17,
        29,
    ),
    "2026": Document(
        "2026",
        "FDA Food Code 2026",
        "https://www.fda.gov/media/194741/download",
        "a608605db1a44d07fc9255db281175a933b4290597b4dc4cf58e035158fc8e06",
        28,
        194,
    ),
}


def download(name: str) -> Path:
    """Return the local PDF, fetching it first if needed. A changed file is an error, not a surprise."""
    doc = DOCUMENTS[name]
    path = PDF_DIR / f"{name}.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(doc.url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{doc.url} answered {error.code}") from None
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != doc.sha256:
        raise ValueError(f"{path.name} is not the file this was built from (sha256 {found})")
    return path
