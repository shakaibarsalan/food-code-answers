"""Two small models that run on a laptop CPU: one turns text into a vector, one scores a question
against a passage. Both are fetched once at a fixed version and checked, then run with onnxruntime.

The web page loads the same embedding file in the browser, so both searches use the same vectors.
"""

import hashlib
import urllib.request
from functools import cached_property
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from .source import ROOT

MODEL_DIR = ROOT / "data" / "models"
HUB = "https://huggingface.co"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class OnnxModel:
    repo: str
    revision: str
    sha256: str
    max_length = 512

    def _file(self, name: str) -> Path:
        path = MODEL_DIR / self.repo.split("/")[1] / Path(name).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{HUB}/{self.repo}/resolve/{self.revision}/{name}", part)
            part.rename(path)
        return path

    @cached_property
    def session(self) -> onnxruntime.InferenceSession:
        path = self._file("onnx/model_quantized.onnx")
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.sha256:
            raise ValueError(f"{path} does not match the expected checksum, delete it and try again")
        return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])

    @cached_property
    def tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(self._file("tokenizer.json")))
        tokenizer.enable_truncation(self.max_length)
        tokenizer.enable_padding()
        return tokenizer

    def run(self, texts: list) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(texts)
        feed = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        return self.session.run(None, feed)[0]


class Embedder(OnnxModel):
    """BAAI/bge-small-en-v1.5, 384 numbers per text."""

    repo = "Xenova/bge-small-en-v1.5"
    revision = "ea104dacec62c0de699686887e3f920caeb4f3e3"
    sha256 = "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"

    def _vectors(self, texts: list[str]) -> np.ndarray:
        first_token = self.run(texts)[:, 0]
        return first_token / np.linalg.norm(first_token, axis=1, keepdims=True)

    def passages(self, texts: list[str]) -> np.ndarray:
        """Vectors for these texts. Ones seen before come from a file next to the model."""
        store = MODEL_DIR / "vectors.npz"
        known = dict(np.load(store)) if store.exists() else {}
        keys = [hashlib.sha256(f"{self.sha256}{t}".encode()).hexdigest() for t in texts]
        new = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}
        if new:
            known.update(zip(new, self._embed(list(new.values())), strict=True))
            store.parent.mkdir(parents=True, exist_ok=True)
            np.savez(store, **known)
        return np.array([known[k] for k in keys])

    def _embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths pad less
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), batch):
            chosen = order[start : start + batch]
            out[chosen] = self._vectors([texts[i] for i in chosen])
        return out

    def question(self, text: str) -> np.ndarray:
        return self._vectors([QUERY_PREFIX + text])[0]


class Reranker(OnnxModel):
    """cross-encoder/ms-marco-MiniLM-L-6-v2, reads the question and the passage together."""

    repo = "Xenova/ms-marco-MiniLM-L-6-v2"
    revision = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
    sha256 = "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe"

    def scores(self, question: str, passages: list[str]) -> np.ndarray:
        return self.run([(question, p) for p in passages])[:, 0]
