"""One small client for any OpenAI-style chat endpoint, with replies that can be recorded and replayed.

CI has no API key. It replays the replies stored in evals/recordings, so a changed prompt or a changed
search result shows up as a missing recording instead of passing silently.
"""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "ollama": ("http://127.0.0.1:11434/v1", ""),
}


class NotRecorded(LookupError):
    pass


@dataclass
class Reply:
    data: dict
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0


class ChatModel:
    """name is "provider/model", for example "groq/qwen/qwen3.8-27b".

    patience is how many seconds to keep trying. A test run can sit out a rate limit, a person can't.
    """

    def __init__(self, name: str, recordings: Path | None = None, live: bool = True, patience: float = 600):
        self.name, self.patience = name, patience
        self.provider, self.model = name.split("/", 1)
        self.live = live
        self.http = httpx.Client()  # one connection, kept open between questions
        self.file = recordings / f"{name.replace('/', '_')}.jsonl" if recordings else None
        self.known: dict[str, dict] = {}
        if self.file and self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.known[row["key"]] = row

    def key(self, messages: list[dict], schema: dict) -> str:
        asked = json.dumps([self.name, messages, schema], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(asked.encode()).hexdigest()[:24]

    def ask(self, messages: list[dict], schema: dict) -> Reply:
        key = self.key(messages, schema)
        if key in self.known:
            row = self.known[key]
            return Reply(row["data"], row["tokens_in"], row["tokens_out"], row["seconds"])
        if not self.live:
            raise NotRecorded(f"no recorded reply from {self.name} for this prompt")
        reply = self._call(messages, schema)
        if self.file:
            row = {"key": key, "data": reply.data, "tokens_in": reply.tokens_in}
            row |= {"tokens_out": reply.tokens_out, "seconds": reply.seconds}
            self.known[key] = row
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.file, "a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        return reply

    def _call(self, messages: list[dict], schema: dict) -> Reply:
        base, variable = PROVIDERS[self.provider]
        headers = {"Authorization": f"Bearer {os.environ[variable]}"} if variable else {}
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
        }
        problem = "no answer"
        end = time.perf_counter() + self.patience
        for attempt in range(6):
            start = time.perf_counter()
            if start >= end:
                break
            limit = min(90, end - start)
            try:
                response = self.http.post(
                    f"{base}/chat/completions", headers=headers, json=body, timeout=limit
                )
            except httpx.TransportError as error:
                problem = type(error).__name__
                time.sleep(max(0, min(2 * (attempt + 1), end - time.perf_counter())))
                continue
            if response.status_code == 429 or response.status_code >= 500:
                problem = f"{response.status_code} {response.text[:200]}"
                wait = _wanted_wait(response) or 5 * (attempt + 1)
                if wait > 90 or time.perf_counter() + wait > end:
                    break  # the daily quota, or nobody will wait that long
                time.sleep(wait)
                continue
            if response.status_code >= 400:
                raise RuntimeError(f"{self.name}: {response.status_code} {response.text[:300]}")
            payload = response.json()
            try:
                data = json.loads(payload["choices"][0]["message"]["content"])
            except (json.JSONDecodeError, KeyError, TypeError):
                problem = "the reply was not JSON"
                continue
            usage = payload.get("usage") or {}
            return Reply(
                data,
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
                round(time.perf_counter() - start, 2),
            )
        raise RuntimeError(f"{self.name} did not answer: {problem}")


def _wanted_wait(response: httpx.Response) -> float:
    """Groq puts the wait in a header, Gemini puts it in the body as "retryDelay": "1402s"."""
    hint = re.search(r'"retryDelay":\s*"([\d.]+)s"', response.text)
    return float(response.headers.get("retry-after") or (hint[1] if hint else 0))
