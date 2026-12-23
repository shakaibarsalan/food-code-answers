FROM python:3.13-slim

RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY foodcode ./foodcode
RUN uv sync --frozen --no-dev --compile-bytecode
COPY data ./data
ENV PATH="/app/.venv/bin:$PATH"

# The two models are part of the image, so a new container answers its first question without a download.
RUN python -c "from foodcode.models import Embedder, Reranker; Embedder().question('a'); Reranker().scores('a', ['b'])"

RUN useradd --system --home /app foodcode && chown -R foodcode data
USER foodcode
EXPOSE 8000
CMD ["sh", "-c", "foodcode index && uvicorn foodcode.api:app --host 0.0.0.0 --port 8000"]
