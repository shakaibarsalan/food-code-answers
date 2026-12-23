FROM python:3.13-slim

RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY foodcode ./foodcode
RUN uv sync --frozen --no-dev --compile-bytecode
COPY data ./data
COPY evals ./evals
COPY web ./web
ENV PATH="/app/.venv/bin:$PATH"

# The models, the vectors and the page are part of the image, so a container starts without downloading anything.
RUN python -m web.build && python -c "from foodcode.models import Reranker; Reranker().scores('a', ['b'])"

RUN useradd --system --home /app foodcode && chown -R foodcode data
USER foodcode
EXPOSE 8000
CMD ["sh", "-c", "foodcode index && uvicorn foodcode.api:app --host 0.0.0.0 --port 8000"]
