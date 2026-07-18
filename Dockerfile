FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/

RUN uv pip install --system --no-cache .

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "manifest_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
