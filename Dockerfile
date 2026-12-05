FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md SUBMISSION.md ./
COPY data/ ./data/
COPY src/ ./src/
COPY tests/ ./tests/

EXPOSE 8000

CMD ["python", "-m", "yubi_bond_engine.cli"]
