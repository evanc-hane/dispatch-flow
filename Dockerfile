FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DISPATCHFLOW_ARTIFACT_DIR=/app/artifacts

WORKDIR /app
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libgomp1 \
    && apt-get clean
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
RUN useradd --create-home --uid 10001 dispatchflow
USER dispatchflow

EXPOSE 8000
CMD ["uvicorn", "dispatchflow.api:app", "--host", "0.0.0.0", "--port", "8000"]
