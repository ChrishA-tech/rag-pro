FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY rag_pro ./rag_pro
COPY data ./data
RUN pip install --no-cache-dir . && useradd --create-home app && chown -R app /app
USER app
RUN rag-pro ingest data/sample_docs --index /app/index
ENV RAG_INDEX_DIR=/app/index
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "rag_pro.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
