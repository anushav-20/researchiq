# One image for the API and the Streamlit UI (docker-compose picks the command).
#
#   docker build -t researchiq .                            # offline-capable image
#   docker build -t researchiq --build-arg WITH_MODELS=1 .  # also bundles BGE embeddings + BGE reranker
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    RIQ_DATA_DIR=/data RIQ_CHROMA_PATH=/data/chroma HF_HOME=/opt/hf ANONYMIZED_TELEMETRY=False

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

ARG WITH_MODELS=0
RUN pip install ".[ui]" \
 && if [ "$WITH_MODELS" = "1" ]; then \
      pip install --extra-index-url https://download.pytorch.org/whl/cpu torch sentence-transformers \
   && python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"; \
    fi

RUN useradd --create-home --uid 10001 riq && mkdir -p /data && chown -R riq /data /opt
USER riq
VOLUME /data
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=4).status == 200 else 1)" || exit 1

CMD ["uvicorn", "researchiq.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
