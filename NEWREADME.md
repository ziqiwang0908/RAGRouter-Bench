# RAGRouter Naive & Chunking Service

A FastAPI-based backend for ingesting `.pdf` and `.json` corpora, chunking documents with multiple strategies (`fixed`, `recursive`, `semantic`, `hierarchical`), indexing vectors into **Qdrant**, storing metadata and retrieval runs in **PostgreSQL** (async SQLAlchemy), and querying via **LLM Direct** or **Naive RAG** using **Groq**.

## Project Layout

```text
rag_router_platform/
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── .env
└── app/
    ├── __init__.py
    ├── main.py
    ├── core/
    │   ├── __init__.py
    │   ├── config.py
    │   └── database.py
    ├── models/
    │   ├── __init__.py
    │   └── rag.py
    ├── schemas/
    │   ├── __init__.py
    │   └── chunking.py
    ├── api/
    │   ├── __init__.py
    │   └── v1/
    │       ├── __init__.py
    │       └── routes.py
    └── services/
        ├── __init__.py
        ├── pipeline.py
        ├── ingestion/
        │   ├── __init__.py
        │   └── parsers.py
        ├── chunking/
        │   ├── __init__.py
        │   └── engine.py
        ├── indexing/
        │   ├── __init__.py
        │   └── qdrant_adapter.py
        └── retrieval/
            ├── __init__.py
            └── naive_and_llm.py
```

## Prerequisites

* **Python 3.11+**
* **Docker & Docker Compose** (for PostgreSQL 16 and Qdrant)
* **Astral `uv`** (for Python environment and dependency management)
* **Groq API Key** (for LLM completions)

## Step-by-Step Setup & Run

### 1. Create the project directory

```bash
mkdir -p rag_router_platform/app/{core,models,schemas,api/v1,services/{ingestion,chunking,indexing,retrieval}}
cd rag_router_platform
```

Place `pyproject.toml`, `docker-compose.yml`, `.env`, and the `app/` modules in their corresponding paths.

### 2. Configure `.env` for Groq

Replace `gsk_your_groq_api_key_here` in your `.env` file with your actual Groq API key.

> **Important Note on Embeddings:** Groq provides ultra-fast **LLM chat completions** (`https://api.groq.com/openai/v1`), not an embeddings endpoint.
> * For **`llm_direct`**, your Groq API key works out of the box.
> * For **`naive_rag`** and **`semantic` chunking**, you will need an embedding provider (such as OpenAI `text-embedding-3-small`, a local `sentence-transformers` model, or Ollama). Make sure `EMBEDDING_DIM` matches the model you choose.

### 3. Install dependencies with `uv`

```bash
uv sync
```

Optional fast PDF parser (`PyMuPDF`):

```bash
uv sync --extra pdf-fast
```

### 4. Start PostgreSQL and Qdrant with Docker

```bash
docker compose up -d
docker compose ps
```

Services exposed on `localhost`:

* **PostgreSQL:** `5432` (`rag_router` database)
* **Qdrant HTTP / gRPC:** `6333` / `6334`
* **Qdrant Dashboard:** `http://localhost:6333/dashboard`

### 5. Run the FastAPI server

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

On startup, `app/main.py` creates the SQLAlchemy tables (for local development) and ensures the Qdrant collection exists. Open `http://localhost:8000/docs` for the interactive Swagger UI.

## API Usage

### Health check

```bash
curl http://localhost:8000/health
```

### Ingest & index a `.pdf` or `.json` file

```bash
curl -X POST "http://localhost:8000/api/v1/ingest" \
  -F "file=@./sample_corpus.json" \
  -F "corpus_name=sample_docs" \
  -F "strategy=recursive" \
  -F "chunk_size=512" \
  -F "chunk_overlap=64" \
  -F "parent_chunk_size=1536" \
  -F "similarity_threshold=0.75"
```

Supported `strategy` values: `fixed`, `recursive`, `semantic`, `hierarchical`.

### Query with `naive_rag` or `llm_direct`

```bash
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarize the main findings.",
    "method": "naive_rag",
    "corpus_id": "<corpus_uuid_from_ingest>",
    "top_k": 5
  }'
```

```bash
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is cosine similarity?",
    "method": "llm_direct"
  }'
```

## Useful Docker Commands

```bash
# View logs
docker compose logs -f

# Stop containers (keep data)
docker compose down

# Stop containers and remove volumes (full reset)
docker compose down -v
```

## Troubleshooting

* **`ModuleNotFoundError: No module named 'app'`:** Run `uvicorn` from the root `rag_router_platform/` directory, not from inside `app/`.
* **Embedding dimension mismatch:** If you switch `EMBEDDING_MODEL` to a model with a different output size, update `EMBEDDING_DIM` in `.env` and recreate the Qdrant collection.
* **Database connection refused:** Confirm `docker compose ps` shows `postgres` healthy and `DATABASE_URL` uses `postgresql+asyncpg://`.
* **Schema migrations:** Replace `Base.metadata.create_all` in `app/main.py` with Alembic migrations once your schema stabilizes.