# pydantic_graph_rag_eval

Minimal extracted repo for running and evaluating a Pydantic-AI + Pydantic-Graph RAG agent.

## Repo layout

- `api/`
  - `vercel_ai_fastapi_server.py` — FastAPI server exposing chat endpoints.
- `graphs/`
  - `betagraph_golden_example_nonbeta.py` — **Primary** graph used by the FastAPI server.
  - `betagraph_golden_example_v2.py` — Alternate graph implementation (kept for reference/experimentation).
  - `diagrams/` — output folder for mermaid diagrams (when enabled).
- `utils/`
  - `betagraph_nonbeta_support.py` — shared helpers (dotenv loading, JSON extraction, MLflow helpers, JSONL recorder, etc.).
  - `run_retrieval_regression_via_fastapi.py` — regression runner that hits the FastAPI endpoint and writes results to `results/`.
  - `tools/` — RAG tools + utilities
    - `rag_tools.py` — agent-callable RAG tools (calls retriever directly)
    - `utils/rag_hierarchical_retriever.py` — Qdrant-backed hierarchical retriever
    - `utils/rag_document_processor.py` — document excerpt serving engine
- `nodes/`
  - `langgraph_safeguards/policies/*.txt` — input + output safeguard policy prompts.
- `datasets/`
  - `retrieval_regression_cases.json` — regression dataset.
- `results/`
  - output directory for regression results (gitignored).
- `docs/`
  - `SSE_EVENTS.md` — reference for the SSE event types emitted by `/api/chat`.

## Quick start

1. Copy env file:

```bash
cp .env.example .env
```

2. Edit `.env` for your environment:

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY` (required for non-local base URL)
- `OPENAI_MODEL` / `OPENAI_MAIN_MODEL` / `OPENAI_SAFEGUARD_MODEL`

### Run with `uv` (preferred)

Start the FastAPI server:

```bash
uv run python -m uvicorn api.vercel_ai_fastapi_server:app --host 127.0.0.1 --port 8080 --reload
```

### Run with `python/pip`

Create a venv and install deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the server:

```bash
python -m uvicorn api.vercel_ai_fastapi_server:app --host 127.0.0.1 --port 8080 --reload
```

## API endpoints

### `POST /api/chat` (SSE)

- **Response**: `text/event-stream`
- **Frames**: each SSE frame is `data: {json}`
- **Event reference**: see `docs/SSE_EVENTS.md`

Example:

```bash
curl -N -X POST http://127.0.0.1:8080/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"conversation_id":"conv_test"}'
```

Optional persistence (disabled by default):

- Set `BETAGRAPH_JSONL_SAVE_ENABLE=1` to append each JSONL response to `BETAGRAPH_JSONL_SAVE_PATH`.
- By default, this writes to `results/chat_jsonl_runs.jsonl`.

### `POST /api/chat_jsonl` (single JSONL line)

- **Response**: `application/jsonl`
- **Body**: typically one JSON object line representing the run (MLflow-eval-friendly)

Example:

```bash
curl -s -X POST http://127.0.0.1:8080/api/chat_jsonl \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"conversation_id":"conv_test"}'
```

## Regression runner

Runs retrieval regression cases against the running FastAPI server and writes JSON results into `results/`.

Run 1 case:

```bash
BETAGRAPH_REGRESSION_MAX_CASES=1 \
BETAGRAPH_ENDPOINT_URL=http://127.0.0.1:8080/api/chat \
uv run python utils/run_retrieval_regression_via_fastapi.py
```

Outputs:

- `results/retrieval_regression_results.json`
- (and some subset files)

## Environment variables

- `.env.example` is **curated** to only include vars referenced by the current extracted codebase.
- The code loads `.env` from **repo root** by default.
  - Override with `BETAGRAPH_DOTENV_PATH` (absolute or relative to repo root).

Key groups:

- Model endpoint: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_MAIN_MODEL`, `OPENAI_SAFEGUARD_MODEL`, `OPENAI_REASONING`
- Server: `BETAGRAPH_STREAM_AGENT`
- RAG/Qdrant: `BETAGRAPH_RAG_ENABLE`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`, `QDRANT_*_VECTOR_NAME`
- MLflow: `BETAGRAPH_MLFLOW_TRACE_ENABLE`, `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`
- JSONL output controls: `BETAGRAPH_JSONL_*`
- Regression runner: `BETAGRAPH_ENDPOINT_URL`, `BETAGRAPH_REGRESSION_*`

## Post-transfer verification checklist

- Imports:
  - `uv run python -c "from api.vercel_ai_fastapi_server import app"`
  - `uv run python -c "from graphs.betagraph_golden_example_nonbeta import run_graph_once_jsonl"`
- Server startup:
  - `uv run python -m uvicorn api.vercel_ai_fastapi_server:app --port 8080`
- Endpoint checks:
  - `/api/chat` emits SSE frames and includes a `final` event.
  - `/api/chat_jsonl` returns parseable JSONL with expected fields.
- Policies:
  - Ensure `nodes/langgraph_safeguards/policies/*.txt` exists and requests are blocked/refused as expected.
- RAG:
  - With `BETAGRAPH_RAG_ENABLE=0` the graph still answers.
  - With `BETAGRAPH_RAG_ENABLE=1` and a reachable Qdrant, retrieval tools run.
- Regression runner:
  - `BETAGRAPH_REGRESSION_MAX_CASES=1` writes into `results/`.

## Docker Compose (future)

When we add a `docker-compose.yml`, recommended services:

- `qdrant` — vector store (port `6333`)
- `mlflow` — tracking server (port `5005`)
- `app` — this FastAPI server (port `8080`)

At that point, we should:

- Move the recommended values into `docker-compose.yml` environment blocks.
- Add a `Makefile` or `justfile` targets:
  - `make up` / `make down`
  - `make server`
  - `make regression`
