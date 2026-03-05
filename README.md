## Agentic Backend RAG Application

Headless Python backend that ingests the Cyber Ireland 2022 report PDF, indexes text + tables, and answers questions with page-cited evidence.

### Setup

- **Python**: 3.11+
- **Install**:

```bash
uv sync
```

- **Ollama models** (local):
  - Chat: `qwen3.5:9b`
  - Embeddings: `bge-m3`
- Put the PDF in the project root as:
  - `State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf`

### Run API

```bash
uv run uvicorn app:app --reload
```

Request:

```json
{ "question": "What is the total number of jobs reported, and where exactly is this stated?", "include_trace": true }
```

Response:

- `answer`: final answer (should include page citations)
- `trace` (optional): tool calls/results + reasoning steps

### ETL / Indexing

Index creation happens automatically on startup via `db.get_vector_db()` and persists to `./chroma_db`.
To rebuild: delete `./chroma_db` and restart the API.

### Evaluation (3 required queries + logs)

```bash
uv run python evaluation_runner.py
```

Outputs:

- `logs/test1_verification.json`
- `logs/test2_data_synthesis.json`
- `logs/test3_forecasting.json`

Each JSON contains `{ "answer": "...", "trace": [...] }`.

### Architecture (why this works)

- **ETL**: `unstructured` (hi-res) + table extraction → Markdown-like text chunks with `page_number` metadata.
- **Retrieval**: Chroma embeddings + BM25 + multi-query expansion + Flashrank reranking.
- **Agent**: tool-first LangGraph agent with self-correction + mandatory `python_math` for calculations.

### Limitations

- Requires local Ollama and enough resources for `qwen3.5:9b`.
- Chroma is local/single-node (fine for assignment; production would use managed storage + observability).

