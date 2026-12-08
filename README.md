# Personal Research Agent

An agentic RAG system that answers questions from **your own PDFs** and **live web search**, and cites every claim.

Ask a question and the agent plans it, picks its own tools, checks whether the evidence is enough, writes an answer with numbered citations, **verifies those citations in code**, and saves a Markdown report with a source list.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-agent-green) ![Postgres](https://img.shields.io/badge/Postgres-pgvector-336791) ![MCP](https://img.shields.io/badge/MCP-tools-orange) ![tests](https://img.shields.io/badge/tests-77-brightgreen)

<!-- Add a screenshot or GIF of the Streamlit UI here: ![demo](docs/demo.gif) -->

## Why this project

Plain RAG retrieves a few chunks and hopes the model uses them. This project focuses on the parts that usually break in practice:

- **Does the answer have evidence?** An evidence-checking loop sends the agent back to search when the first round is not enough.
- **Can you trust the citations?** A deterministic check (no LLM) rejects answers that cite sources that do not exist or leave claims uncited, and forces a rewrite.
- **Are tool failures hidden?** No. A failed tool is logged and shown as a note in the report, so the reader knows what the answer is based on.
- **Does it still work when it changes?** An eval suite and 77 tests measure tool selection, citation validity and faithfulness.

## How it works

```
question
   │
   ▼
 plan ──► select_tools ──► execute_tools ──► check_evidence ──(not enough)──┐
            ▲   (Claude picks     (MCP: documents,      │                    │
            │    the tools)        web search, fetch)   │ enough             │
            └──────────── follow-up queries ────────────┼────────────────────┘
                                                        ▼
                              answer ──► check_citations ──(bad citations)──┐
                                ▲                         │                  │
                                └─────────────────────────┼──────────────────┘
                                                          ▼ ok
                                                      finalize ──► reports/<date>-<slug>.md
```

| Step                      | What happens                                                                                                                                          |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **plan**            | Splits the question into at most 3 sub-questions.                                                                                                     |
| **select_tools**    | Claude chooses MCP tools (`search_documents`, `web_search`, ...) and their queries. Documents are always searched at least once per sub-question. |
| **execute_tools**   | Runs calls in parallel, deduplicates, builds numbered evidence, reads the top web page in full.                                                       |
| **check_evidence**  | Is the evidence enough? If not, it proposes follow-up queries. **Retry loop 1.**                                                                |
| **answer**          | Writes the answer using only the numbered evidence.                                                                                                   |
| **check_citations** | Plain-code check: every `[n]` must exist and claims must be cited. If it fails, the answer is rewritten with feedback. **Retry loop 2.**      |
| **finalize**        | Renumbers citations, merges chunks of the same source into one entry, adds notes, saves the report.                                                   |

### Retrieval

Document search is hybrid, in three stages:

1. **Semantic search** with pgvector (`bge-small-en-v1.5`, HNSW cosine index)
2. **BM25 keyword search**, merged with the semantic results using **Reciprocal Rank Fusion**
3. **Cross-encoder reranking** (`bge-reranker-base`) of the fused candidates

Chunking is sentence-aware, so a sentence is never cut in half.

## Tech stack

| Area          | Choice                                                                           |
| ------------- | -------------------------------------------------------------------------------- |
| LLM           | Claude (`langchain-anthropic`), cheap default `claude-haiku-5-5`             |
| Orchestration | LangGraph `StateGraph` with two conditional retry loops                        |
| Tools         | MCP servers (FastMCP, stdio) via `langchain-mcp-adapters`, persistent sessions |
| Storage       | Postgres 16 + pgvector, `psycopg` 3                                            |
| Retrieval     | fastembed, `rank_bm25`, RRF, cross-encoder reranker                            |
| Web           | `ddgs` search, `httpx` page fetch                                            |
| Serving       | FastAPI (plain + server-sent-event streaming), Streamlit chat UI                 |
| Observability | Langfuse tracing (one trace per run, a span per node)                            |
| Quality       | pytest (77 tests), custom eval suite with LLM-as-judge                           |

## Design decisions

- **Citation checking is code, not another LLM call.** It is deterministic, free and cannot be talked out of a failure. The LLM is used only where judgment is needed.
- **Tools live behind MCP.** The agent does not import retrieval or web code. It discovers tools at runtime, so a new tool is a new server, not a change to the graph. Sessions stay open, so the embedding model loads once.
- **Bounded loops.** Both retry loops have hard limits (`MAX_EVIDENCE_RETRIES`, `MAX_ANSWER_RETRIES`), so cost and latency stay predictable.
- **Failures are visible.** Tool errors go to the log, to the API `tool_log` and to the report notes instead of quietly producing a weaker answer.
- **Forced document search.** Left alone, the model often picked only the web for general questions and ignored the user's files. The agent now always searches the documents too.
- **Real-database tests.** Seven tests run the actual SQL against Postgres. They caught a real bug (`vector <=> double precision[]`) that fake-store tests would have missed.
- **Cheap by default.** A small model for every node, capped output tokens, and cached web responses in evals.

## Quick start

Requires Python 3.11+, Docker, and an Anthropic API key with credits.

```bash
git clone <this-repo> && cd Personal-Research-Agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` (never commit it):

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=postgres
POSTGRES_PASSWORD=change-me
POSTGRES_DB=postgres
```

Then:

```bash
docker compose up -d                  # Postgres + pgvector
# put .pdf / .md / .txt files in data/pdfs/
python -m src.rag.ingest              # chunk, embed, store
python diagnose.py                    # optional: check every component
uvicorn src.api.main:app --reload     # API on http://localhost:8000/docs
streamlit run ui/app.py               # chat UI on http://localhost:8501
```

Try it:

```bash
curl -X POST http://localhost:8000/research -H "Content-Type: application/json" \
     -d '{"query": "What is retrieval in open-domain QA?"}'
```

### Example output

```markdown
# What is retrieval in open-domain QA

Retrieval is the first stage of a two-stage design: a retriever selects a small
set of passages that may contain the answer, and a reader then extracts it.

- **Why it is needed:** the corpus can hold millions of documents, so a retriever
  must narrow it down before the reader runs .
- **Methods:** sparse models such as TF-IDF and BM25, and dense retrievers such
  as DPR 

## Sources

1. 2004.04906v3 (local document: 2004.04906v3.pdf)
```

## API

| Method | Path                 | Description                                                                              |
| ------ | -------------------- | ---------------------------------------------------------------------------------------- |
| GET    | `/health`          | Model, indexed chunk count, loaded MCP tools                                             |
| POST   | `/research`        | `{"query", "session_id"?}` returns `report`, `sources`, `warnings`, `tool_log` |
| POST   | `/research/stream` | Same as server-sent events, one `progress` event per step                              |
| POST   | `/ingest`          | Re-ingest `data/pdfs/`                                                                 |

## Evaluation

`python -m eval.run_agent_eval` runs the agent on `eval/dataset.jsonl` and reports:

- **Tool selection:** did the model call the expected tools in its first round?
- **Citation validity:** do all cited numbers exist, and what share of claims is uncited?
- **Keyword and source recall:** does the answer contain the expected facts and cite the right file?
- **Faithfulness** (`--judge`): share of claims the evidence supports, graded by a stronger LLM.
- **Retry rates and latency:** how often each loop fires.

Web calls are cached, so reruns are free and reproducible.

<!-- Fill in after your first real run:
| Metric | Result |
|---|---|
| Tool selection (recall) | xx% |
| Citation validity | xx% |
| Faithfulness | xx% |
| Median latency | xx s |
-->

## Tests

```bash
pytest
```

70 tests need no API key, database or network (fake MCP server and scripted fake models): chunking, hybrid retrieval, citation checking, report building, both retry loops, the API, the eval scoring and the UI. 7 more run the real SQL against Postgres and skip themselves when it is not running.

## Project structure

```
src/
├── agent/        # LangGraph: state, nodes, graph, report, llm, mcp_client
├── api/          # FastAPI app
├── mcp_servers/  # document_server (search/list/read), web_search_server (search/fetch)
├── rag/          # ingest.py, pipeline.py (pgvector + BM25 + RRF + rerank)
├── config.py     # settings from .env
└── observability.py
ui/app.py         # Streamlit chat UI
eval/             # dataset, runner, LLM judge, web cache
tests/            # pytest suite
data/pdfs/        # your documents
reports/          # generated reports
```

More detail (all settings, troubleshooting, evaluation options) is in [docs/REFERENCE.md](docs/REFERENCE.md).
