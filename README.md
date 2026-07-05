# Self-Healing RAG Pipeline

> A retrieval-augmented generation pipeline with a critic-driven self-correction loop, built with LangGraph, FastAPI, FAISS, and multi-provider LLM failover.


![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Latest-green)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful-orange)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-red)
![License](https://img.shields.io/badge/License-MIT-yellow)
![CI](https://github.com/ishreya-dev/Self-Healing-RAG-Pipeline/actions/workflows/tests.yml/badge.svg)

## Table of Contents

- [Overview](#overview)
- [Why Self-Healing RAG](#why-self-healing-rag)
- [Features](#features)
- [Architecture](#architecture)
- [Folder Structure](#folder-structure)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Environment Variables](#environment-variables)
- [Running Locally](#running-locally)
- [API Endpoints](#api-endpoints)
- [Example Requests and Responses](#example-requests-and-responses)
- [Testing](#testing)
- [Health Monitoring](#health-monitoring)
- [Provider Failover](#provider-failover)
- [Highlights](#highlights)
- [Future Improvements](#future-improvements)
- [License](#license)

## Overview

This project implements a self-healing RAG workflow using FastAPI, LangGraph, FAISS, and a provider-based LLM layer. The main goal is to reduce hallucinations by validating each generated answer against the retrieved context before returning it.

## Why Self-Healing RAG

Traditional RAG systems can still produce hallucinated or unsupported answers when retrieved context is incomplete or the model drifts from the evidence. This project adds a critic-driven validation loop: every generated answer is checked against the retrieved evidence, and if it isn't sufficiently grounded, the pipeline rewrites the query, retrieves new context, and regenerates the answer before responding — instead of silently returning an unverified result.

This loop specifically:

- validates every generated answer against retrieved evidence
- detects unsupported or ungrounded claims
- rewrites ambiguous or under-specified queries
- retries retrieval automatically
- returns a grounded response whenever possible, or a clear fallback when it can't

![alt text](<Screenshot 2026-07-03 194859.png>)
![alt text](<Screenshot 2026-07-03 194942.png>)

## Features

- Retrieve relevant document chunks from a FAISS index
- Generate answers with an LLM using the retrieved context
- Critique generated answers and mark them as grounded or not grounded
- Rewrite the query and retry when critique fails
- Support multiple LLM providers with configurable priority and failover
- Expose health, metrics, and provider status through HTTP endpoints
- Collect structured logs and basic runtime metrics

## Architecture

The request flow is:

1. Receive a query through the FastAPI API
2. Run the LangGraph pipeline
3. Retrieve relevant chunks from the vector store
4. Generate an answer from the retrieved context
5. Critique the answer against the retrieved evidence
6. Retry with a rewritten query if needed
7. Return a grounded answer or a fallback response

```text
Client
   │
FastAPI
   │
LangGraph
   │
Retrieve
   │
Generate
   │
Critique
 ┌─PASS──────────────► Response
 │
 └─FAIL
      │
Rewrite Query
      │
Retrieve (loop)
```

```mermaid
flowchart TD
    Client[Client] --> FastAPI[FastAPI]
    FastAPI --> Pipeline[LangGraph Pipeline]
    Pipeline --> Retrieve[Retrieve]
    Retrieve --> Generate[Generate]
    Generate --> Critique[Critique]
    Critique -->|Pass| Response[Response]
    Critique -->|Fail| Rewrite[Rewrite Query]
    Rewrite --> Retrieve

    Retrieve --> FAISS[FAISS]
    Retrieve --> Embeddings[Embeddings BGE]
    FAISS --> KB[Knowledge Base]

    Generate --> Groq[Groq]
    Generate --> Ollama[Ollama]
    Generate --> OpenRouter[OpenRouter]

    Health[Health Service] --> FastAPI
    Metrics[Metrics] --> FastAPI
```

### Components

| Component | Responsibility |
| --- | --- |
| FastAPI | Handles incoming API requests |
| LangGraph | Orchestrates the cyclic retrieve → generate → critique workflow |
| Retriever | Retrieves top-K relevant chunks from FAISS |
| Generator | Generates answers using the configured LLM |
| Critic | Evaluates whether the generated answer is fully grounded |
| Query Rewriter | Improves the query before retrying retrieval |
| Provider Manager | Handles Groq, Ollama, and OpenRouter failover |
| Health Service | Provides diagnostics and runtime health information |

## Folder Structure

```text
.github/         GitHub Actions workflows
api/             FastAPI application and request schemas
config/          Configuration and logging settings
data/            Sample data and generated artifacts
docs/            Architecture notes and ADRs
embeddings/      Embedding provider implementations
graph/           LangGraph workflow, nodes, and routing
health/          Health, metrics, and provider status services
llm/             LLM provider interface, registry, manager, and providers
observability/   Logging and tracing helpers
prompts/         Prompt templates
raw_docs/        Source documents used for ingestion
retrieval/       FAISS index and chunk store integration
scripts/         Utility scripts for ingestion and indexing
tests/           Unit and integration tests
```

## Tech Stack

| Layer | Tools |
| --- | --- |
| Backend | Python 3.11, FastAPI, Pydantic, Uvicorn |
| Workflow | LangGraph |
| Retrieval | FAISS, SentenceTransformers (BAAI/bge-small-en-v1.5) |
| LLM Providers | Groq, Ollama, OpenRouter |
| Testing | Pytest |
| Monitoring | Structured logging, health endpoints, metrics |

## Installation

```bash
git clone <repository-url>
cd Self-Healing_RAG-Pipeline
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Variables

| Variable | Purpose |
| --- | --- |
| LLM_PRIORITY | Comma-separated provider priority order |
| GROQ_API_KEY | API key for Groq |
| OPENROUTER_API_KEY | API key for OpenRouter |
| OLLAMA_BASE_URL | Base URL for Ollama |
| EMBEDDING_PROVIDER | Embedding provider name |
| EMBEDDING_MODEL | Embedding model name |
| TOP_K | Number of chunks to retrieve |
| SIMILARITY_THRESHOLD | Similarity threshold for retrieval |
| MAX_RETRIES | Maximum number of retry cycles |
| FAISS_INDEX_PATH | Path to the FAISS index file |
| CHUNK_STORE_PATH | Path to the chunk store file |
| LOG_LEVEL | Logging level |
| LANGSMITH_TRACING | Enable LangSmith tracing |

## Running Locally

```bash
uvicorn api.main:app --reload --port 8000
```

Interactive API documentation is available at `/docs` and `/redoc` once the server is running.

## API Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| /query | POST | Run the self-healing query pipeline |
| /health | GET | Lightweight health check |
| /health/detailed | GET | Detailed diagnostics |
| /metrics | GET | Runtime metrics |
| /providers | GET | Provider status and configuration |
| /docs | GET | Swagger UI documentation |
| /redoc | GET | ReDoc documentation |

## Example Requests and Responses

### POST /query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the refund policy?", "include_trace": true}'
```

```json
{
  "answer": "The policy allows returns within 30 days.",
  "status": "GROUNDED",
  "retry_count": 0,
  "trace": [],
  "metadata": {
    "provider": "groq"
  }
}
```

### GET /health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "timestamp": "2026-07-03T00:00:00+00:00",
  "version": "1.0.0",
  "services": {
    "api": "healthy",
    "faiss": {
      "status": "healthy",
      "index_loaded": true
    },
    "embeddings": {
      "status": "healthy"
    }
  }
}
```

### Sample self-healing trace

When `include_trace` is enabled, a failed critique triggers a query rewrite and a second retrieval cycle before responding:

```json
{
  "status": "GROUNDED",
  "retry_count": 1,
  "trace": [
    { "cycle": 1, "retrieved_count": 2, "critique_verdict": "FAIL" },
    { "cycle": 2, "retrieved_count": 3, "critique_verdict": "PASS" }
  ]
}
```

## Testing

Run the test suite from the project root:

```bash
pytest
```

The repository includes unit, integration, graph, and API tests under `tests/`.

**97 tests passing**

![alt text](<Screenshot 2026-07-05 131301.png>)
97 tests passing with no project-level warnings. The remaining warning originates from FastAPI/Starlette's current TestClient implementation and will disappear once the ecosystem fully migrates to httpx2.

## Health Monitoring

- `/health` returns a lightweight readiness and liveness summary
- `/health/detailed` returns detailed diagnostics, including FAISS and embedding status
- `/metrics` returns runtime information for the application, knowledge base, LLM providers, pipeline execution, and performance counters
- `/providers` returns LLM provider status and configuration

## Provider Failover

The LLM layer supports provider failover through a priority-based provider manager. Providers are attempted in the order defined by `LLM_PRIORITY`, and the system moves to the next configured provider when a request fails or times out.


## Highlights

- Critic-driven self-correction loop that catches ungrounded answers before they're returned
- LangGraph-based cyclic execution graph (not a linear chain)
- Automatic query rewriting and retry on failed critique
- Multi-provider LLM failover across Groq, Ollama, and OpenRouter
- FAISS vector search with local BGE embeddings
- Health diagnostics, runtime metrics, and provider status endpoints
- Structured logging throughout the pipeline
- Automated test suite covering unit, integration, graph, and API layers

## Future Improvements

- Hybrid retrieval (dense + BM25)
- Streaming responses
- Citation-aware answer generation
- Configurable critic strategies
- Conversation memory
- Multiple knowledge bases
- More advanced provider health monitoring and circuit breaking

## License

This project is licensed under the MIT License.
