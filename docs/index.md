# ai-rag-api

> **Owner:** group:default/team-transformation | **System:** system:default/unisys | **Status:** Experimental

A RAG API backend service powered by LangChain and MongoDB Atlas

## Stack

| Layer | Technology |
|---|---|
| Framework | Python 3.12 + FastAPI |
| RAG Engine | LangChain |
| LLM Provider | openai / `gpt-3.5-turbo` |
| Embeddings | openai / `text-embedding-3-small` |
| Vector Store | MongoDB Atlas Vector Search |
| DB | `rag-db.rag-documents` |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat/completions` | RAG query: retrieve docs + LLM answer |
| `POST` | `/embeddings/embed` | Ingest document chunk into MongoDB |
| `GET` | `/-/health` | Liveness check |
| `GET` | `/-/ready` | Readiness check |
| `GET` | `/-/metrics` | Prometheus metrics |

## Quick Start

```bash
pip install -r requirements.txt
cp default.env .env
# Edit .env — fill in MONGODB_CLUSTER_URI, LLM_API_KEY, EMBEDDINGS_API_KEY
uvicorn main:app --port 3000 --reload
# Swagger UI → http://localhost:3000/docs
```

## Ingest a Document

```bash
curl -X POST http://localhost:3000/embeddings/embed \
  -H 'Content-Type: application/json' \
  -d '{"text": "LangChain is a framework for building LLM applications.", "metadata": {"url": "https://docs.langchain.com"}}'
```

## Ask a Question

```bash
curl -X POST http://localhost:3000/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"chat_query": "What is LangChain?", "chat_history": []}'
```

## Deployment

Container: `jfrog.company.com/ai-infra/ai-rag-api`
Namespace: `development`
Port: `3000`

## Project Structure

```
├── main.py                     ← FastAPI app + startup lifespan
├── app/
│   ├── routers/
│   │   ├── chat.py             ← POST /chat/completions
│   │   ├── embeddings.py       ← POST /embeddings/embed
│   │   └── health.py           ← GET /-/health, /-/metrics
│   └── services/
│       └── rag.py              ← LangChain + MongoDB Atlas logic
├── configuration.json          ← LLM/embeddings/vector store config
├── default.env                 ← Environment variable template
├── Dockerfile                  ← Multi-stage, Python 3.12
└── requirements.txt
```
