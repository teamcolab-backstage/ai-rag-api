# ai-rag-api

A RAG API backend service powered by LangChain and MongoDB Atlas

**Stack:** Python 3.12 · FastAPI · LangChain · MongoDB Atlas Vector Search · openai (`gpt-3.5-turbo`)

## Quick Start

```bash
pip install -r requirements.txt
cp default.env .env   # fill in secrets
uvicorn main:app --port 3000 --reload
# Docs: http://localhost:3000/docs
```

## Key APIs

| Endpoint | Action |
|---|---|
| `POST /chat/completions` | Ask a question → RAG answer with source refs |
| `POST /embeddings/embed` | Ingest a document chunk |
| `GET /-/health` | Liveness probe |
