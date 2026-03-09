"""
ai-rag-api — RAG API Service
Stack: Python 3.12 · FastAPI · LangChain · MongoDB Atlas Vector Search
LLM:  openai / gpt-3.5-turbo
Embed: openai / text-embedding-3-small
"""

from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import chat, embeddings, health
from app.services.rag import RAGService, load_config

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise RAG service and vector index on startup."""
    config = load_config(os.environ["CONFIGURATION_PATH"])
    rag = RAGService(config)
    rag.ensure_vector_index()
    app.state.rag = rag
    logger.info("RAG service initialised — %s / %s", "openai", "gpt-3.5-turbo")
    yield
    logger.info("RAG service shutting down")


app = FastAPI(
    title="ai-rag-api",
    description="A RAG API backend service powered by LangChain and MongoDB Atlas",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(embeddings.router)
app.include_router(health.router)
