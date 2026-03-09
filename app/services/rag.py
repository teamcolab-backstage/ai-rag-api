"""
RAG Service — LangChain + MongoDB Atlas Vector Search
LLM: openai / gpt-3.5-turbo
Embeddings: openai / text-embedding-3-small
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from langchain.chains import ConversationalRetrievalChain
from langchain.schema import BaseMessage
from langchain_community.vectorstores import MongoDBAtlasVectorSearch
from pymongo import MongoClient

logger = logging.getLogger(__name__)


# ── Config dataclass ──────────────────────────────────────────────────────────
@dataclass
class VectorStoreConfig:
    dbName: str = "rag-db"
    collectionName: str = "rag-documents"
    indexName: str = "vector_index"
    relevanceScoreFn: str = "euclidean"
    embeddingKey: str = "embedding"
    textKey: str = "text"
    maxDocumentsToRetrieve: int = 4
    minScoreDistance: float = 0.5


@dataclass
class LLMConfig:
    type: str = "openai"
    name: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    deploymentName: str = ""
    url: str = ""
    apiVersion: str = "2024-02-01"


@dataclass
class EmbeddingsConfig:
    type: str = "openai"
    name: str = "text-embedding-3-small"
    deploymentName: str = ""
    url: str = ""
    apiVersion: str = ""


@dataclass
class RAGConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    vectorStore: VectorStoreConfig = field(default_factory=VectorStoreConfig)


def load_config(path: str) -> RAGConfig:
    with open(path, "r") as f:
        data = json.load(f)
    cfg = RAGConfig()
    if "llm" in data:
        cfg.llm = LLMConfig(**data["llm"])
    if "embeddings" in data:
        cfg.embeddings = EmbeddingsConfig(**data["embeddings"])
    if "vectorStore" in data:
        cfg.vectorStore = VectorStoreConfig(**data["vectorStore"])
    return cfg


def _build_llm(cfg: LLMConfig):
    if cfg.type == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=cfg.name, temperature=cfg.temperature,
                          api_key=os.environ["LLM_API_KEY"])
    elif cfg.type == "azure":
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(
            azure_deployment=cfg.deploymentName,
            azure_endpoint=cfg.url,
            openai_api_version=cfg.apiVersion,
            temperature=cfg.temperature,
            api_key=os.environ["LLM_API_KEY"],
        )
    raise ValueError(f"Unsupported LLM provider: {cfg.type}")


def _build_embeddings(cfg: EmbeddingsConfig):
    if cfg.type == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=cfg.name, api_key=os.environ["EMBEDDINGS_API_KEY"])
    elif cfg.type == "azure":
        from langchain_openai import AzureOpenAIEmbeddings
        return AzureOpenAIEmbeddings(
            azure_deployment=cfg.deploymentName,
            azure_endpoint=cfg.url,
            openai_api_version=cfg.apiVersion,
            api_key=os.environ["EMBEDDINGS_API_KEY"],
        )
    raise ValueError(f"Unsupported embeddings provider: {cfg.type}")


class RAGService:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.embeddings = _build_embeddings(config.embeddings)
        self.llm = _build_llm(config.llm)
        self.mongo_client = MongoClient(os.environ["MONGODB_CLUSTER_URI"])
        self.collection = (
            self.mongo_client[config.vectorStore.dbName][config.vectorStore.collectionName]
        )
        self.vector_store = MongoDBAtlasVectorSearch(
            collection=self.collection,
            embedding=self.embeddings,
            index_name=config.vectorStore.indexName,
            embedding_key=config.vectorStore.embeddingKey,
            text_key=config.vectorStore.textKey,
            relevance_score_fn=config.vectorStore.relevanceScoreFn,
        )

    def ensure_vector_index(self) -> None:
        """Create or update the Atlas Vector Search index at startup."""
        try:
            self.vector_store.create_vector_search_index(
                dimensions=1536 if "small" in self.config.embeddings.name else 3072
            )
            logger.info("Vector index '%s' ensured", self.config.vectorStore.indexName)
        except Exception as exc:
            logger.warning("Vector index setup warning (service will still start): %s", exc)

    def chat(self, query: str, history: list[dict[str, str]]) -> dict[str, Any]:
        """Run RAG chain: retrieve similar docs → prompt LLM → return answer + refs."""
        retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.config.vectorStore.maxDocumentsToRetrieve,
                           "score_threshold": self.config.vectorStore.minScoreDistance}
        )
        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
        )
        chat_h: list[BaseMessage] = []  # convert dict history to LangChain messages if needed
        result = chain.invoke({"question": query, "chat_history": chat_h})
        refs = [
            {"content": doc.page_content, "url": doc.metadata.get("url", "")}
            for doc in result.get("source_documents", [])
        ]
        return {"message": result["answer"], "references": refs}

    def embed_document(self, text: str, metadata: dict | None = None) -> str:
        """Embed a text chunk and store in MongoDB Atlas."""
        ids = self.vector_store.add_texts(texts=[text], metadatas=[metadata or {}])
        return ids[0]
