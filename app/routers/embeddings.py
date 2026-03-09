"""Embeddings router — POST /embeddings/embed"""

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter()

MAX_TEXT_LENGTH = 50_000    # characters per chunk
MAX_METADATA_KEYS = 20


class EmbedRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH,
                      description="Text chunk to embed (max 50,000 characters)")
    metadata: dict = Field(default={}, description="Optional metadata (max 20 keys)")


@router.post("/embeddings/embed")
async def embed_document(body: EmbedRequest, request: Request):
    """
    Embed a text chunk and store it in MongoDB Atlas Vector Search.
    Use this endpoint to ingest documents before querying /chat/completions.
    """
    rag = request.app.state.rag
    doc_id = rag.embed_document(body.text, body.metadata)
    return {"id": doc_id, "status": "embedded"}
