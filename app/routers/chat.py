"""Chat completions router — POST /chat/completions"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()

MAX_QUERY_LENGTH = 10_000   # characters
MAX_HISTORY_TURNS = 50      # conversation turns


class ChatRequest(BaseModel):
    chat_query: str = Field(..., max_length=MAX_QUERY_LENGTH,
                            description="User question (max 10,000 characters)")
    chat_history: list[dict] = Field(default=[], max_length=MAX_HISTORY_TURNS,
                                     description="Prior turns (max 50)")


@router.post("/chat/completions")
async def chat_completions(body: ChatRequest, request: Request):
    """
    RAG chat endpoint.
    Takes a user question + chat history, retrieves relevant docs from MongoDB
    Atlas Vector Search, and returns an LLM-generated answer with source references.
    """
    rag = request.app.state.rag
    return rag.chat(body.chat_query, body.chat_history)
