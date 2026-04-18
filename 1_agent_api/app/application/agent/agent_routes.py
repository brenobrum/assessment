from fastapi import APIRouter
from pydantic import BaseModel
from uuid import uuid4
from typing import Literal

from app.application.agent.usecases.chat_usecase import ChatUsecase

router = APIRouter(prefix="/agents", tags=["agents"])

_chat_usecase = ChatUsecase()


class AgentRequest(BaseModel):
    message: str
    session_id: str | None = None

class AgentResponse(BaseModel):
    message: str
    session_id: str
    rag_results: list[str]


class RagIngestRequest(BaseModel):
    content: str
    content_type: Literal["text", "pdf_base64"] = "text"


class RagIngestResponse(BaseModel):
    chunks_added: int

@router.post("/", response_model=AgentResponse)
@router.post("/query", response_model=AgentResponse)
async def chat(request: AgentRequest):
    session_id = request.session_id or str(uuid4())
    reply, rag_results = await _chat_usecase.chat(request.message, session_id=session_id)
    return AgentResponse(message=reply, session_id=session_id, rag_results=rag_results)


@router.post("/rag", response_model=RagIngestResponse)
async def ingest_rag(request: RagIngestRequest):
    chunks_added = await _chat_usecase.add_to_rag(
        content=request.content,
        content_type=request.content_type,
    )
    return RagIngestResponse(chunks_added=chunks_added)