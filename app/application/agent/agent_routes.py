from fastapi import APIRouter
from pydantic import BaseModel
from uuid import uuid4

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

@router.post("/", response_model=AgentResponse)
async def chat(request: AgentRequest):
    session_id = request.session_id or str(uuid4())
    reply, rag_results = await _chat_usecase.chat(request.message, session_id=session_id)
    return AgentResponse(message=reply, session_id=session_id, rag_results=rag_results)