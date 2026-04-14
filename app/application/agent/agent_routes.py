from fastapi import APIRouter
from pydantic import BaseModel

from app.application.agent.usecases.chat import roulette_agent

router = APIRouter(prefix="/agents", tags=["agents"])


class AgentRequest(BaseModel):
    message: str

class AgentResponse(BaseModel):
    message: str

@router.post("/", response_model=AgentResponse)
async def chat(request: AgentRequest):
    result = await roulette_agent.run(request.message, deps=10)
    return AgentResponse(message=str(result.output))