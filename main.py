from fastapi import FastAPI
import uvicorn
from app.application.agent.agent_routes import router as agent_router
from app.infra.config.env import settings

app = FastAPI()

@app.get("/")
def read_root():
    print(settings.model_dump_json())
    return {"message": "Hello from mkt-be!"}

app.include_router(agent_router)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
