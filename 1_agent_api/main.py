from fastapi import FastAPI
import uvicorn
from app.application.agent.agent_routes import router as agent_router
from app.infra.config.env import settings

app = FastAPI()


def _configure_logfire() -> None:
    """Configure Logfire if the package is available."""
    try:
        import logfire
    except ImportError:
        return

    try:
        logfire.configure()
        logfire.instrument_fastapi(app)
    except Exception:
        # Never block API startup because of observability setup.
        return


_configure_logfire()

@app.get("/")
def read_root():
    print(settings.model_dump_json())
    return {"message": "Hello from assessment!"}

app.include_router(agent_router)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
