COMPOSE_FILE := 1_agent_api/docker-compose.yml
DOCKER_COMPOSE := docker compose -f $(COMPOSE_FILE)
# Must match container_name in docker-compose.yml; fixed names collide across compose projects.
QDRANT_CONTAINER := assessment-qdrant

ensure-env:
	@if [ ! -f 1_agent_api/.env ]; then cp 1_agent_api/env.tmpl 1_agent_api/.env; echo "Created 1_agent_api/.env from 1_agent_api/env.tmpl"; fi
	@if ! /usr/bin/python3 -c 'from pathlib import Path; import sys; values = dict(line.split("=", 1) for raw in Path("1_agent_api/.env").read_text().splitlines() for line in [raw.strip()] if line and not line.startswith("#") and "=" in line); sys.exit(0 if values.get("OPENAI_API_KEY", "").strip() else 1)'; then echo "Set OPENAI_API_KEY in 1_agent_api/.env before running make local."; exit 1; fi

eval:
	cd 1_agent_api && uv run python -m app.application.agent.evals.run_rag_eval

local: ensure-env
	-docker rm -f $(QDRANT_CONTAINER) 2>/dev/null
	$(DOCKER_COMPOSE) up -d
	$(MAKE) rag-migrate
	cd 1_agent_api && uv run main.py

test:
	cd 1_agent_api && PYTHONPATH=. uv run pytest

qdrant-clean:
	$(DOCKER_COMPOSE) stop qdrant
	$(DOCKER_COMPOSE) rm -f -v qdrant
	-docker rm -f $(QDRANT_CONTAINER) 2>/dev/null
	$(DOCKER_COMPOSE) up -d qdrant
	cd 1_agent_api && $(MAKE) rag-migrate

rag-migrate:
	cd 1_agent_api && uv run python -m app.infra.repositories.rag.qdrant_migration
