COMPOSE_FILE := 1_agent_api/docker-compose.yml
DOCKER_COMPOSE := docker compose -f $(COMPOSE_FILE)
# Must match container_name in docker-compose.yml; fixed names collide across compose projects.
QDRANT_CONTAINER := mkt-be-qdrant

local:
	-docker rm -f $(QDRANT_CONTAINER) 2>/dev/null
	$(DOCKER_COMPOSE) up -d
	$(MAKE) rag-migrate
	cd 1_agent_api && uv run main.py

qdrant-clean:
	$(DOCKER_COMPOSE) stop qdrant
	$(DOCKER_COMPOSE) rm -f -v qdrant
	-docker rm -f $(QDRANT_CONTAINER) 2>/dev/null
	$(DOCKER_COMPOSE) up -d qdrant
	cd 1_agent_api && $(MAKE) rag-migrate

rag-migrate:
	cd 1_agent_api && uv run python -m app.infra.repositories.rag.qdrant_migration
