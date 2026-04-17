local:
	docker compose up -d
	$(MAKE) rag-migrate
	uv run main.py

qdrant-clean:
	docker compose stop qdrant
	docker compose rm -f -v qdrant
	docker compose up -d qdrant
	$(MAKE) rag-migrate

rag-migrate:
	uv run python -m app.infra.repositories.rag.qdrant_migration
