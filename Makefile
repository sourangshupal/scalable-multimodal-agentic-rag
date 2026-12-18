UV ?= uv
COMPOSE ?= docker compose

# Host-side (outside compose) connections for tests and local scripts.
HOST_LOCAL_ENV = \
	DATABASE_URL=postgresql+psycopg://rag_app:rag_local_dev@localhost:5432/rag \
	MIGRATOR_DATABASE_URL=postgresql+psycopg://rag_migrator:rag_local_dev@localhost:5432/rag \
	REDIS_BROKER_URL=redis://localhost:6379/0 \
	REDIS_CACHE_URL=redis://localhost:6380/0 \
	REDIS_LSH_URL=redis://localhost:6380/1 \
	QDRANT_URL=http://localhost:6333 \
	MINIO_ENDPOINT=http://localhost:9000 \
	MINIO_ACCESS_KEY=rag_minio_dev \
	MINIO_SECRET_KEY=rag_minio_dev_secret \
	MINIO_BUCKET=rag-private \
	DEMO_TOKEN=demo-token-local-dev

.PHONY: bootstrap up infra migrate migrate-local models seed reset-dev test integration unit lint typecheck eval demo reconcile down wait-infra api worker dispatcher ui

bootstrap:
	@command -v $(UV) >/dev/null || (echo "uv is required: https://docs.astral.sh/uv/" && exit 1)
	$(UV) python pin 3.13
	$(UV) sync --locked
	@[ -f .env ] || (cp .env.example .env && echo "Created .env from .env.example (local development defaults)")

infra:
	$(COMPOSE) up -d --wait postgres qdrant minio redis-broker redis-cache

up:
	$(COMPOSE) up -d --build

migrate:
	$(COMPOSE) run --rm migrate

migrate-local:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.scripts.migrate

models:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.scripts.models_smoke --prewarm

seed:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.scripts.seed

reset-dev:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.scripts.reset_dev --yes

reconcile:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.scripts.reconcile

unit:
	$(UV) run pytest tests/unit -q

test: unit

integration:
	$(COMPOSE) up -d --wait postgres qdrant minio redis-broker redis-cache
	$(HOST_LOCAL_ENV) $(UV) run pytest tests/integration tests/security tests/e2e -q

lint:
	$(UV) run ruff check .
	$(UV) run mypy src

typecheck:
	$(UV) run mypy src

eval:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.eval.run --dataset evals/golden.jsonl --modes baseline,advanced,agentic --output artifacts/eval

demo:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.scripts.demo

down:
	$(COMPOSE) down

# Local development processes (run each in its own terminal; uses host localhost infra and .env model settings).
api:
	$(HOST_LOCAL_ENV) $(UV) run uvicorn rag.api.app:app --host 127.0.0.1 --port 8000

worker:
	$(HOST_LOCAL_ENV) $(UV) run celery -A rag.workers.celery_app.celery_app worker --loglevel=INFO --queues=ingestion_text,ingestion_visual --concurrency=2

dispatcher:
	$(HOST_LOCAL_ENV) $(UV) run python -m rag.workers.dispatcher

ui:
	API_BASE_URL=http://127.0.0.1:8000 $(UV) run streamlit run ui/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
