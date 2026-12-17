.PHONY: up down clean health seed test eval load chat switch-config

CONFIG ?= baseline
CONCURRENCY ?= 4
SPLIT ?= eval
ATTEMPTS ?= 1
REQUESTS ?= 10
WARMUP ?= 3

up:
	AGENT_CONFIG=$(CONFIG) docker compose up -d --build --wait

down:
	docker compose down

clean:
	docker compose down -v --remove-orphans

health:
	uv run python -m nimbus_agent.scripts.health_check

seed:
	uv run python -m nimbus_agent.scripts.seed

test:
	python3 tools/validate_data.py
	REQUIRE_INTEGRATION=1 uv run --frozen pytest -v

eval:
	AGENT_CONFIG=$(CONFIG) docker compose up -d --wait agent-app
	uv run python -m nimbus_agent.eval_harness.runner --config $(CONFIG) --split $(SPLIT) --attempts $(ATTEMPTS)

load:
	AGENT_CONFIG=$(CONFIG) docker compose up -d --wait agent-app
	uv run python -m nimbus_agent.eval_harness.load_test --config $(CONFIG) --concurrency $(CONCURRENCY) --requests $(REQUESTS) --warmup $(WARMUP)

switch-config:
	AGENT_CONFIG=$(CONFIG) docker compose up -d --wait agent-app
	@echo "Switched agent-app to CONFIG=$(CONFIG)"

chat:
	uv run python -m nimbus_agent.client_cli
