.PHONY: build build-gpu run run-gpu shell lint format test check smoke clean

COMPOSE := docker compose
RUN := $(COMPOSE) run --rm video-player

build:
	$(COMPOSE) build

build-gpu:
	$(COMPOSE) -f docker-compose.yml -f docker-compose.gpu.yml build

run:
	$(RUN) video-player

run-gpu:
	$(COMPOSE) -f docker-compose.yml -f docker-compose.gpu.yml run --rm video-player video-player

shell:
	$(RUN) bash

lint:
	$(RUN) ruff check src tests

format:
	$(RUN) ruff format src tests

test:
	$(RUN) bash -lc "QT_QPA_PLATFORM=offscreen pytest -v"

check:
	$(RUN) bash -lc "ruff check src tests && ruff format --check src tests && QT_QPA_PLATFORM=offscreen pytest -v"

smoke:
	$(RUN) bash -lc "QT_QPA_PLATFORM=offscreen video-player --smoke-test"

clean:
	rm -rf .pytest_cache .ruff_cache
