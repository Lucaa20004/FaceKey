# FaceKey developer commands. Requires: uv, Node.js 20+, GNU make (POSIX shell, e.g. Git Bash).
# Run `make backend` and `make frontend` in two terminals for development.

.PHONY: help install models backend frontend debug test lint check format

help:
	@echo "make install   - install backend (uv sync) and frontend (npm install) deps"
	@echo "make models    - download model files into backend/models/"
	@echo "make backend   - run FastAPI on http://127.0.0.1:8000 (auto-reload)"
	@echo "make frontend  - run Vite dev server on http://localhost:5173"
	@echo "make debug     - webcam window with live facial-action scores"
	@echo "make test      - run backend tests"
	@echo "make lint      - ruff check + format check, frontend lint + type-check/build"
	@echo "make check     - everything CI runs (lint + test); must pass before merging"
	@echo "make format    - auto-format backend code"

install:
	cd backend && uv sync
	cd frontend && npm install

models:
	cd backend && uv run python scripts/download_models.py --insightface

backend:
	cd backend && uv run uvicorn facekey.api.main:app --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && npm run dev

debug:
	cd backend && uv run python scripts/live_debug.py

test:
	cd backend && uv run pytest

lint:
	cd backend && uv run ruff check . && uv run ruff format --check .
	cd frontend && npm run lint && npm run build

check: lint test

format:
	cd backend && uv run ruff format . && uv run ruff check --fix .
