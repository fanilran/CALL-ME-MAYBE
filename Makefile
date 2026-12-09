
export UV_CACHE_DIR := $(HOME)/goinfre/uv_cache
export UV_PROJECT_ENVIRONMENT := $(HOME)/goinfre/call-me-maybe-venv
export HF_HOME := $(HOME)/goinfre/huggingface
export UV_LINK_MODE := copy

install:
	@uv sync

run:
	@PYTHONDONTWRITEBYTECODE=1 uv run python -m src

debug:
	@PYTHONDONTWRITEBYTECODE=1 uv run python -m pdb -m src

clean:
	find . -type d \( -name "__pycache__" -o -name ".mypy_cache" \) -prune -exec rm -rf {} +

lint:
	@uv run flake8 . --exclude=.venv,llm_sdk,__pycache__
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	@uv run flake8 . --exclude=.venv,llm_sdk,__pycache__
	@uv run mypy src --strict

.PHONY: install add-sdk run debug clean lint lint-strict
