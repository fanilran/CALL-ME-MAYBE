export MYPYPATH := llm_sdk

install:
	@printf "Install all dependencies\n"
	@uv sync

run: install
	@PYTHONDONTWRITEBYTECODE=1 uv run python -m src

debug:
	@PYTHONDONTWRITEBYTECODE=1 uv run python -m pdb -m src

add-llm_sdk:
	uv add ./llm_sdk

clean:
	@printf "Remove: __pycache__, .mypy_cache ...\n"
	@find . -type d \( -name "__pycache__" -o -name ".mypy_cache" \) -prune -exec rm -rf {} +

lint:
	@uv run flake8 . --exclude=.venv,llm_sdk,__pycache__
	@uv run mypy src --follow-imports=silent --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	@uv run flake8 . --exclude=.venv,llm_sdk,__pycache__
	@uv run mypy src --strict --follow-imports=silent

.PHONY: install add-sdk run debug clean lint lint-strict
