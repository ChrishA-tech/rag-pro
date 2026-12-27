.PHONY: install check test eval benchmark ingest serve
install:
	pip install -e ".[dev]"
check:
	ruff check . && ruff format --check . && mypy
test:
	pytest -q
eval:
	python -m evaluation.run_eval --out evaluation/results.md
benchmark:
	python -m evaluation.cranfield
ingest:
	rag-pro ingest data/sample_docs --index .index
serve:
	rag-pro serve --index .index
