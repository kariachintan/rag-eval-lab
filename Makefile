.PHONY: install test run
install:
	pip install -e ".[dev]"
test:
	python -m pytest --cov=rag_eval --cov-report=term-missing
run:
	rag-eval run --report reports/latest.md
