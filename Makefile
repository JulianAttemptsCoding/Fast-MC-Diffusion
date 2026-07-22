.PHONY: install test lint typecheck validate smoke
install:
	python -m pip install -e ".[dev]"
test:
	pytest
lint:
	ruff check src tests scripts

typecheck:
	mypy src/zdc_fastmc --ignore-missing-imports
validate:
	python scripts/validate_repo.py
smoke:
	python scripts/smoke_train.py
