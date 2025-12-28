.PHONY: dev lint test

dev:
	uvicorn backend.api.app.main:app --reload

lint:
	ruff check backend ml

test:
	pytest -q
