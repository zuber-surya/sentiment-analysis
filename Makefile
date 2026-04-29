# ─────────────────────────────────────────────────────────────────────────────
# Risk Analysis System — Project Commands
# Usage: make <target>
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: help install setup run test lint clean

# Default target
help:
	@echo ""
	@echo "  Risk Analysis System — Available Commands"
	@echo "  ─────────────────────────────────────────"
	@echo "  make install   Install all dependencies"
	@echo "  make setup     Copy .env.example → .env (first-time setup)"
	@echo "  make run       Start the FastAPI server (http://localhost:8000)"
	@echo "  make test      Run all 4 CLI test cases (no server needed)"
	@echo "  make lint      Run ruff linter across the project"
	@echo "  make clean     Remove __pycache__ and .pyc files"
	@echo ""

# Install dependencies
install:
	pip install -r requirements.txt

# First-time setup: create .env from example
setup:
	@if [ -f .env ]; then \
		echo ".env already exists — skipping. Edit it manually if needed."; \
	else \
		cp .env.example .env; \
		echo ".env created from .env.example — fill in your AWS credentials."; \
	fi

# Start the FastAPI + Uvicorn server
run:
	python app.py

# Run CLI test cases (no server, no AWS needed for fallback mode)
test:
	python app.py --test

# Lint with ruff (install separately if needed: pip install ruff)
lint:
	ruff check .

# Remove Python cache files
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	@echo "Cache files removed."
