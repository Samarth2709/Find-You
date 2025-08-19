# Face Recognition System Makefile

.PHONY: help install install-dev test test-all clean lint format run demo config docs

# Default target
help:
	@echo "Face Recognition System - Available Commands:"
	@echo ""
	@echo "Installation:"
	@echo "  install      Install package in production mode"
	@echo "  install-dev  Install package in development mode"
	@echo ""
	@echo "Development:"
	@echo "  test         Run basic tests"
	@echo "  test-all     Run comprehensive test suite"
	@echo "  lint         Run code linting"
	@echo "  format       Format code with black"
	@echo "  clean        Clean temporary files"
	@echo ""
	@echo "Usage:"
	@echo "  run          Run main application"
	@echo "  demo         Run interactive demo"
	@echo "  config       Open configuration interface"
	@echo ""
	@echo "Documentation:"
	@echo "  docs         View project structure"

# Installation
install:
	pip install -r config/requirements.txt
	pip install .

install-dev:
	pip install -r config/requirements.txt
	pip install -e .
	pip install pytest black flake8 mypy

# Testing
test:
	python tests/test_system.py

test-all:
	python tests/test_complete_system.py
	python tests/test_system.py

# Code quality
lint:
	flake8 src/face_recognition/ --max-line-length=100 --ignore=E203,W503
	mypy src/face_recognition/ --ignore-missing-imports

format:
	black src/face_recognition/ tests/ *.py --line-length=100

# Cleanup
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.log" -delete
	rm -f data/*.db config/config.json .env

# Usage
run:
	python app.py

demo:
	python demo.py

config:
	python configure.py

# Documentation
docs:
	@echo "Project Structure:"
	@echo "=================="
	@cat docs/STRUCTURE.md | head -50

# Development setup
setup-dev: install-dev
	@echo "Setting up development environment..."
	@echo "Creating example configuration..."
	@cp config/env_example.txt .env.example
	@echo ""
	@echo "Development setup complete!"
	@echo "Next steps:"
	@echo "1. Copy .env.example to .env and add your API keys"
	@echo "2. Run 'make config' to configure camera settings"
	@echo "3. Run 'make demo' to test the system"

# Package build
build:
	python setup.py sdist bdist_wheel

# Package check
check:
	python setup.py check
	twine check dist/*
