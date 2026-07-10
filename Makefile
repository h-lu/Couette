.PHONY: install test lint reproduce clean-results

install:
	python -m pip install -e '.[dev]'

test:
	python -m pytest -q

lint:
	python -m ruff check .

reproduce:
	PYTHONPATH=src python -m couette.cli reproduce --all

clean-results:
	rm -rf results/lift_up results/enhanced_dissipation
