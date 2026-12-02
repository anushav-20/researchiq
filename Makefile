.PHONY: install install-models test lint format check eval eval-bge papers serve ui docker

install:          ## core + dev dependencies
	pip install -e ".[dev,ui,tracking]"

install-models:   ## BGE embeddings + BGE cross-encoder (needs access to huggingface.co)
	pip install -e ".[models]"

test:
	pytest --cov=researchiq --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

check: lint test  ## everything CI runs

papers:           ## regenerate the fictional sample papers and the evaluation set
	python scripts/build_sample_papers.py && python scripts/build_eval_set.py

eval:             ## run all experiments with the configured backends
	researchiq eval --mlflow

eval-bge:         ## the same experiments with BGE embeddings and the BGE cross-encoder
	researchiq eval --embedding bge --reranker bge --out docs/results/bge --mlflow

serve:
	researchiq serve --reload

ui:
	streamlit run src/researchiq/ui/streamlit_app.py

docker:
	docker compose up --build
