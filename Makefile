.PHONY: install lint format test cov download preprocess train infer eval report serve

install:
	pip install -e ".[dev]"

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

test:
	pytest tests/ -v

cov:
	pytest tests/ --cov=customer_support_llm --cov-report=term-missing

download:
	python -m customer_support_llm.data.download --limit 0

preprocess:
	python -m customer_support_llm.data.preprocess \
		--input data/raw/bitext.jsonl \
		--outdir data/processed \
		--schema chat

train:
	python -m customer_support_llm.training.train_lora \
		--model meta-llama/Llama-3.2-3B-Instruct \
		--train data/processed/train.jsonl \
		--val data/processed/valid.jsonl

infer:
	python -m customer_support_llm.inference.infer \
		--adapter models/adapters/bitext-lora \
		--test data/processed/test.jsonl

eval:
	python -m customer_support_llm.evaluation.evaluate

report:
	python -m customer_support_llm.evaluation.report \
		--metrics reports/json/metrics_preds_$$(date +%Y-%m-%d).json

errors:
	python -m customer_support_llm.evaluation.error_analysis

serve:
	uvicorn customer_support_llm.api.app:app --reload --host 0.0.0.0 --port 8000
