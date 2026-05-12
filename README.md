# Customer Support LLM - LoRA Fine-Tuning on MLX

Fine-tune [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
for customer support using LoRA adapters on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).
Includes data pipeline, training, inference, evaluation (ROUGE-L, BERTScore, placeholder integrity),
a FastAPI server, and a published adapter on HuggingFace.

## Directory Structure

```
├── configs/
│   └── lora.yaml                # LoRA hyperparameters (consumed by mlx_lm)
├── data/
│   ├── raw/                     # Downloaded dataset (gitignored)
│   ├── processed/               # Train/valid/test JSONL splits
│   └── processed_mlx/           # MLX-format splits
├── models/
│   └── adapters/                # LoRA adapter outputs (gitignored except config)
├── reports/
│   ├── json/                    # Metrics JSON + predictions (gitignored)
│   └── eval_*.md                # Evaluation reports
├── src/
│   └── customer_support_llm/
│       ├── api/                 # FastAPI server (OpenAI-compatible)
│       ├── data/                # Download + preprocessing
│       ├── evaluation/          # Metrics, breakdown, error analysis
│       ├── inference/           # Batch inference + postprocessing
│       ├── training/            # LoRA training launcher
│       └── config.py            # Pydantic settings
├── tests/                       # Pytest test suite
├── pyproject.toml               # Dependencies + tool config
├── Makefile                     # Common commands
└── .pre-commit-config.yaml      # Linting hooks
```

## Setup

```bash
git clone https://github.com/batuhne/customer-support-llm.git
cd customer-support-llm
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.10+ and Apple Silicon for MLX GPU acceleration.

## Quick Start

```bash
# 1. Download full dataset (26k rows, 27 intents)
make download

# 2. Preprocess into train/valid/test splits
make preprocess

# 3. Train LoRA adapter
make train

# 4. Run inference on test set
make infer

# 5. Evaluate (ROUGE-L, BERTScore, placeholder score)
make eval

# 6. Generate markdown report
make report

# 7. Error analysis
make errors
```

## API Server

```bash
make serve
# or: uvicorn customer_support_llm.api.app:app --reload
```

OpenAI Chat Completions-compatible endpoint:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Cancel order {{Order Number}}"}],
    "intent": "cancel_order",
    "max_tokens": 256,
    "temperature": 0.0
  }'
```

Pass `intent` to enable per-intent postprocessing (placeholder stripping and
footer injection). Supports `"stream": true` for SSE streaming.

## Dataset

[Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
-- 26,872 rows across 27 intents (cancel_order, track_refund, reset_password, etc.)

## Published Adapter

[batuhne/customer-support-llm](https://huggingface.co/batuhne/customer-support-llm)

```bash
python -m mlx_lm.generate \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --adapter-path batuhne/customer-support-llm \
  --prompt "Cancel order {{Order Number}}" \
  --max-tokens 128 --temp 0.0
```

## Evaluation Metrics

Latest run (2026-05-12, stratified 297-sample test set across all 27 intents):

| Metric | Value |
|---|---|
| ROUGE-L | 0.410 |
| SacreBLEU | 28.67 |
| BERTScore F1 | 0.915 |
| Placeholder Score | 0.643 |
| Placeholder F1 (overall) | 0.681 |

See `reports/eval_2026-05-12.md` for the full breakdown (per-intent P/R/F1,
comparison to prior runs, training config).

## Development

```bash
make lint      # ruff check
make format    # ruff format
make test      # pytest
make cov       # pytest with coverage
```

## Configuration

Copy `.env.example` to `.env` and adjust as needed. All settings can be overridden
via environment variables (see `src/customer_support_llm/config.py`).

## License

MIT
