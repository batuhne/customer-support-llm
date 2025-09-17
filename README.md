
# Fine-Tuning a Customer Support LLM using LoRA on MLX

This repository demonstrates fine-tuning a small instruction-tuned language model on a customer support dataset using LoRA adapters and Apple’s MLX framework.  
The project includes data preprocessing, training, inference, evaluation, and reporting - all tailored for modular extensibility.

---

## Directory Structure

```

├── .venv/                    # Virtual environment
│
├── configs/
│   └── lora.json             # Training configuration for LoRA fine-tuning
│
├── data/
│   ├── raw/                  # Original dataset (unprocessed)
│   ├── processed/            # Processed data for inference & evaluation
│   └── processed\_mlx/       # MLX-compatible train/val split files
│
├── models/
│   └── adapters/             # LoRA adapter weight outputs (generated after training)
│   
│
├── reports/
│   ├── json/                 # Inference outputs & metric dumps (JSONL)
│   └── eval\_2025-09-16.md   # Evaluation summary 
│
├── scripts/
│   ├── download\_data.py     # Downloads dataset and saves as JSONL
│   ├── preprocess.py         # Converts dataset into placeholder-based prompts
│   ├── postprocess.py        # Used in infer.py for output cleanup & constraints
│   ├── placeholders.py       # Placeholder schema + intent-category mapping logic
│   ├── train\_lora.py        # Trains adapter using MLX + LoRA setup
│   ├── infer.py              # Inference script (includes postprocessing logic)
│   ├── evaluate.py           # Evaluates predictions with multiple metrics
│   ├── eval\_ph\_breakdown.py  # Placeholder precision/recall analysis per intent
│   ├── eval\_qual.py          # Qualitative inspection of predictions
│   └── eval\_report.py        # Generates Markdown report from metrics & breakdowns
│
├── .gitignore                # Git ignore rules
├── README.md                 # Project documentation and usage guide
└── requirements.txt          # Project dependencies

```

---

## 1. Environment Setup

```bash
# Clone repository
git clone https://github.com/batuhne/customer-support-llm.git
cd customer-support-llm

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
````

---

## 2. Dataset

We use the open dataset:
[`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

Download & prepare:

```bash
python -m scripts.download_data
python -m scripts.preprocess
```

* Output:

  * `data/processed/train.jsonl`
  * `data/processed/val.jsonl`
  * `data/processed/test.jsonl`

---

## 3. Base Model

This project uses Hugging Face’s **`meta-llama/Llama-3.2-3B-Instruct`** for tokenizer and chat template.
MLX-compatible weights manually from Hugging Face:
[mlx-community/Meta-Llama-3-8B-Instruct-4bit](https://huggingface.co/mlx-community/Meta-Llama-3-8B-Instruct-4bit)

Place them in the appropriate cache directory.

---

## 4. Training (LoRA + MLX)

Dry run (debug only):

```bash
python -m scripts.train_lora --config configs/lora.json --dry-run
```

Full training:

```bash
python -m scripts.train_lora --config configs/lora.json
```

* Output adapter: `models/adapters/bitext-lora/`

---

## 5. Inference

Run inference on the test set:

```bash
python scripts/infer.py \
  --adapter models/adapters/bitext-lora \
  --test data/processed/test.jsonl \
  --out reports/json/predictions.jsonl \
  --max-tokens 256 --temp 0.2 --every 5 --timeout 300 --quiet
```

---

## 6. Evaluation

### (a) Standard Metrics

```bash
python -m scripts.evaluate \
  --pred reports/json/predictions.jsonl
```

* Output: `reports/json/metrics_preds_<date>.json`

### (b) Placeholder Breakdown (Intent-Level)

```bash
python -m scripts.eval_ph_breakdown \
  --pred reports/json/predictions.jsonl
```

Shows per-intent precision/recall and most frequent missing/extra placeholders.

---

## 7. Evaluation Report

Generate Markdown summary:

```bash
python -m scripts.eval_report \
  --pred reports/json/predictions.jsonl \
  --metrics reports/json/metrics_preds_<date>.json \
  --out reports/eval_<date>.md
```

---

## 8. Example Results

| Metric            | Value  |
| ----------------- | ------ |
| ROUGE-L           | 0.4499 |
| SacreBLEU         | 38.77  |
| Placeholder Score | 0.8700 |
| Placeholder F1    | 0.956  |

---

## 9. Pretrained LoRA Adapter on Hugging Face

The final trained adapter (step-800) is published on Hugging Face:
[batuhne/customer-support-llm](https://huggingface.co/batuhne/customer-support-llm)

---

## Notes

* The `scripts/` folder is **not a Python package** (no `__init__.py` inside).
  Each script is designed to be executed as a standalone module using `python -m scripts.xxx`.

* `postprocess.py` is imported inside `infer.py` to apply simple output normalization.

* `train_lora.py` is tailored for **Apple Silicon (MLX)**, optimized for efficient adapter training.

* Adapter-based inference ensures faster iteration for intent-specific formatting.

---

## License

MIT License — 2025


