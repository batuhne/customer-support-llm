"""Central configuration loaded from env vars / .env file."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    # HuggingFace
    hf_dataset_id: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    model_id: str = "meta-llama/Llama-3.2-3B-Instruct"

    # Paths (relative to project root)
    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    data_processed_mlx_dir: Path = PROJECT_ROOT / "data" / "processed_mlx"
    adapter_dir: Path = PROJECT_ROOT / "models" / "adapters" / "bitext-lora"
    reports_dir: Path = PROJECT_ROOT / "reports"
    reports_json_dir: Path = PROJECT_ROOT / "reports" / "json"

    # Training (tuned for better performance vs. original rank=8 run)
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    train_iters: int = 1500
    batch_size: int = 1
    learning_rate: float = 1e-5
    max_seq_len: int = 1024
    grad_accum_steps: int = 4

    # Inference
    max_tokens: int = 256
    temperature: float = 0.0

    # System prompt
    system_prompt: str = Field(default="")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.system_prompt:
            self.system_prompt = (
                "Cutting Knowledge Date: December 2023\n"
                f"Today Date: {date.today().strftime('%d %b %Y')}\n\n"
                "You are a customer support agent. Follow these rules:\n"
                "1. Be concise - respond in 2-4 sentences.\n"
                "2. Preserve all {{placeholder}} tokens exactly as given.\n"
                "3. If the customer's request is unclear, ask ONE follow-up question.\n"
                "4. Match the expected placeholders for the customer's intent.\n"
                "5. Be polite and professional."
            )


settings = Settings()
