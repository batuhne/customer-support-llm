"""Tests for the LoRA training launcher (resume logic, command building)."""

from __future__ import annotations

import argparse

from customer_support_llm.training.train_lora import build_command, find_latest_checkpoint


def _ns(adapter_path: str, no_resume: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        model="meta-llama/Llama-3.2-3B-Instruct",
        data="/tmp/data",
        config="configs/lora.yaml",
        iters=5000,
        batch_size=1,
        learning_rate=2e-4,
        max_seq_length=1024,
        adapter_path=adapter_path,
        grad_accumulation_steps=8,
        save_every=500,
        steps_per_eval=100,
        steps_per_report=20,
        mask_prompt=True,
        grad_checkpoint=True,
        no_resume=no_resume,
    )


class TestFindLatestCheckpoint:
    def test_returns_none_for_missing_dir(self, tmp_path):
        assert find_latest_checkpoint(str(tmp_path / "nope")) is None

    def test_returns_none_when_empty(self, tmp_path):
        assert find_latest_checkpoint(str(tmp_path)) is None

    def test_returns_highest_numbered(self, tmp_path):
        (tmp_path / "0000200_adapters.safetensors").write_bytes(b"")
        (tmp_path / "0001000_adapters.safetensors").write_bytes(b"")
        (tmp_path / "0000500_adapters.safetensors").write_bytes(b"")
        result = find_latest_checkpoint(str(tmp_path))
        assert result is not None
        assert result.endswith("0001000_adapters.safetensors")

    def test_ignores_non_checkpoint_files(self, tmp_path):
        (tmp_path / "adapter_config.json").write_text("{}")
        (tmp_path / "adapters.safetensors").write_bytes(b"")
        (tmp_path / "0000300_adapters.safetensors").write_bytes(b"")
        result = find_latest_checkpoint(str(tmp_path))
        assert result is not None
        assert result.endswith("0000300_adapters.safetensors")


class TestBuildCommandResume:
    def test_resume_appended_when_checkpoint_exists(self, tmp_path):
        (tmp_path / "0000400_adapters.safetensors").write_bytes(b"")
        cmd = build_command(_ns(str(tmp_path)))
        assert "--resume-adapter-file" in cmd
        idx = cmd.index("--resume-adapter-file")
        assert cmd[idx + 1].endswith("0000400_adapters.safetensors")

    def test_no_resume_skips_when_flag_set(self, tmp_path):
        (tmp_path / "0000400_adapters.safetensors").write_bytes(b"")
        cmd = build_command(_ns(str(tmp_path), no_resume=True))
        assert "--resume-adapter-file" not in cmd

    def test_no_resume_when_no_checkpoint(self, tmp_path):
        cmd = build_command(_ns(str(tmp_path)))
        assert "--resume-adapter-file" not in cmd
