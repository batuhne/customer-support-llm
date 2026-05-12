from customer_support_llm.config import Settings, settings


class TestSettings:
    def test_defaults(self):
        assert settings.model_id == "meta-llama/Llama-3.2-3B-Instruct"
        assert settings.lora_rank == 16
        assert settings.lora_alpha == 32
        assert settings.temperature == 0.0

    def test_system_prompt_lists_placeholder_groups(self):
        prompt = settings.system_prompt
        assert "customer support" in prompt
        assert "{{Account Type}}" in prompt
        assert "{{Order Number}}" in prompt
        assert "{{Invoice Number}}" in prompt
        assert "{{Login Page URL}}" in prompt
        assert "{{Customer Support Phone Number}}" in prompt

    def test_paths_exist_as_path_objects(self):
        assert hasattr(settings.data_raw_dir, "exists")
        assert hasattr(settings.adapter_dir, "exists")

    def test_override_via_init(self):
        s = Settings(model_id="test-model/foo", lora_rank=32)
        assert s.model_id == "test-model/foo"
        assert s.lora_rank == 32
