"""
Configuration loading and validation.

Reads YAML config files and merges them with CLI arguments to produce
a unified configuration dictionary for the inference pipeline.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model loading configuration."""

    model_name_or_path: str = "meta-llama/Llama-2-7b-chat-hf"
    adapter_name_or_path: Optional[str] = None
    infer_backend: str = "huggingface"
    infer_dtype: str = "auto"
    template: str = "llama2"
    trust_remote_code: bool = False
    quantization_bit: Optional[int] = None


@dataclass
class GenerationConfig:
    """Text generation parameters."""

    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    max_new_tokens: int = 512
    repetition_penalty: float = 1.0
    skip_special_tokens: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary suitable for model.generate()."""
        return {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
        }


@dataclass
class APIConfig:
    """API server configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    api_key: Optional[str] = None
    model_name: str = "llama-factory-model"
    max_concurrent: int = 1


@dataclass
class VLLMConfig:
    """vLLM backend-specific configuration."""

    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False


@dataclass
class WebChatConfig:
    """Gradio web chat configuration."""

    server_name: str = "0.0.0.0"
    server_port: int = 7860
    share: bool = False


@dataclass
class ServingConfig:
    """Top-level configuration aggregating all sub-configs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    api: APIConfig = field(default_factory=APIConfig)
    vllm: VLLMConfig = field(default_factory=VLLMConfig)
    webchat: WebChatConfig = field(default_factory=WebChatConfig)


def _apply_overrides(config: ServingConfig, overrides: dict[str, Any]) -> ServingConfig:
    """Apply flat CLI overrides (e.g., model.template=llama3) to the config."""
    for key, value in overrides.items():
        parts = key.split(".")
        if len(parts) == 2:
            section, param = parts
            sub_config = getattr(config, section, None)
            if sub_config is not None and hasattr(sub_config, param):
                current = getattr(sub_config, param)
                # Cast to the correct type
                if current is not None:
                    value = type(current)(value)
                setattr(sub_config, param, value)
                logger.debug("Override applied: %s.%s = %s", section, param, value)
            else:
                logger.warning("Unknown config key: %s", key)
        else:
            logger.warning("Config override must be in 'section.param' format: %s", key)
    return config


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[dict[str, Any]] = None,
) -> ServingConfig:
    """Load serving configuration from a YAML file with optional overrides.

    Args:
        config_path: Path to a YAML configuration file.
        overrides: Dictionary of dot-separated key overrides (e.g., {"model.template": "llama3"}).

    Returns:
        A fully resolved ServingConfig instance.
    """
    config = ServingConfig()

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        logger.info("Loading config from %s", path)
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        # Populate sub-configs from YAML sections
        if "model" in raw:
            config.model = ModelConfig(**{
                k: v for k, v in raw["model"].items() if hasattr(ModelConfig, k)
            })
        if "generation" in raw:
            config.generation = GenerationConfig(**{
                k: v for k, v in raw["generation"].items() if hasattr(GenerationConfig, k)
            })
        if "api" in raw:
            config.api = APIConfig(**{
                k: v for k, v in raw["api"].items() if hasattr(APIConfig, k)
            })
        if "vllm" in raw:
            config.vllm = VLLMConfig(**{
                k: v for k, v in raw["vllm"].items() if hasattr(VLLMConfig, k)
            })
        if "webchat" in raw:
            config.webchat = WebChatConfig(**{
                k: v for k, v in raw["webchat"].items() if hasattr(WebChatConfig, k)
            })

    if overrides:
        config = _apply_overrides(config, overrides)

    logger.info(
        "Config loaded: model=%s, backend=%s, template=%s",
        config.model.model_name_or_path,
        config.model.infer_backend,
        config.model.template,
    )
    return config
