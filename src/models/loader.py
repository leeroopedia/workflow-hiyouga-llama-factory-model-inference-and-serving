"""
Model and tokenizer loading.

Handles loading pre-trained models and tokenizers from HuggingFace Hub or
local paths, with support for LoRA adapter merging and quantization.
"""

import logging
from typing import Any, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config import ModelConfig

logger = logging.getLogger(__name__)


def _resolve_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert a string dtype to a torch.dtype.

    Args:
        dtype_str: One of "auto", "float16", "bfloat16", "float32".

    Returns:
        The corresponding torch.dtype, or "auto" for automatic detection.
    """
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_str == "auto":
        return torch.float16 if torch.cuda.is_available() else torch.float32
    if dtype_str in mapping:
        return mapping[dtype_str]
    raise ValueError(f"Unknown dtype: {dtype_str}. Use auto, float16, bfloat16, or float32.")


def _get_quantization_config(quantization_bit: Optional[int]) -> Optional[BitsAndBytesConfig]:
    """Build a BitsAndBytesConfig for quantized inference.

    Args:
        quantization_bit: 4 or 8 for quantized loading, None for full precision.

    Returns:
        BitsAndBytesConfig if quantization is requested, else None.
    """
    if quantization_bit is None:
        return None
    if quantization_bit == 4:
        logger.info("Loading model with 4-bit quantization (NF4)")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    if quantization_bit == 8:
        logger.info("Loading model with 8-bit quantization")
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"quantization_bit must be 4 or 8, got {quantization_bit}")


def _load_lora_adapter(
    model: PreTrainedModel,
    adapter_path: str,
) -> PreTrainedModel:
    """Load and merge a LoRA adapter into the base model.

    Args:
        model: The base pre-trained model.
        adapter_path: Path to the LoRA adapter checkpoint.

    Returns:
        The model with LoRA weights merged.
    """
    from peft import PeftModel

    logger.info("Loading LoRA adapter from %s", adapter_path)
    model = PeftModel.from_pretrained(model, adapter_path)
    logger.info("Merging LoRA weights into base model")
    model = model.merge_and_unload()
    return model


def load_model_and_tokenizer(
    model_config: ModelConfig,
) -> dict[str, Any]:
    """Load a model and tokenizer for inference.

    This is the main entry point for model loading. It handles:
    - Tokenizer initialization with correct padding
    - Model loading with optional quantization
    - LoRA adapter merging (if adapter_name_or_path is set)
    - Setting the model to evaluation mode

    Args:
        model_config: Model configuration dataclass.

    Returns:
        Dictionary with keys "model" and "tokenizer".
    """
    model_path = model_config.model_name_or_path
    logger.info("Loading tokenizer from %s", model_path)

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=model_config.trust_remote_code,
        padding_side="left",  # Left padding for batch generation
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token: %s", tokenizer.pad_token)

    # Resolve dtype and quantization
    torch_dtype = _resolve_torch_dtype(model_config.infer_dtype)
    quantization_config = _get_quantization_config(model_config.quantization_bit)

    logger.info("Loading model from %s (dtype=%s)", model_path, torch_dtype)
    load_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": model_path,
        "torch_dtype": torch_dtype,
        "trust_remote_code": model_config.trust_remote_code,
        "device_map": "auto",
    }
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(**load_kwargs)

    # Load LoRA adapter if specified
    if model_config.adapter_name_or_path:
        model = _load_lora_adapter(model, model_config.adapter_name_or_path)

    # Set model to evaluation mode (no gradients)
    model.eval()
    model.requires_grad_(False)
    logger.info(
        "Model loaded successfully: %s parameters (%.2f GB)",
        f"{model.num_parameters():,}",
        model.num_parameters() * 2 / (1024**3),  # Approximate for fp16
    )

    return {"model": model, "tokenizer": tokenizer}
