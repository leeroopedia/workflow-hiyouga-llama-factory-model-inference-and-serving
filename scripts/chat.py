#!/usr/bin/env python3
"""
Interactive CLI chat with a fine-tuned language model.

Loads a model using LLaMA Factory's inference pipeline and starts an
interactive chat session in the terminal with streaming output.

Usage:
    python scripts/chat.py --config config/serving_config.yaml
    python scripts/chat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
    python scripts/chat.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.chat_model import run_cli_chat
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/serving_config.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name or path (overrides config)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="LoRA adapter path (overrides config)",
    )
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Chat template name: llama2, llama3, chatml, mistral, vicuna, alpaca, qwen, default",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["huggingface", "vllm"],
        help="Inference backend (overrides config)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (overrides config)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum new tokens to generate (overrides config)",
    )
    parser.add_argument(
        "--quantization",
        type=int,
        default=None,
        choices=[4, 8],
        help="Quantization bits (4 or 8)",
    )

    args = parser.parse_args()

    # Build config overrides from CLI arguments
    overrides: dict[str, object] = {}
    if args.model:
        overrides["model.model_name_or_path"] = args.model
    if args.adapter:
        overrides["model.adapter_name_or_path"] = args.adapter
    if args.template:
        overrides["model.template"] = args.template
    if args.backend:
        overrides["model.infer_backend"] = args.backend
    if args.temperature is not None:
        overrides["generation.temperature"] = args.temperature
    if args.max_new_tokens is not None:
        overrides["generation.max_new_tokens"] = args.max_new_tokens
    if args.quantization is not None:
        overrides["model.quantization_bit"] = args.quantization

    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "serving_config.yaml"
        if default_path.exists():
            config_path = str(default_path)

    config = load_config(config_path=config_path, overrides=overrides)

    logger.info("Starting CLI chat session...")
    run_cli_chat(config)


if __name__ == "__main__":
    main()
