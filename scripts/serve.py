#!/usr/bin/env python3
"""
Launch the OpenAI-compatible API server.

Starts a FastAPI server that exposes chat completion endpoints compatible
with the OpenAI API specification. Existing clients can connect by simply
changing the base URL.

Usage:
    python scripts/serve.py --config config/serving_config.yaml
    python scripts/serve.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
    python scripts/serve.py --host 0.0.0.0 --port 8000
    python scripts/serve.py --help

Client usage (after server is running):
    curl http://localhost:8000/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model": "llama-factory-model", "messages": [{"role": "user", "content": "Hello!"}]}'
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.app import create_app
from src.inference.chat_model import ChatModel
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
        help="Path to YAML configuration file",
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
        help="Inference backend",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Server host address (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port (default: 8000)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for authentication (default: no auth)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Model name reported in API responses",
    )
    parser.add_argument(
        "--quantization",
        type=int,
        default=None,
        choices=[4, 8],
        help="Quantization bits (4 or 8)",
    )

    args = parser.parse_args()

    # Build config overrides
    overrides: dict[str, object] = {}
    if args.model:
        overrides["model.model_name_or_path"] = args.model
    if args.adapter:
        overrides["model.adapter_name_or_path"] = args.adapter
    if args.template:
        overrides["model.template"] = args.template
    if args.backend:
        overrides["model.infer_backend"] = args.backend
    if args.host:
        overrides["api.host"] = args.host
    if args.port is not None:
        overrides["api.port"] = args.port
    if args.api_key:
        overrides["api.api_key"] = args.api_key
    if args.model_name:
        overrides["api.model_name"] = args.model_name
    if args.quantization is not None:
        overrides["model.quantization_bit"] = args.quantization

    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "serving_config.yaml"
        if default_path.exists():
            config_path = str(default_path)

    config = load_config(config_path=config_path, overrides=overrides)

    # Initialize model
    logger.info("Loading model for API serving...")
    chat_model = ChatModel(config)

    # Create and run the app
    app = create_app(
        chat_model=chat_model,
        api_key=config.api.api_key,
        model_name=config.api.model_name,
    )

    import uvicorn

    logger.info("Starting API server on %s:%d", config.api.host, config.api.port)
    uvicorn.run(
        app,
        host=config.api.host,
        port=config.api.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
