#!/usr/bin/env python3
"""
Test model inference with sample prompts.

Loads the model once and runs a series of test prompts to verify that
the inference pipeline is working correctly. Useful for smoke-testing
after deployment or configuration changes.

Usage:
    python scripts/test_inference.py --config config/serving_config.yaml
    python scripts/test_inference.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
    python scripts/test_inference.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.chat_model import ChatModel
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Test prompts covering different capabilities
TEST_PROMPTS = [
    {
        "name": "Simple greeting",
        "messages": [{"role": "user", "content": "Hello! How are you?"}],
        "system": None,
    },
    {
        "name": "Knowledge question",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "system": "You are a helpful assistant. Answer concisely.",
    },
    {
        "name": "Multi-turn conversation",
        "messages": [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "2 + 2 equals 4."},
            {"role": "user", "content": "Now multiply that by 3."},
        ],
        "system": None,
    },
    {
        "name": "Code generation",
        "messages": [
            {
                "role": "user",
                "content": "Write a Python function that checks if a number is prime. Keep it short.",
            }
        ],
        "system": "You are a coding assistant.",
    },
    {
        "name": "Streaming test",
        "messages": [{"role": "user", "content": "Count from 1 to 5, one number per line."}],
        "system": None,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--model", type=str, default=None, help="Model name or path")
    parser.add_argument("--template", type=str, default=None, help="Chat template name")
    parser.add_argument("--backend", type=str, default=None, choices=["huggingface", "vllm"])
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max tokens per test (default: 128)")
    parser.add_argument("--quantization", type=int, default=None, choices=[4, 8])

    args = parser.parse_args()

    overrides: dict[str, object] = {}
    if args.model:
        overrides["model.model_name_or_path"] = args.model
    if args.template:
        overrides["model.template"] = args.template
    if args.backend:
        overrides["model.infer_backend"] = args.backend
    if args.max_new_tokens:
        overrides["generation.max_new_tokens"] = args.max_new_tokens
    if args.quantization is not None:
        overrides["model.quantization_bit"] = args.quantization

    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "serving_config.yaml"
        if default_path.exists():
            config_path = str(default_path)

    config = load_config(config_path=config_path, overrides=overrides)

    logger.info("Loading model for inference testing...")
    chat_model = ChatModel(config)

    print("\n" + "=" * 70)
    print("  Inference Test Suite")
    print(f"  Model: {config.model.model_name_or_path}")
    print(f"  Backend: {config.model.infer_backend}")
    print("=" * 70)

    passed = 0
    failed = 0

    for i, test in enumerate(TEST_PROMPTS, 1):
        print(f"\n--- Test {i}/{len(TEST_PROMPTS)}: {test['name']} ---")
        print(f"Input: {test['messages'][-1]['content']}")

        try:
            start = time.time()

            if test["name"] == "Streaming test":
                # Test streaming specifically
                print("Response (streamed): ", end="", flush=True)
                chunks = []
                for chunk in chat_model.stream_chat(
                    test["messages"], system=test["system"]
                ):
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)
                print()
                response_text = "".join(chunks)
            else:
                # Test non-streaming
                responses = chat_model.chat(test["messages"], system=test["system"])
                response_text = responses[0].response_text
                print(f"Response: {response_text}")

            elapsed = time.time() - start

            if response_text.strip():
                print(f"Status: PASS ({elapsed:.2f}s)")
                passed += 1
            else:
                print(f"Status: FAIL (empty response, {elapsed:.2f}s)")
                failed += 1

        except Exception as e:
            print(f"Status: FAIL (error: {e})")
            failed += 1

    print("\n" + "=" * 70)
    print(f"  Results: {passed} passed, {failed} failed, {len(TEST_PROMPTS)} total")
    print("=" * 70)

    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
