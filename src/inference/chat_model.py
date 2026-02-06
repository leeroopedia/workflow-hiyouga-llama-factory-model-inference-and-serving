"""
ChatModel: the unified interface for inference.

Wraps async engine backends with a synchronous API using a background
event loop, so callers can use simple blocking calls or Python generators.
Also provides the interactive CLI chat loop.
"""

import asyncio
import logging
from threading import Thread
from typing import Any, Generator, Optional

import torch

from src.inference.base_engine import BaseEngine, Response
from src.inference.hf_engine import HuggingFaceEngine
from src.models.loader import load_model_and_tokenizer
from src.templates.formatter import get_template
from src.utils.config import ServingConfig

logger = logging.getLogger(__name__)


def _start_background_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Run an event loop forever in a daemon thread."""
    asyncio.set_event_loop(loop)
    loop.run_forever()


class ChatModel:
    """High-level chat interface supporting multiple inference backends.

    ChatModel is the main entry point for all inference operations. It:
    1. Loads the model and tokenizer based on configuration
    2. Selects the appropriate engine backend
    3. Provides synchronous chat/stream_chat methods
    4. Runs a background event loop for async-to-sync bridging

    Args:
        config: Serving configuration. If None, defaults are used.

    Example::

        model = ChatModel(config)
        responses = model.chat([{"role": "user", "content": "Hello!"}])
        print(responses[0].response_text)
    """

    def __init__(self, config: ServingConfig) -> None:
        self.config = config
        backend = config.model.infer_backend.lower()

        # Load model and tokenizer
        template = get_template(config.model.template)
        logger.info("Using template: %s", config.model.template)

        if backend == "huggingface":
            loaded = load_model_and_tokenizer(config.model)
            self.engine: BaseEngine = HuggingFaceEngine(
                model=loaded["model"],
                tokenizer=loaded["tokenizer"],
                template=template,
                generation_config=config.generation,
                max_concurrent=config.api.max_concurrent,
            )
        elif backend == "vllm":
            from src.inference.vllm_engine import VLLMEngine

            self.engine = VLLMEngine(
                model_path=config.model.model_name_or_path,
                template=template,
                generation_config=config.generation,
                vllm_config=config.vllm,
                adapter_path=config.model.adapter_name_or_path,
                trust_remote_code=config.model.trust_remote_code,
            )
        else:
            raise ValueError(
                f"Unsupported backend: {backend}. "
                "Use 'huggingface' or 'vllm'."
            )

        # Background event loop for async-to-sync conversion
        self._loop = asyncio.new_event_loop()
        self._thread = Thread(target=_start_background_loop, args=(self._loop,), daemon=True)
        self._thread.start()
        logger.info("ChatModel initialized with %s backend", backend)

    def chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> list[Response]:
        """Generate a complete response synchronously.

        Args:
            messages: Conversation history.
            system: Optional system prompt.
            **kwargs: Generation parameter overrides.

        Returns:
            List containing one Response object.
        """
        coro = self.engine.chat(messages, system=system, **kwargs)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """Stream generated tokens synchronously via a Python generator.

        Args:
            messages: Conversation history.
            system: Optional system prompt.
            **kwargs: Generation parameter overrides.

        Yields:
            Text chunks as they are generated.
        """
        async_gen = self.engine.stream_chat(messages, system=system, **kwargs)

        while True:
            try:
                future = asyncio.run_coroutine_threadsafe(
                    async_gen.__anext__(), self._loop
                )
                yield future.result()
            except StopAsyncIteration:
                break


def _torch_gc() -> None:
    """Release unused GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_cli_chat(config: ServingConfig) -> None:
    """Launch an interactive CLI chat session.

    The user types messages at the prompt and sees streamed responses.
    Type 'exit' to quit or 'clear' to reset conversation history.

    Args:
        config: Serving configuration.
    """
    chat_model = ChatModel(config)
    messages: list[dict[str, str]] = []

    print("=" * 60)
    print("  LLaMA Factory CLI Chat")
    print(f"  Model: {config.model.model_name_or_path}")
    print(f"  Backend: {config.model.infer_backend}")
    print(f"  Template: {config.model.template}")
    print("  Type 'exit' to quit, 'clear' to reset history")
    print("=" * 60)

    while True:
        try:
            query = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() == "exit":
            print("Goodbye!")
            break

        if query.lower() == "clear":
            messages.clear()
            _torch_gc()
            print("Conversation history cleared.")
            continue

        messages.append({"role": "user", "content": query})
        print("Assistant: ", end="", flush=True)

        response_text = ""
        for chunk in chat_model.stream_chat(messages):
            print(chunk, end="", flush=True)
            response_text += chunk
        print()

        messages.append({"role": "assistant", "content": response_text})
