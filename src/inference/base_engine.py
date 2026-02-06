"""
Abstract base class for inference engines.

All inference backends (HuggingFace, vLLM, SGLang, KTransformers) implement
this interface, ensuring consistent behavior regardless of the underlying
engine. The ChatModel facade delegates to whichever engine is selected.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Literal, Optional

from transformers import PreTrainedModel, PreTrainedTokenizer

from src.templates.formatter import Template


@dataclass
class Response:
    """Container for a single generation result.

    Attributes:
        response_text: The generated text.
        response_length: Number of tokens in the response.
        prompt_length: Number of tokens in the prompt.
        finish_reason: Why generation stopped — "stop" (natural end) or "length" (hit max tokens).
    """

    response_text: str
    response_length: int
    prompt_length: int
    finish_reason: Literal["stop", "length"]


class BaseEngine(ABC):
    """Abstract interface for all inference backends.

    Subclasses must implement the async chat, stream_chat, and get_scores
    methods. The ChatModel wrapper provides synchronous access by running
    these coroutines in a background event loop.
    """

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizer
    template: Template
    generating_args: dict[str, Any]

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **input_kwargs: Any,
    ) -> list[Response]:
        """Generate a complete response for the given conversation.

        Args:
            messages: Conversation history as role/content dictionaries.
            system: Optional system prompt override.
            **input_kwargs: Generation parameter overrides (temperature, top_p, etc.).

        Returns:
            A list containing one Response.
        """
        ...

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **input_kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Stream generated tokens one at a time.

        Args:
            messages: Conversation history.
            system: Optional system prompt override.
            **input_kwargs: Generation parameter overrides.

        Yields:
            Decoded text chunks as they are generated.
        """
        ...

    @abstractmethod
    async def get_scores(
        self,
        batch_input: list[str],
        **input_kwargs: Any,
    ) -> list[float]:
        """Score a batch of inputs (for reward model use cases).

        Args:
            batch_input: List of text strings to score.
            **input_kwargs: Additional parameters.

        Returns:
            A list of scalar scores.
        """
        ...
