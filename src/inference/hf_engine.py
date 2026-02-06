"""
HuggingFace Transformers inference engine.

Uses model.generate() with TextIteratorStreamer for token-by-token streaming.
This is the default backend suitable for single-GPU or CPU inference.
"""

import asyncio
import logging
from threading import Thread
from typing import Any, AsyncGenerator, Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer, TextIteratorStreamer

from src.inference.base_engine import BaseEngine, Response
from src.templates.formatter import Template
from src.utils.config import GenerationConfig

logger = logging.getLogger(__name__)


class HuggingFaceEngine(BaseEngine):
    """Inference engine backed by HuggingFace Transformers model.generate().

    Provides both blocking and streaming generation. Concurrency is controlled
    by a semaphore to prevent OOM on single-GPU setups.

    Args:
        model: The loaded pre-trained model (in eval mode).
        tokenizer: Matching tokenizer with left-padding configured.
        template: Chat template for formatting messages.
        generation_config: Default generation hyperparameters.
        max_concurrent: Maximum number of simultaneous generation calls.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        template: Template,
        generation_config: GenerationConfig,
        max_concurrent: int = 1,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.template = template
        self.generating_args = generation_config.to_dict()
        self._skip_special_tokens = generation_config.skip_special_tokens
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._device = next(model.parameters()).device

    def _prepare_inputs(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
    ) -> dict[str, torch.Tensor]:
        """Encode messages into model input tensors.

        Args:
            messages: Conversation history.
            system: Optional system prompt.

        Returns:
            Dictionary with input_ids and attention_mask tensors.
        """
        prompt = self.template.format_messages(messages, system=system)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        return {k: v.to(self._device) for k, v in inputs.items()}

    def _build_gen_kwargs(self, input_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge default generation args with per-request overrides.

        Args:
            input_kwargs: Per-request parameter overrides.

        Returns:
            Merged generation keyword arguments.
        """
        gen_kwargs = dict(self.generating_args)
        for key in ("temperature", "top_p", "top_k", "max_new_tokens", "repetition_penalty", "do_sample"):
            if key in input_kwargs and input_kwargs[key] is not None:
                gen_kwargs[key] = input_kwargs[key]
        # Greedy decoding when temperature is very low
        if gen_kwargs.get("temperature", 1.0) < 1e-4:
            gen_kwargs["do_sample"] = False
        return gen_kwargs

    async def chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **input_kwargs: Any,
    ) -> list[Response]:
        """Generate a complete response.

        Args:
            messages: Conversation history.
            system: Optional system prompt.
            **input_kwargs: Generation parameter overrides.

        Returns:
            List with a single Response object.
        """
        async with self._semaphore:
            inputs = self._prepare_inputs(messages, system)
            prompt_length = inputs["input_ids"].shape[-1]
            gen_kwargs = self._build_gen_kwargs(input_kwargs)

            # Run generation in a thread to avoid blocking the event loop
            loop = asyncio.get_event_loop()
            output_ids = await loop.run_in_executor(
                None,
                lambda: self.model.generate(
                    **inputs,
                    **gen_kwargs,
                ),
            )

            # Decode only the newly generated tokens
            generated_ids = output_ids[0, prompt_length:]
            response_text = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=self._skip_special_tokens,
            )
            response_length = len(generated_ids)

            # Determine finish reason
            max_new = gen_kwargs.get("max_new_tokens", 512)
            finish_reason = "length" if response_length >= max_new else "stop"

            logger.info(
                "Generated %d tokens (prompt=%d, finish=%s)",
                response_length,
                prompt_length,
                finish_reason,
            )
            return [
                Response(
                    response_text=response_text.strip(),
                    response_length=response_length,
                    prompt_length=prompt_length,
                    finish_reason=finish_reason,
                )
            ]

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **input_kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Stream generated tokens incrementally.

        Args:
            messages: Conversation history.
            system: Optional system prompt.
            **input_kwargs: Generation parameter overrides.

        Yields:
            Text chunks as the model generates them.
        """
        async with self._semaphore:
            inputs = self._prepare_inputs(messages, system)
            gen_kwargs = self._build_gen_kwargs(input_kwargs)

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=self._skip_special_tokens,
            )
            gen_kwargs["streamer"] = streamer

            # Launch generation in a background thread
            thread = Thread(
                target=self.model.generate,
                kwargs={**inputs, **gen_kwargs},
                daemon=True,
            )
            thread.start()

            # Yield tokens as they arrive
            for text in streamer:
                if text:
                    yield text

            thread.join()

    async def get_scores(
        self,
        batch_input: list[str],
        **input_kwargs: Any,
    ) -> list[float]:
        """Score inputs using a reward/value head model.

        This method is a placeholder for reward model scoring.
        It requires a model with a value head (not a standard causal LM).

        Args:
            batch_input: List of text strings to score.
            **input_kwargs: Additional parameters.

        Returns:
            List of scalar scores.
        """
        raise NotImplementedError(
            "Scoring requires a model with a value head. "
            "Use a reward model checkpoint for score evaluation."
        )
