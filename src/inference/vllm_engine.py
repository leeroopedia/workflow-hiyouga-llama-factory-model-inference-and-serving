"""
vLLM inference engine.

Uses the vLLM library's AsyncLLMEngine for high-throughput inference with
continuous batching and paged attention. Ideal for production serving
scenarios that require handling many concurrent requests.

Requires: pip install vllm
"""

import logging
from typing import Any, AsyncGenerator, Optional

from src.inference.base_engine import BaseEngine, Response
from src.templates.formatter import Template
from src.utils.config import GenerationConfig, VLLMConfig

logger = logging.getLogger(__name__)


class VLLMEngine(BaseEngine):
    """Inference engine backed by vLLM's AsyncLLMEngine.

    vLLM provides high-performance LLM serving with:
    - PagedAttention for efficient memory management
    - Continuous batching for optimal GPU utilization
    - Tensor parallelism across multiple GPUs
    - Native LoRA adapter support

    Args:
        model_path: Path to the model (HuggingFace ID or local path).
        template: Chat template for formatting messages.
        generation_config: Default generation hyperparameters.
        vllm_config: vLLM-specific configuration.
        adapter_path: Optional LoRA adapter path.
        trust_remote_code: Whether to trust remote code.
    """

    def __init__(
        self,
        model_path: str,
        template: Template,
        generation_config: GenerationConfig,
        vllm_config: VLLMConfig,
        adapter_path: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            from vllm import AsyncEngineArgs, AsyncLLMEngine
            from vllm.lora.request import LoRARequest
        except ImportError:
            raise ImportError(
                "vLLM is required for the vllm backend. Install it with: pip install vllm"
            )

        self.template = template
        self.generating_args = generation_config.to_dict()

        engine_args = AsyncEngineArgs(
            model=model_path,
            trust_remote_code=trust_remote_code,
            dtype="auto",
            max_model_len=vllm_config.max_model_len,
            tensor_parallel_size=vllm_config.tensor_parallel_size,
            gpu_memory_utilization=vllm_config.gpu_memory_utilization,
            enforce_eager=vllm_config.enforce_eager,
            disable_log_stats=True,
            enable_lora=adapter_path is not None,
        )

        logger.info(
            "Initializing vLLM engine (tp=%d, max_len=%d, gpu_util=%.2f)",
            vllm_config.tensor_parallel_size,
            vllm_config.max_model_len,
            vllm_config.gpu_memory_utilization,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

        self.lora_request = None
        if adapter_path is not None:
            self.lora_request = LoRARequest("default", 1, adapter_path)
            logger.info("LoRA adapter registered: %s", adapter_path)

        # Store tokenizer reference from the engine
        self.tokenizer = None  # Will be set after engine init
        self.model = None  # vLLM manages the model internally

    async def chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **input_kwargs: Any,
    ) -> list[Response]:
        """Generate a complete response using vLLM.

        Args:
            messages: Conversation history.
            system: Optional system prompt.
            **input_kwargs: Generation parameter overrides.

        Returns:
            List with a single Response.
        """
        from vllm import SamplingParams

        prompt = self.template.format_messages(messages, system=system)
        gen_kwargs = dict(self.generating_args)
        gen_kwargs.update({k: v for k, v in input_kwargs.items() if v is not None})

        sampling_params = SamplingParams(
            temperature=gen_kwargs.get("temperature", 0.7),
            top_p=gen_kwargs.get("top_p", 0.9),
            top_k=gen_kwargs.get("top_k", 50),
            max_tokens=gen_kwargs.get("max_new_tokens", 512),
            repetition_penalty=gen_kwargs.get("repetition_penalty", 1.0),
        )

        request_id = f"chat-{id(messages)}"
        final_output = None
        async for output in self.engine.generate(
            prompt, sampling_params, request_id, lora_request=self.lora_request
        ):
            final_output = output

        if final_output is None:
            return [Response(response_text="", response_length=0, prompt_length=0, finish_reason="stop")]

        text = final_output.outputs[0].text
        return [
            Response(
                response_text=text.strip(),
                response_length=len(final_output.outputs[0].token_ids),
                prompt_length=len(final_output.prompt_token_ids),
                finish_reason="stop" if final_output.outputs[0].finish_reason == "stop" else "length",
            )
        ]

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
        **input_kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Stream tokens using vLLM's async generator.

        Args:
            messages: Conversation history.
            system: Optional system prompt.
            **input_kwargs: Generation parameter overrides.

        Yields:
            Text chunks as they are generated.
        """
        from vllm import SamplingParams

        prompt = self.template.format_messages(messages, system=system)
        gen_kwargs = dict(self.generating_args)
        gen_kwargs.update({k: v for k, v in input_kwargs.items() if v is not None})

        sampling_params = SamplingParams(
            temperature=gen_kwargs.get("temperature", 0.7),
            top_p=gen_kwargs.get("top_p", 0.9),
            top_k=gen_kwargs.get("top_k", 50),
            max_tokens=gen_kwargs.get("max_new_tokens", 512),
            repetition_penalty=gen_kwargs.get("repetition_penalty", 1.0),
        )

        request_id = f"stream-{id(messages)}"
        previous_text = ""
        async for output in self.engine.generate(
            prompt, sampling_params, request_id, lora_request=self.lora_request
        ):
            current_text = output.outputs[0].text
            delta = current_text[len(previous_text):]
            if delta:
                yield delta
            previous_text = current_text

    async def get_scores(
        self,
        batch_input: list[str],
        **input_kwargs: Any,
    ) -> list[float]:
        """Not supported by vLLM engine."""
        raise NotImplementedError("vLLM engine does not support reward model scoring.")
