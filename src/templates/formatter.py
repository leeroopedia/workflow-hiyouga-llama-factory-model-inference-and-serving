"""
Chat template system for formatting conversations into model inputs.

Each model family (LLaMA, Mistral, ChatML, etc.) uses a specific chat
format. This module provides a registry of templates that handle message
encoding so the inference engine receives correctly formatted token IDs.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------

_TEMPLATES: dict[str, "Template"] = {}


@dataclass
class Template:
    """A chat template defining how to format messages for a specific model family.

    Attributes:
        name: Template identifier (e.g., "llama2", "chatml").
        system_prefix: Text placed before the system message.
        system_suffix: Text placed after the system message.
        user_prefix: Text placed before each user message.
        user_suffix: Text placed after each user message.
        assistant_prefix: Text placed before each assistant message.
        assistant_suffix: Text placed after each assistant message.
        default_system: Default system prompt if none is provided.
        stop_words: Strings that signal generation should stop.
        bos_token: Beginning-of-sequence token (if model-specific).
    """

    name: str
    system_prefix: str = ""
    system_suffix: str = ""
    user_prefix: str = ""
    user_suffix: str = ""
    assistant_prefix: str = ""
    assistant_suffix: str = ""
    default_system: str = ""
    stop_words: list[str] = field(default_factory=list)
    bos_token: str = ""

    def format_messages(
        self,
        messages: list[dict[str, str]],
        system: Optional[str] = None,
    ) -> str:
        """Format a conversation history into a single prompt string.

        Args:
            messages: List of {"role": ..., "content": ...} dictionaries.
            system: Optional system prompt (overrides default_system).

        Returns:
            Formatted prompt string ready for tokenization.
        """
        system_text = system if system is not None else self.default_system
        parts: list[str] = []

        # BOS token
        if self.bos_token:
            parts.append(self.bos_token)

        # System message (prepended once)
        if system_text:
            parts.append(f"{self.system_prefix}{system_text}{self.system_suffix}")

        # Conversation turns
        for message in messages:
            role = message["role"]
            content = message["content"]

            if role == "user":
                parts.append(f"{self.user_prefix}{content}{self.user_suffix}")
            elif role == "assistant":
                parts.append(f"{self.assistant_prefix}{content}{self.assistant_suffix}")
            elif role == "system":
                # Mid-conversation system messages (rare but supported)
                parts.append(f"{self.system_prefix}{content}{self.system_suffix}")

        # Prompt the model to start generating an assistant response
        parts.append(self.assistant_prefix)
        return "".join(parts)


def register_template(name: str, **kwargs: object) -> Template:
    """Register a chat template in the global registry.

    Args:
        name: Unique template identifier.
        **kwargs: Template field values.

    Returns:
        The registered Template instance.
    """
    template = Template(name=name, **kwargs)  # type: ignore[arg-type]
    _TEMPLATES[name] = template
    logger.debug("Registered template: %s", name)
    return template


def get_template(name: str) -> Template:
    """Retrieve a registered template by name.

    Args:
        name: Template identifier.

    Returns:
        The matching Template.

    Raises:
        ValueError: If the template name is not registered.
    """
    if name not in _TEMPLATES:
        available = ", ".join(sorted(_TEMPLATES.keys()))
        raise ValueError(
            f"Unknown template '{name}'. Available templates: {available}"
        )
    return _TEMPLATES[name]


def list_templates() -> list[str]:
    """Return a sorted list of all registered template names."""
    return sorted(_TEMPLATES.keys())


# ---------------------------------------------------------------------------
# Built-in template definitions
# ---------------------------------------------------------------------------

register_template(
    name="llama2",
    bos_token="<s>",
    system_prefix="<<SYS>>\n",
    system_suffix="\n<</SYS>>\n\n",
    user_prefix="[INST] ",
    user_suffix=" [/INST]",
    assistant_prefix="",
    assistant_suffix=" </s><s>",
    default_system=(
        "You are a helpful, respectful and honest assistant. "
        "Always answer as helpfully as possible, while being safe."
    ),
    stop_words=["</s>"],
)

register_template(
    name="llama3",
    bos_token="<|begin_of_text|>",
    system_prefix="<|start_header_id|>system<|end_header_id|>\n\n",
    system_suffix="<|eot_id|>",
    user_prefix="<|start_header_id|>user<|end_header_id|>\n\n",
    user_suffix="<|eot_id|>",
    assistant_prefix="<|start_header_id|>assistant<|end_header_id|>\n\n",
    assistant_suffix="<|eot_id|>",
    default_system="You are a helpful assistant.",
    stop_words=["<|eot_id|>"],
)

register_template(
    name="chatml",
    system_prefix="<|im_start|>system\n",
    system_suffix="<|im_end|>\n",
    user_prefix="<|im_start|>user\n",
    user_suffix="<|im_end|>\n",
    assistant_prefix="<|im_start|>assistant\n",
    assistant_suffix="<|im_end|>\n",
    default_system="You are a helpful assistant.",
    stop_words=["<|im_end|>"],
)

register_template(
    name="mistral",
    bos_token="<s>",
    system_prefix="[INST] ",
    system_suffix="\n",
    user_prefix="[INST] ",
    user_suffix=" [/INST]",
    assistant_prefix="",
    assistant_suffix="</s> ",
    default_system="",
    stop_words=["</s>"],
)

register_template(
    name="vicuna",
    system_prefix="",
    system_suffix="\n\n",
    user_prefix="USER: ",
    user_suffix="\n",
    assistant_prefix="ASSISTANT: ",
    assistant_suffix="</s>\n",
    default_system=(
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions."
    ),
    stop_words=["</s>"],
)

register_template(
    name="alpaca",
    system_prefix="",
    system_suffix="\n\n",
    user_prefix="### Instruction:\n",
    user_suffix="\n\n",
    assistant_prefix="### Response:\n",
    assistant_suffix="\n\n",
    default_system="Below is an instruction that describes a task. Write a response that appropriately completes the request.",
    stop_words=[],
)

register_template(
    name="qwen",
    system_prefix="<|im_start|>system\n",
    system_suffix="<|im_end|>\n",
    user_prefix="<|im_start|>user\n",
    user_suffix="<|im_end|>\n",
    assistant_prefix="<|im_start|>assistant\n",
    assistant_suffix="<|im_end|>\n",
    default_system="You are a helpful assistant.",
    stop_words=["<|im_end|>"],
)

register_template(
    name="default",
    system_prefix="System: ",
    system_suffix="\n",
    user_prefix="Human: ",
    user_suffix="\n",
    assistant_prefix="Assistant: ",
    assistant_suffix="\n",
    default_system="You are a helpful assistant.",
    stop_words=[],
)
