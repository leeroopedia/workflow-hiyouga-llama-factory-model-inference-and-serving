"""
OpenAI-compatible API request and response data models.

These Pydantic models define the wire format for the chat completions
API, matching the OpenAI specification so that existing client libraries
(openai-python, langchain, etc.) work without modification.
"""

import time
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    """A single message in a conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class FunctionDefinition(BaseModel):
    """Definition of a callable function (tool)."""

    name: str
    description: str = ""
    parameters: dict = Field(default_factory=dict)


class FunctionAvailable(BaseModel):
    """Wrapper for a function that can be called by the model."""

    type: Literal["function"] = "function"
    function: FunctionDefinition


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

class ChatCompletionRequest(BaseModel):
    """Request body for POST /v1/chat/completions."""

    model: str = "llama-factory-model"
    messages: list[ChatMessage]
    tools: Optional[list[FunctionAvailable]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    max_tokens: Optional[int] = None
    repetition_penalty: Optional[float] = None
    stream: bool = False
    do_sample: Optional[bool] = None


class ScoreEvaluationRequest(BaseModel):
    """Request body for POST /v1/score/evaluation."""

    model: str = "llama-factory-model"
    messages: list[str]


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class UsageInfo(BaseModel):
    """Token usage statistics for a completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """A single choice in a chat completion response."""

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length"] = "stop"


class ChatCompletionResponse(BaseModel):
    """Response body for non-streaming chat completions."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "llama-factory-model"
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class ChatCompletionStreamDelta(BaseModel):
    """Delta content in a streaming chunk."""

    role: Optional[str] = None
    content: Optional[str] = None


class ChatCompletionStreamChoice(BaseModel):
    """A single choice in a streaming chunk."""

    index: int = 0
    delta: ChatCompletionStreamDelta
    finish_reason: Optional[Literal["stop", "length"]] = None


class ChatCompletionStreamResponse(BaseModel):
    """Response body for a single streaming chunk."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "llama-factory-model"
    choices: list[ChatCompletionStreamChoice]


class ModelCard(BaseModel):
    """Information about an available model."""

    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "llama-factory"


class ModelList(BaseModel):
    """Response body for GET /v1/models."""

    object: Literal["list"] = "list"
    data: list[ModelCard]


class ScoreEvaluationResponse(BaseModel):
    """Response body for POST /v1/score/evaluation."""

    id: str = Field(default_factory=lambda: f"score-{uuid.uuid4().hex[:12]}")
    object: Literal["score.evaluation"] = "score.evaluation"
    model: str = "llama-factory-model"
    scores: list[float]
