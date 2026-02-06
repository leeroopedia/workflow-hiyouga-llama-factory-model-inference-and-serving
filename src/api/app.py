"""
FastAPI application providing OpenAI-compatible REST endpoints.

Exposes the following endpoints:
- GET  /v1/models             — List available models
- POST /v1/chat/completions   — Generate chat completions (streaming & non-streaming)
- POST /v1/score/evaluation   — Score inputs with a reward model

The API is a drop-in replacement for the OpenAI chat completions API,
allowing existing client code (openai-python, LangChain, etc.) to work
without modification by simply changing the base URL.
"""

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import torch
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sse_starlette.sse import EventSourceResponse

from src.api.protocol import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChoice,
    ChatCompletionStreamDelta,
    ChatCompletionStreamResponse,
    ChatMessage,
    ModelCard,
    ModelList,
    ScoreEvaluationRequest,
    ScoreEvaluationResponse,
    UsageInfo,
)
from src.inference.chat_model import ChatModel

logger = logging.getLogger(__name__)


def _torch_gc() -> None:
    """Release unused GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


async def _sweeper() -> None:
    """Periodically clean GPU memory every 5 minutes."""
    while True:
        _torch_gc()
        await asyncio.sleep(300)


def create_app(
    chat_model: ChatModel,
    api_key: str | None = None,
    model_name: str = "llama-factory-model",
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        chat_model: Initialized ChatModel instance.
        api_key: Optional API key for request authentication.
        model_name: Model name reported in API responses.

    Returns:
        Configured FastAPI application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Manage application lifecycle (GPU memory sweeper)."""
        task = asyncio.create_task(_sweeper())
        logger.info("API server started (model_name=%s)", model_name)
        yield
        task.cancel()
        _torch_gc()
        logger.info("API server stopped")

    app = FastAPI(
        title="LLaMA Factory Inference API",
        description="OpenAI-compatible chat completions API backed by LLaMA Factory",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS: allow all origins for development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Authentication ---
    security = HTTPBearer(auto_error=False)

    async def verify_api_key(
        auth: HTTPAuthorizationCredentials | None = Depends(security),
    ) -> None:
        if api_key and (auth is None or auth.credentials != api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
            )

    # --- Endpoints ---

    @app.get(
        "/v1/models",
        response_model=ModelList,
        dependencies=[Depends(verify_api_key)],
    )
    async def list_models() -> ModelList:
        """List available models."""
        return ModelList(data=[ModelCard(id=model_name)])

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletionResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def create_chat_completion(
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse | EventSourceResponse:
        """Create a chat completion (streaming or non-streaming)."""
        messages = [{"role": m.role, "content": m.content} for m in request.messages]

        # Extract system message if present
        system = None
        if messages and messages[0]["role"] == "system":
            system = messages.pop(0)["content"]

        gen_kwargs: dict[str, Any] = {}
        if request.temperature is not None:
            gen_kwargs["temperature"] = request.temperature
        if request.top_p is not None:
            gen_kwargs["top_p"] = request.top_p
        if request.top_k is not None:
            gen_kwargs["top_k"] = request.top_k
        if request.max_tokens is not None:
            gen_kwargs["max_new_tokens"] = request.max_tokens
        if request.repetition_penalty is not None:
            gen_kwargs["repetition_penalty"] = request.repetition_penalty
        if request.do_sample is not None:
            gen_kwargs["do_sample"] = request.do_sample

        if request.stream:
            return EventSourceResponse(
                _stream_response(chat_model, messages, system, gen_kwargs, model_name),
                media_type="text/event-stream",
            )

        # Non-streaming response
        responses = chat_model.chat(messages, system=system, **gen_kwargs)
        response = responses[0]

        return ChatCompletionResponse(
            model=model_name,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=response.response_text),
                    finish_reason=response.finish_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=response.prompt_length,
                completion_tokens=response.response_length,
                total_tokens=response.prompt_length + response.response_length,
            ),
        )

    @app.post(
        "/v1/score/evaluation",
        response_model=ScoreEvaluationResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def create_score_evaluation(
        request: ScoreEvaluationRequest,
    ) -> ScoreEvaluationResponse:
        """Score a batch of inputs using a reward model."""
        try:
            coro = chat_model.engine.get_scores(request.messages)
            future = asyncio.run_coroutine_threadsafe(coro, chat_model._loop)
            scores = future.result()
        except NotImplementedError as e:
            raise HTTPException(
                status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
                detail=str(e),
            )

        return ScoreEvaluationResponse(model=model_name, scores=scores)

    @app.get("/health")
    async def health_check() -> dict[str, str]:
        """Simple health check endpoint."""
        return {"status": "ok"}

    return app


async def _stream_response(
    chat_model: ChatModel,
    messages: list[dict[str, str]],
    system: str | None,
    gen_kwargs: dict[str, Any],
    model_name: str,
) -> AsyncGenerator[str, None]:
    """Generate SSE events for a streaming chat completion.

    Args:
        chat_model: The ChatModel instance.
        messages: Conversation messages.
        system: System prompt.
        gen_kwargs: Generation parameters.
        model_name: Model name for response metadata.

    Yields:
        JSON-encoded SSE data strings.
    """
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # Initial chunk with role
    initial = ChatCompletionStreamResponse(
        id=completion_id,
        created=created,
        model=model_name,
        choices=[
            ChatCompletionStreamChoice(
                delta=ChatCompletionStreamDelta(role="assistant", content=""),
            )
        ],
    )
    yield json.dumps(initial.model_dump(), ensure_ascii=False)

    # Stream content chunks
    for chunk in chat_model.stream_chat(messages, system=system, **gen_kwargs):
        stream_resp = ChatCompletionStreamResponse(
            id=completion_id,
            created=created,
            model=model_name,
            choices=[
                ChatCompletionStreamChoice(
                    delta=ChatCompletionStreamDelta(content=chunk),
                )
            ],
        )
        yield json.dumps(stream_resp.model_dump(), ensure_ascii=False)

    # Final chunk with finish_reason
    final = ChatCompletionStreamResponse(
        id=completion_id,
        created=created,
        model=model_name,
        choices=[
            ChatCompletionStreamChoice(
                delta=ChatCompletionStreamDelta(),
                finish_reason="stop",
            )
        ],
    )
    yield json.dumps(final.model_dump(), ensure_ascii=False)
    yield "[DONE]"
