"""FastAPI-based OpenAI-compatible API server."""

from src.api.app import create_app

__all__ = ["create_app"]
