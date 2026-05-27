from __future__ import annotations
from typing import Literal
from openai import OpenAI
import google.generativeai as genai
from deep_agent.config import get_settings

Provider = Literal["openai", "gemini"]

EMBED_DIMS: dict[str, int] = {"openai": 1536, "gemini": 768}

_OAI_MODEL = "text-embedding-3-small"
_GEM_MODEL = "models/text-embedding-004"

_oai_client: OpenAI | None = None
_gemini_configured: bool = False


def _get_oai() -> OpenAI:
    global _oai_client
    if _oai_client is None:
        _oai_client = OpenAI(api_key=get_settings().openai_api_key)
    return _oai_client


def _ensure_gemini() -> None:
    global _gemini_configured
    if not _gemini_configured:
        genai.configure(api_key=get_settings().google_api_key)
        _gemini_configured = True


def _gemini_embed_batch(texts: list[str]) -> dict:
    # Wrapper so tests can patch a single function. google.generativeai's
    # batch_embed_contents returns {'embedding': [[float, ...], ...]}.
    _ensure_gemini()
    return genai.embed_content(model=_GEM_MODEL, content=texts, task_type="retrieval_document")


def embed_texts(*, provider: Provider, texts: list[str]) -> list[list[float]]:
    if provider not in EMBED_DIMS:
        raise ValueError(f"unknown embedding provider: {provider!r}")
    if not texts:
        return []
    if provider == "openai":
        resp = _get_oai().embeddings.create(model=_OAI_MODEL, input=texts)
        return [d.embedding for d in resp.data]
    # gemini
    resp = _gemini_embed_batch(texts)
    return list(resp["embedding"])
