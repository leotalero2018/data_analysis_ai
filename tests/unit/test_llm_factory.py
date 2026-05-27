import pytest
from deep_agent.llm.factory import resolve_model


def test_resolve_openai():
    m = resolve_model("openai:gpt-4o-mini")
    assert m.__class__.__name__ == "ChatOpenAI"


def test_resolve_gemini():
    m = resolve_model("gemini:gemini-1.5-pro")
    assert m.__class__.__name__ == "ChatGoogleGenerativeAI"


def test_unsupported_provider_raises():
    with pytest.raises(ValueError):
        resolve_model("anthropic:claude-x")
