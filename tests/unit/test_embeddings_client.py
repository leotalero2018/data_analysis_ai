import pytest
from unittest.mock import patch, MagicMock
from deep_agent.embeddings.client import embed_texts, EMBED_DIMS


def test_dim_table():
    assert EMBED_DIMS == {"openai": 1536, "gemini": 768}


def test_embed_texts_openai():
    fake = MagicMock()
    fake.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.1] * 1536), MagicMock(embedding=[0.2] * 1536)]
    )
    with patch("deep_agent.embeddings.client._oai_client", fake):
        out = embed_texts(provider="openai", texts=["a", "b"])
    assert len(out) == 2 and len(out[0]) == 1536
    fake.embeddings.create.assert_called_once()


def test_embed_texts_gemini():
    fake_resp = {"embedding": [[0.3] * 768, [0.4] * 768]}
    fake_embed = MagicMock(return_value=fake_resp)
    with patch("deep_agent.embeddings.client._gemini_embed_batch", fake_embed):
        out = embed_texts(provider="gemini", texts=["a", "b"])
    assert len(out) == 2 and len(out[0]) == 768
    fake_embed.assert_called_once_with(["a", "b"])


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        embed_texts(provider="cohere", texts=["x"])
