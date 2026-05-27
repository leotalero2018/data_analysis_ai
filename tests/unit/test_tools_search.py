import uuid
from unittest.mock import patch
from deep_agent.tools.search import search_chunks


def test_search_chunks_uses_conversation_provider_openai():
    conv_id = uuid.uuid4()
    fake_chunks = [
        type("X", (), {"text": "first hit", "page": 2, "file_id": uuid.uuid4()})(),
        type("X", (), {"text": "second hit", "page": 5, "file_id": uuid.uuid4()})(),
    ]
    with patch("deep_agent.tools.search._get_provider", return_value="openai") as gp, \
         patch("deep_agent.tools.search.embed_texts", return_value=[[0.0] * 1536]) as emb, \
         patch("deep_agent.tools.search.search_chunks_by_embedding", return_value=fake_chunks) as srch, \
         patch("deep_agent.tools.search.db_session") as ds:
        ds.return_value.__enter__.return_value = object()
        out = search_chunks(conversation_id=conv_id, query="what is X?", k=2)
    gp.assert_called_once_with(conv_id)
    emb.assert_called_once_with(provider="openai", texts=["what is X?"])
    srch.assert_called_once()
    kwargs = srch.call_args.kwargs
    assert kwargs["provider"] == "openai"
    assert out == [
        {"text": "first hit", "page": 2, "file_id": str(fake_chunks[0].file_id)},
        {"text": "second hit", "page": 5, "file_id": str(fake_chunks[1].file_id)},
    ]


def test_search_chunks_uses_conversation_provider_gemini():
    conv_id = uuid.uuid4()
    with patch("deep_agent.tools.search._get_provider", return_value="gemini"), \
         patch("deep_agent.tools.search.embed_texts", return_value=[[0.0] * 768]) as emb, \
         patch("deep_agent.tools.search.search_chunks_by_embedding", return_value=[]), \
         patch("deep_agent.tools.search.db_session") as ds:
        ds.return_value.__enter__.return_value = object()
        search_chunks(conversation_id=conv_id, query="q", k=2)
    emb.assert_called_once_with(provider="gemini", texts=["q"])
