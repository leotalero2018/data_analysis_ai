from deep_agent.embeddings.chunker import chunk_pages


def test_chunk_pages_simple():
    pages = ["one two three " * 100, "four five six " * 100]
    chunks = list(chunk_pages(pages, chunk_chars=200, overlap_chars=20))
    assert len(chunks) >= 4
    assert all("text" in c and "page" in c and "index" in c for c in chunks)
    assert chunks[0]["page"] == 0
    assert all(len(c["text"]) <= 220 for c in chunks)


def test_chunk_pages_empty():
    assert list(chunk_pages([], 200, 20)) == []
    assert list(chunk_pages(["", ""], 200, 20)) == []
