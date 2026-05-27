---
name: rag-search
description: Use when deciding between reading a whole document vs. searching chunks.
when_to_use: Document analyst is about to answer a question over a long document.
---

# RAG Search

- For documents <10 pages: read_file gives the whole text. Cheaper and more accurate than search.
- For documents ≥10 pages: search_chunks(query=...) and read the top-k results.
- Always pass the user's question (rephrased if needed) as the query, not keywords.
- Cite the chunk's page number in your answer. Multiple chunks: cite each.
- If no chunk has score better than a low threshold, say "I couldn't find that in the document" rather than guessing.
