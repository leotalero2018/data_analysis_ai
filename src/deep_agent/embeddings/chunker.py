from typing import Iterable


def chunk_pages(pages: Iterable[str], chunk_chars: int = 1500, overlap_chars: int = 150):
    idx = 0
    for page_no, page_text in enumerate(pages):
        if not page_text:
            continue
        step = max(1, chunk_chars - overlap_chars)
        start = 0
        while start < len(page_text):
            end = min(len(page_text), start + chunk_chars)
            yield {
                "index": idx,
                "page": page_no,
                "text": page_text[start:end],
            }
            idx += 1
            if end == len(page_text):
                break
            start += step
