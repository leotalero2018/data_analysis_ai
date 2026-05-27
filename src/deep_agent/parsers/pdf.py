from pypdf import PdfReader


def extract_pdf(path: str) -> dict:
    reader = PdfReader(path)
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return {
        "page_count": len(pages),
        "pages": pages,
        "text": "\n\n".join(pages),
    }
