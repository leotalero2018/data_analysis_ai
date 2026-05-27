from docx import Document


def extract_docx(path: str) -> str:
    d = Document(path)
    return "\n".join(p.text for p in d.paragraphs)
